"""Holdout lock tests. Synthetic CSV and parquet fixtures in tmp_path, log path redirected."""

import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import csa.data.holdout as holdout_mod
from csa.data import (
    DataConfig,
    HoldoutConfig,
    TableSchema,
    load_holdout_returns,
    load_returns,
    read_ports_meta,
    sha256_file,
)
from csa.errors import DataError, HoldoutLockedError, SchemaError


def make_table(rng: np.random.Generator) -> pd.DataFrame:
    """OSAP-shaped table: two signals, ports "01" and "LS", ret in percent, 2023-01 to 2026-03."""
    dates = pd.period_range("2023-01", "2026-03", freq="M").to_timestamp(how="end").normalize()
    rows = [(s, p, d) for s in ("A", "B") for p in ("01", "LS") for d in dates]
    df = pd.DataFrame(rows, columns=["signalname", "port", "date"])
    df["ret"] = rng.normal(0.0, 2.0, len(df))
    df["Nlong"] = 10
    df["Nshort"] = 12
    return df


@pytest.fixture(params=["csv", "parquet"])
def table_path(request: pytest.FixtureRequest, tmp_path: Path, rng: np.random.Generator) -> Path:
    df = make_table(rng)
    path = tmp_path / f"anoms.{request.param}"
    if request.param == "csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)
    return path


@pytest.fixture
def cfg(tmp_path: Path) -> DataConfig:
    return DataConfig(
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "m.json",
        holdout_log_path=tmp_path / "logs" / "unlocks.jsonl",
    )


def test_default_returns_only_pre_2024(table_path: Path) -> None:
    out = load_returns(table_path)
    assert out["date"].max() == pd.Timestamp("2023-12-31")
    assert out["date"].min() == pd.Timestamp("2023-01-31")
    assert len(out) == 2 * 12


def test_boundary_months(table_path: Path) -> None:
    out = load_returns(table_path, end="2023-12")
    assert pd.Timestamp("2023-12-31") in set(out["date"])
    assert pd.Timestamp("2024-01-31") not in set(out["date"])
    with pytest.raises(HoldoutLockedError):
        load_returns(table_path, end="2024-01")


@pytest.mark.parametrize("kwargs", [{"end": "2025-06"}, {"start": "2024-01"}, {"start": "2026-01"}])
def test_requesting_holdout_raises(table_path: Path, kwargs: dict[str, str]) -> None:
    with pytest.raises(HoldoutLockedError, match="holdout"):
        load_returns(table_path, **kwargs)


@pytest.mark.parametrize("reason", ["", "   "])
def test_unlock_needs_reason(table_path: Path, cfg: DataConfig, reason: str) -> None:
    with pytest.raises(HoldoutLockedError, match="reason"):
        load_holdout_returns(table_path, reason=reason, data_config=cfg)
    assert not cfg.holdout_log_path.exists()


def test_unlock_logs_one_line_and_returns_holdout_only(table_path: Path, cfg: DataConfig) -> None:
    out = load_holdout_returns(table_path, reason="pooled final test", data_config=cfg)
    assert out["date"].min() == pd.Timestamp("2024-01-31")
    assert out["date"].max() == pd.Timestamp("2025-12-31")  # 2026 rows dropped
    assert len(out) == 2 * 24
    lines = cfg.holdout_log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["reason"] == "pooled final test"
    assert rec["months"][0] == "2024-01" and rec["months"][-1] == "2025-12"
    assert len(rec["months"]) == 24
    assert set(rec) == {
        "timestamp_utc",
        "reason",
        "git_commit",
        "git_dirty",
        "file_sha256",
        "months",
    }
    assert rec["file_sha256"] == sha256_file(table_path)
    assert rec["git_dirty"] is None or isinstance(rec["git_dirty"], bool)


def test_log_is_append_only(table_path: Path, cfg: DataConfig) -> None:
    load_holdout_returns(table_path, reason="first", data_config=cfg)
    load_holdout_returns(table_path, reason="second", data_config=cfg)
    lines = cfg.holdout_log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["reason"] for x in lines] == ["first", "second"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_failed_log_write_blocks_unlock(table_path: Path, tmp_path: Path) -> None:
    locked = tmp_path / "ro"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    cfg = DataConfig(holdout_log_path=locked / "unlocks.jsonl")
    try:
        with pytest.raises(HoldoutLockedError, match="audit log"):
            load_holdout_returns(table_path, reason="should fail", data_config=cfg)
    finally:
        locked.chmod(stat.S_IRWXU)


def test_loader_validates_schema(tmp_path: Path, rng: np.random.Generator) -> None:
    df = make_table(rng).drop(columns="ret")
    path = tmp_path / "bad.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(SchemaError):
        load_returns(path)


def test_default_loader_filters_port_and_converts_percent(
    table_path: Path, rng: np.random.Generator
) -> None:
    out = load_returns(table_path)
    assert set(out["signalname"]) == {"A", "B"}
    assert len(out) == 2 * 12  # LS only, one row per signal-month
    full = make_table(np.random.default_rng(20261225))
    expected = full[(full["port"] == "LS") & (full["date"] < "2024-01-01")]
    expected = expected.sort_values(["signalname", "date"])["ret"].to_numpy() / 100.0
    got = out.sort_values(["signalname", "date"])["ret"].to_numpy()
    np.testing.assert_allclose(got, expected)


def test_other_port_and_decimal_unit(tmp_path: Path, rng: np.random.Generator) -> None:
    df = make_table(rng)
    path = tmp_path / "t.parquet"
    df.to_parquet(path, index=False)
    out = load_returns(path, schema=TableSchema(port="01", ret_unit="decimal"))
    raw = df[(df["port"] == "01") & (df["date"] < "2024-01-01")]
    assert len(out) == len(raw)
    assert out["ret"].abs().max() == pytest.approx(raw["ret"].abs().max())


def test_duplicates_are_judged_after_port_filter(tmp_path: Path, rng: np.random.Generator) -> None:
    df = make_table(rng)  # (signal, date) repeats across ports, which is fine
    path = tmp_path / "t.parquet"
    df.to_parquet(path, index=False)
    load_returns(path)
    dup = pd.concat([df, df[df["port"] == "LS"].iloc[[0]]])
    dup.to_parquet(path, index=False)
    with pytest.raises(SchemaError, match="duplicate"):
        load_returns(path)


def test_holdout_loader_converts_percent(table_path: Path, cfg: DataConfig) -> None:
    out = load_holdout_returns(table_path, reason="check units", data_config=cfg)
    assert out["ret"].abs().max() < 0.2  # percent noise of sd 2 would be far larger


def test_holdout_config_cannot_be_overridden(table_path: Path, cfg: DataConfig) -> None:
    moved = HoldoutConfig(
        first_month=pd.Period("2030-01", "M"), last_month=pd.Period("2031-12", "M")
    )
    with pytest.raises(TypeError):
        load_returns(table_path, holdout=moved)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        load_holdout_returns(  # type: ignore[call-arg]
            table_path, reason="x", holdout=moved, data_config=cfg
        )
    assert not hasattr(holdout_mod, "read_table")
    assert load_returns(table_path)["date"].max() < pd.Timestamp("2024-01-01")


def test_unlock_refused_without_holdout_months(
    tmp_path: Path, cfg: DataConfig, rng: np.random.Generator
) -> None:
    df = make_table(rng)
    path = tmp_path / "old.parquet"
    df[df["date"] < "2024-01-01"].to_parquet(path, index=False)
    with pytest.raises(HoldoutLockedError, match="no months"):
        load_holdout_returns(path, reason="empty", data_config=cfg)
    assert not cfg.holdout_log_path.exists()


def test_log_is_written_before_data_is_returned(
    table_path: Path, cfg: DataConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}
    real_append = holdout_mod._append_unlock_log

    def spy(c: DataConfig, reason: str, months: list[str], sha: str) -> None:
        real_append(c, reason, months, sha)
        # The line is on disk and complete at the moment control comes back, before the return.
        seen["line"] = c.holdout_log_path.read_text(encoding="utf-8")

    monkeypatch.setattr(holdout_mod, "_append_unlock_log", spy)
    out = load_holdout_returns(table_path, reason="order check", data_config=cfg)
    rec = json.loads(str(seen["line"]))
    assert rec["reason"] == "order check" and len(rec["months"]) == 24
    assert len(out) == 48


def test_failed_log_returns_nothing(
    table_path: Path, cfg: DataConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: object) -> None:
        raise HoldoutLockedError("log failed")

    monkeypatch.setattr(holdout_mod, "_append_unlock_log", boom)
    result = "untouched"
    with pytest.raises(HoldoutLockedError):
        result = load_holdout_returns(table_path, reason="r", data_config=cfg)  # type: ignore[assignment]
    assert result == "untouched"


def test_ports_meta_has_no_ret_and_respects_lock(table_path: Path) -> None:
    meta = read_ports_meta(table_path)
    assert list(meta.columns) == ["signalname", "port", "date", "Nlong", "Nshort"]
    assert "ret" not in meta.columns
    assert meta["date"].max() == pd.Timestamp("2023-12-31")
    with pytest.raises(SchemaError, match="ret"):
        read_ports_meta(table_path, columns=("signalname", "date", "ret"))
    with pytest.raises(SchemaError, match="date"):
        read_ports_meta(table_path, columns=("signalname",))


def test_ports_meta_parquet_never_loads_ret(
    tmp_path: Path, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.parquet"
    make_table(rng).to_parquet(path, index=False)
    import pyarrow.parquet as pq

    seen: list[list[str] | None] = []
    real = pq.read_table

    def spy(p: Path, columns: list[str] | None = None, **kw: object):  # type: ignore[no-untyped-def]
        seen.append(columns)
        return real(p, columns=columns, **kw)

    monkeypatch.setattr(holdout_mod.pq, "read_table", spy)
    read_ports_meta(path)
    assert seen == [["signalname", "port", "date", "Nlong", "Nshort"]]


def test_tz_aware_dates_are_rejected(tmp_path: Path, rng: np.random.Generator) -> None:
    df = make_table(rng)
    df["date"] = df["date"].dt.tz_localize("UTC")
    path = tmp_path / "tz.parquet"
    df.to_parquet(path, index=False)
    with pytest.raises(SchemaError, match="timezone"):
        load_returns(path)


def test_corrupt_parquet_raises_data_error(tmp_path: Path, cfg: DataConfig) -> None:
    path = tmp_path / "corrupt.parquet"
    path.write_bytes(b"this is not a parquet file")
    with pytest.raises(DataError, match="cannot read"):
        load_returns(path)
    with pytest.raises(DataError, match="cannot read"):
        load_holdout_returns(path, reason="r", data_config=cfg)
    with pytest.raises(DataError, match="cannot read"):
        read_ports_meta(path)
    assert not cfg.holdout_log_path.exists()


def test_parquet_missing_columns(tmp_path: Path, cfg: DataConfig, rng: np.random.Generator) -> None:
    path = tmp_path / "nocols.parquet"
    make_table(rng).drop(columns=["Nlong", "ret"]).to_parquet(path, index=False)
    with pytest.raises(SchemaError):
        load_returns(path)
    with pytest.raises(SchemaError):
        load_holdout_returns(path, reason="r", data_config=cfg)
    with pytest.raises(DataError, match="cannot read"):
        read_ports_meta(path)  # asks for Nlong, which is not in the file
    assert not cfg.holdout_log_path.exists()
