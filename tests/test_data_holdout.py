"""Holdout lock tests. Synthetic CSV and parquet fixtures in tmp_path, log path redirected."""

import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.data import DataConfig, load_holdout_returns, load_returns
from csa.errors import HoldoutLockedError, SchemaError


def make_table(rng: np.random.Generator) -> pd.DataFrame:
    # 2023-01 to 2026-03: pre-holdout, holdout, and post-holdout months
    dates = pd.period_range("2023-01", "2026-03", freq="M").to_timestamp(how="end").normalize()
    df = pd.DataFrame([(s, d) for s in ("A", "B") for d in dates], columns=["signalname", "date"])
    df["ret"] = rng.normal(0.0, 0.02, len(df))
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
    assert set(rec) == {"timestamp_utc", "reason", "git_commit", "months"}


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
