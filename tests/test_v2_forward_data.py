"""Locked loaders for a new release: revision window and forward months, synthetic files only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.data import DataConfig, sha256_file
from csa.errors import AccessLogError, InsufficientForwardMonthsError, MissingSignalError
from csa.v2.forward_data import (
    balanced_month_count,
    load_forward_months,
    load_revision_window,
    read_forward_extent,
    release_last_month,
)


def make_release(
    path: Path,
    signals: tuple[str, ...] = ("A", "B"),
    start: str = "2023-01",
    end: str = "2027-12",
    drop: dict[str, list[str]] | None = None,
    seed: int = 1,
) -> pd.DataFrame:
    """OSAP-shaped file: LS and decile ports, dates on the 28th, returns in percent."""
    rng = np.random.default_rng(seed)
    dates = pd.period_range(start, end, freq="M")
    rows = []
    for s in signals:
        for p in ("01", "LS"):
            for d in dates:
                if p == "LS" and drop and str(d) in drop.get(s, []):
                    continue
                rows.append((s, p, d.to_timestamp() + pd.Timedelta(days=27), rng.normal(0.5, 2.0)))
    df = pd.DataFrame(rows, columns=["signalname", "port", "date", "ret"])
    df.to_csv(path, index=False)
    return df


def cfg_for(tmp_path: Path) -> DataConfig:
    return DataConfig(repo_root=tmp_path, holdout_log_path=tmp_path / "logs" / "holdout.jsonl")


def read_log(tmp_path: Path, name: str) -> list[dict[str, object]]:
    p = tmp_path / "logs" / name
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_revision_window_never_returns_2026(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    out = load_revision_window(f, signals=["A", "B"], reason="rev", data_config=cfg_for(tmp_path))
    assert out["date"].max() == pd.Timestamp("2025-12-31")
    assert (out["date"].dt.year <= 2025).all()
    assert set(out["signalname"]) == {"A", "B"}
    assert out["ret"].abs().max() < 0.2  # percent converted to decimals
    rec = read_log(tmp_path, "v2_revision_checks.jsonl")[0]
    assert rec["file_sha256"] == sha256_file(f)
    assert rec["signals"] == ["A", "B"]
    assert rec["months_last"] == "2025-12"
    assert rec["reason"] == "rev"
    assert {"timestamp_utc", "git_commit", "git_dirty", "n_months"} <= set(rec)


def test_revision_window_needs_reason_and_known_signals(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    with pytest.raises(AccessLogError):
        load_revision_window(f, signals=["A"], reason=" ", data_config=cfg_for(tmp_path))
    with pytest.raises(MissingSignalError):
        load_revision_window(f, signals=["Z"], reason="x", data_config=cfg_for(tmp_path))
    assert not (tmp_path / "logs" / "v2_revision_checks.jsonl").exists()


def test_forward_returns_exactly_n_balanced_months(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    out = load_forward_months(
        f, signals=["B", "A"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
    )
    assert out.shape == (12, 2)
    assert list(out.columns) == ["B", "A"]
    assert out.index.min() == pd.Timestamp("2026-01-31")
    assert out.index.max() == pd.Timestamp("2026-12-31")
    assert not out.isna().any().any()
    rec = read_log(tmp_path, "forward_unlocks.jsonl")[0]
    assert rec["look"] == 1
    assert rec["n_months"] == 12
    assert rec["months"][0] == "2026-01"
    assert len(rec["months"]) == 12


def test_forward_never_returns_months_before_2026(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    out = load_forward_months(
        f, signals=["A"], n_months=24, reason="look 2", data_config=cfg_for(tmp_path)
    )
    assert out.index.min() >= pd.Timestamp("2026-01-31")
    assert len(out) == 24
    assert out.index.max() == pd.Timestamp("2027-12-31")


def test_rows_not_balanced_when_a_signal_is_missing(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, drop={"B": ["2026-03", "2026-05"]})
    out = load_forward_months(
        f, signals=["A", "B"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
    )
    months = {str(m.to_period("M")) for m in out.index}
    assert "2026-03" not in months
    assert "2026-05" not in months
    assert out.index.max() == pd.Timestamp("2027-02-28")  # 12 balanced months, two skipped
    assert not out.isna().any().any()
    # A alone is balanced in those months.
    solo = load_forward_months(
        f, signals=["A"], n_months=12, reason="look 1 again", data_config=cfg_for(tmp_path)
    )
    assert "2026-03" in {str(m.to_period("M")) for m in solo.index}


def test_too_few_months_refuses_before_logging(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, end="2026-10")
    with pytest.raises(InsufficientForwardMonthsError):
        load_forward_months(
            f, signals=["A"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
        )
    assert not (tmp_path / "logs" / "forward_unlocks.jsonl").exists()


def test_too_few_balanced_months_with_a_gap_refuses(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, end="2026-12", drop={"B": ["2026-06"]})
    with pytest.raises(InsufficientForwardMonthsError):
        load_forward_months(
            f, signals=["A", "B"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
        )
    assert not (tmp_path / "logs").exists()


def test_log_is_written_before_data_is_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    # If the log cannot be written, nothing comes back.
    blocker = tmp_path / "logs"
    blocker.write_text("a file where the log folder should be")
    with pytest.raises(AccessLogError):
        load_forward_months(
            f, signals=["A"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
        )
    blocker.unlink()
    # And the order is log first, then return: the call order is recorded.
    import csa.v2.forward_data as fd

    calls: list[str] = []
    real = fd.append_audit_log

    def spy(path: Path, record: dict[str, object]) -> None:
        calls.append("log")
        real(path, record)

    monkeypatch.setattr(fd, "append_audit_log", spy)
    out = fd.load_forward_months(
        f, signals=["A"], n_months=12, reason="look 1", data_config=cfg_for(tmp_path)
    )
    calls.append("returned")
    assert calls == ["log", "returned"]
    assert len(out) == 12


def test_only_look_sizes_are_allowed(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f)
    with pytest.raises(InsufficientForwardMonthsError):
        load_forward_months(
            f, signals=["A"], n_months=13, reason="x", data_config=cfg_for(tmp_path)
        )


def test_forward_extent_counts_dates_only(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, signals=("A", "B"), end="2026-12", drop={"B": ["2026-01", "2026-02"]})
    ext = read_forward_extent(f, signals=["A", "B"])
    got = ext.set_index("signal")["n_forward_months"].to_dict()
    assert got == {"A": 12, "B": 10}
    assert set(ext.columns) == {"signal", "n_forward_months", "last_month", "present"}
    assert ext["present"].all()


def test_forward_extent_absent_name_does_not_raise(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, signals=("A",), end="2026-06")
    ext = read_forward_extent(f, signals=["A", "GONE"]).set_index("signal")
    assert ext.loc["GONE", "n_forward_months"] == 0
    assert pd.isna(ext.loc["GONE", "last_month"])
    assert not ext.loc["GONE", "present"]
    assert ext.loc["A", "present"]
    assert ext.loc["A", "n_forward_months"] == 6


def test_release_last_month_is_max_over_all_signals(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, signals=("A", "B"), end="2027-03", drop={"B": ["2027-03"]})
    assert release_last_month(f) == pd.Period("2027-03", "M")


def test_balanced_month_count_with_a_hole(tmp_path: Path) -> None:
    f = tmp_path / "rel.csv"
    make_release(f, signals=("A", "B"), end="2026-12", drop={"B": ["2026-05"]})
    assert balanced_month_count(f, signals=["A", "B"]) == 11
    assert balanced_month_count(f, signals=["A"]) == 12
    with pytest.raises(MissingSignalError):
        balanced_month_count(f, signals=["A", "NOPE"])
