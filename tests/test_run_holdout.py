"""H5 script tests on synthetic files only. The real holdout is never read here."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa import pipeline
from csa.data import DataConfig
from csa.errors import HoldoutLockedError, StatsInputError
from csa.registered import REGISTERED

_spec = importlib.util.spec_from_file_location(
    "run_holdout", Path(__file__).resolve().parents[1] / "scripts" / "run_holdout.py"
)
assert _spec and _spec.loader
rh = importlib.util.module_from_spec(_spec)
sys.modules["run_holdout"] = rh
_spec.loader.exec_module(rh)

NAMES = ("A", "B", "C")


def make_ports(rng: np.random.Generator) -> pd.DataFrame:
    """OSAP-shaped LS rows, ret in percent, 2022-01 to 2026-03 (past the holdout end)."""
    dates = pd.period_range("2022-01", "2026-03", freq="M").to_timestamp(how="end").normalize()
    rows = [(s, "LS", d) for s in NAMES for d in dates]
    df = pd.DataFrame(rows, columns=["signalname", "port", "date"])
    df["ret"] = rng.normal(1.0, 2.0, len(df))
    df["Nlong"] = 10
    df["Nshort"] = 12
    return df


def make_costs(cost: float = 0.002) -> pd.DataFrame:
    months = pd.period_range("2024-01", "2025-12", freq="M").to_timestamp(how="end").normalize()
    rows = [(s, m) for s in NAMES for m in months]
    df = pd.DataFrame(rows, columns=["signalname", "month"])
    df["cost"] = cost
    return df


def h_frame(p_by: dict[str, float], mean: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"signalname": list(p_by), "p_by": list(p_by.values()), "mean": list(mean.values())}
    )


@pytest.fixture
def setup(tmp_path: Path, rng: np.random.Generator) -> tuple[dict[str, Path], DataConfig]:
    ports = make_ports(rng)
    ports.to_parquet(tmp_path / "ports.parquet", index=False)
    make_costs().to_parquet(tmp_path / "costs.parquet", index=False)
    h_frame({"A": 0.01, "B": 0.2, "C": 0.03}, {"A": 0.005, "B": 0.004, "C": -0.001}).to_csv(
        tmp_path / "h3.csv", index=False
    )
    h_frame({"A": 0.01, "B": 0.02, "C": 0.5}, {"A": 0.01, "B": 0.01, "C": 0.01}).to_csv(
        tmp_path / "h2.csv", index=False
    )
    pd.DataFrame({"signalname": list(NAMES), "included_h2": [True, True, False]}).to_csv(
        tmp_path / "family.csv", index=False
    )
    paths = {
        "returns": tmp_path / "ports.parquet",
        "costs": tmp_path / "costs.parquet",
        "h3_primary": tmp_path / "h3.csv",
        "h2_gross": tmp_path / "h2.csv",
        "family": tmp_path / "family.csv",
        "out_dir": tmp_path / "out",
    }
    cfg = DataConfig(
        raw_dir=tmp_path / "raw",
        manifest_path=tmp_path / "m.json",
        holdout_log_path=tmp_path / "logs" / "unlocks.jsonl",
        repo_root=tmp_path,
    )
    return paths, cfg


def test_selects_only_positive_by_survivors(setup) -> None:
    paths, _ = setup
    sel = rh.select(paths, REGISTERED)
    assert sel.names == ["A"]  # C has p_by < q but a negative mean
    assert sel.basis == "h3_primary_net" and sel.net


def test_fallback_chain(setup) -> None:
    paths, _ = setup
    h_frame({"A": 0.5}, {"A": 0.01}).to_csv(paths["h3_primary"], index=False)
    sel = rh.select(paths, REGISTERED)
    assert sel.names == ["A", "B"] and sel.basis == "h2_gross" and not sel.net
    h_frame({"A": 0.5}, {"A": 0.01}).to_csv(paths["h2_gross"], index=False)
    sel = rh.select(paths, REGISTERED)
    assert sel.names == ["A", "B"] and sel.basis == "average_predictor_gross"


def test_run_uses_holdout_months_net_of_cost_and_logs_once(setup) -> None:
    paths, cfg = setup
    summary, panel = rh.run(paths, cfg, require_clean_tree=False)
    row = summary.iloc[0]
    assert row["n_months"] == 24 and row["n_missing_months"] == 0
    assert panel["month"].iloc[0] == "2024-01" and panel["month"].iloc[-1] == "2025-12"
    # net = gross - cost, and the cost of 20 bps comes straight from the cost file
    assert row["mean_cost_bps"] == pytest.approx(20.0)
    assert row["mean_bps"] == pytest.approx(row["mean_gross_bps"] - 20.0)
    ports = pd.read_parquet(paths["returns"])
    a = ports[(ports.signalname == "A") & ports.date.between("2024-01-01", "2025-12-31")]
    assert row["mean_gross_bps"] == pytest.approx(a["ret"].mean() * 100)  # percent to bps
    lines = cfg.holdout_log_path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["months"][-1] == "2025-12"
    assert (paths["out_dir"] / "h5_holdout.csv").exists()


def test_uses_registered_bootstrap_settings(setup, monkeypatch) -> None:
    paths, cfg = setup
    seen = {}
    real = pipeline.pooled_mean_bootstrap

    def spy(x, **kw):
        seen.update(kw)
        return real(x, **kw)

    monkeypatch.setattr(pipeline, "pooled_mean_bootstrap", spy)
    rh.run(paths, cfg, require_clean_tree=False)
    assert seen["block_length"] == REGISTERED.holdout_block_length
    assert seen["n_boot"] == REGISTERED.holdout_n_boot
    assert seen["rng"] == REGISTERED.seed
    assert seen["alternative"] == "greater"


def test_refuses_a_second_unlock(setup) -> None:
    paths, cfg = setup
    rh.run(paths, cfg, require_clean_tree=False)
    with pytest.raises(HoldoutLockedError, match="already"):
        rh.run(paths, cfg, require_clean_tree=False)
    assert len(cfg.holdout_log_path.read_text().strip().splitlines()) == 1


def test_missing_cost_month_refuses_before_the_unlock(setup) -> None:
    paths, cfg = setup
    c = make_costs()
    c = c[~((c.signalname == "A") & (c.month == pd.Timestamp("2024-06-30")))]
    c.to_parquet(paths["costs"], index=False)
    with pytest.raises(StatsInputError, match="missing months"):
        rh.run(paths, cfg, require_clean_tree=False)
    assert not cfg.holdout_log_path.exists()


def test_missing_return_month_is_reported_not_filled(setup) -> None:
    paths, cfg = setup
    ports = pd.read_parquet(paths["returns"])
    drop = (ports.signalname == "A") & (ports.date == pd.Timestamp("2024-06-30"))
    ports[~drop].to_parquet(paths["returns"], index=False)
    summary, panel = rh.run(paths, cfg, require_clean_tree=False)
    assert summary.iloc[0]["n_months"] == 23
    assert summary.iloc[0]["n_missing_months"] == 1
    assert not panel.loc[panel["month"] == "2024-06", "complete"].item()


def test_survives_column_mismatch_refuses_before_the_unlock(setup) -> None:
    paths, cfg = setup
    h3 = pd.read_csv(paths["h3_primary"])
    h3["survives"] = [False, True, False]
    h3.to_csv(paths["h3_primary"], index=False)
    with pytest.raises(StatsInputError, match="differ"):
        rh.run(paths, cfg, require_clean_tree=False)
    assert not cfg.holdout_log_path.exists()
