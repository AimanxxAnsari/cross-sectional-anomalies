"""E1: Sharpe inputs, predictive interval formula, coverage logic, committed posterior script."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.stats import shrink
from csa.v2.eb_check import (
    fit_family,
    forward_sharpes,
    forward_var,
    predictive_interval,
    predictive_table,
    score_predictions,
    sharpe_inputs,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v2_commit_eb_posteriors.py"


def family(rng: np.random.Generator, n: int = 40) -> tuple[pd.DataFrame, pd.Series]:
    names = [f"S{i}" for i in range(n)]
    sd = pd.Series(rng.uniform(0.01, 0.05, n), index=names)
    true = rng.normal(0.004, 0.003, n)
    se = sd / math.sqrt(150) * 1.1
    mean = true + rng.normal(0.0, 1.0, n) * se
    gross = pd.DataFrame({"signalname": names, "mean": mean, "se": se.to_numpy()})
    return gross, sd


def test_sharpe_inputs_follow_the_registered_unit(rng: np.random.Generator) -> None:
    gross, sd = family(rng)
    tab = sharpe_inputs(gross, sd)
    r = gross.iloc[3]
    assert tab.loc[3, "sharpe"] == pytest.approx(r["mean"] / sd.iloc[3] * math.sqrt(12))
    assert tab.loc[3, "se_sharpe"] == pytest.approx(r["se"] / sd.iloc[3] * math.sqrt(12))
    # The t statistic is unchanged by the unit.
    assert (tab["sharpe"] / tab["se_sharpe"]).to_numpy() == pytest.approx(
        (gross["mean"] / gross["se"]).to_numpy()
    )


def test_sharpe_inputs_reject_missing_sd(rng: np.random.Generator) -> None:
    gross, sd = family(rng)
    with pytest.raises(StatsInputError):
        sharpe_inputs(gross, sd.iloc[:-1])
    with pytest.raises(StatsInputError):
        sharpe_inputs(gross, sd * 0.0)
    with pytest.raises(StatsInputError):
        sharpe_inputs(gross.drop(columns="se"), sd)


def test_forward_var_is_lo_2002_in_annual_units() -> None:
    assert forward_var(0.0, 12) == pytest.approx(1.0)  # 12 / 12
    assert forward_var(0.0, 36) == pytest.approx(12 / 36)
    sr = 1.2
    assert forward_var(sr, 24) == pytest.approx(12 / 24 * (1 + 0.5 * (sr / math.sqrt(12)) ** 2))
    with pytest.raises(StatsInputError):
        forward_var(0.5, 1)


def test_interval_formula() -> None:
    lo, hi = predictive_interval(0.6, 0.2, 24)
    half = 1.96 * math.sqrt(0.2**2 + forward_var(0.6, 24))
    assert lo == pytest.approx(0.6 - half, abs=1e-3)
    assert hi == pytest.approx(0.6 + half, abs=1e-3)
    assert (lo + hi) / 2 == pytest.approx(0.6)
    # More months make it narrower.
    lo36, hi36 = predictive_interval(0.6, 0.2, 36)
    assert hi36 - lo36 < hi - lo
    with pytest.raises(StatsInputError):
        predictive_interval(0.6, -0.1, 24)


def test_fit_matches_shrink_and_table_shape(rng: np.random.Generator) -> None:
    gross, sd = family(rng)
    tab = sharpe_inputs(gross, sd)
    fit = fit_family(tab)
    res = shrink(tab["sharpe"].to_numpy(), tab["se_sharpe"].to_numpy())
    assert fit.table["posterior_mean"].to_numpy() == pytest.approx(res.posterior_mean)
    pool = ["S1", "S5", "S9"]
    pred = predictive_table(fit, pool)
    assert list(pred["signalname"]) == pool
    assert {"pi_low_12", "pi_high_12", "pi_low_36", "pi_high_36", "mu0", "tau"} <= set(pred.columns)
    assert (pred["pi_high_12"] > pred["pi_low_12"]).all()
    assert (pred["pi_high_12"] - pred["pi_low_12"] > pred["pi_high_36"] - pred["pi_low_36"]).all()
    with pytest.raises(StatsInputError):
        predictive_table(fit, ["nope"])


def test_coverage_counts_inside_and_closer(rng: np.random.Generator) -> None:
    gross, sd = family(rng)
    fit = fit_family(sharpe_inputs(gross, sd))
    pool = ["S1", "S2", "S3"]
    pred = predictive_table(fit, pool)
    row = pred.set_index("signalname")
    inside = float(row.loc["S1", "posterior_mean"])
    above = float(row.loc["S2", "pi_high_24"]) + 0.5
    below = float(row.loc["S3", "pi_low_24"]) - 0.5
    scored, n_in, n_tot = score_predictions(pred, {"S1": inside, "S2": above, "S3": below}, 24)
    assert (n_in, n_tot) == (1, 3)
    assert scored["inside"].tolist() == [True, False, False]
    # S1's forward Sharpe equals the posterior mean, so it is closer to it than to the raw one
    # unless shrinkage did nothing.
    assert bool(scored.set_index("signalname").loc["S1", "closer_to_eb"]) == (
        abs(inside - row.loc["S1", "v1_sharpe"]) > 0
    )
    with pytest.raises(StatsInputError):
        score_predictions(pred, {"S1": 0.1}, 24)
    with pytest.raises(StatsInputError):
        score_predictions(pred, {}, 18)


def test_forward_sharpes(rng: np.random.Generator) -> None:
    m = pd.DataFrame(rng.normal(0.01, 0.03, (24, 2)), columns=["A", "B"])
    got = forward_sharpes(m)
    assert got["A"] == pytest.approx(m["A"].mean() / m["A"].std(ddof=1) * math.sqrt(12))


def test_script_runs_from_csvs_only(tmp_path: Path, rng: np.random.Generator) -> None:
    gross, sd = family(rng, 30)
    gross.to_csv(tmp_path / "gross.csv", index=False)
    pd.DataFrame({"signalname": sd.index, "sd": sd.to_numpy()}).to_csv(
        tmp_path / "sd.csv", index=False
    )
    pd.DataFrame(
        {"signalname": ["S1", "S2", "S3", "S4"], "included": [True, True, False, True]}
    ).to_csv(tmp_path / "pool.csv", index=False)
    out = tmp_path / "out.csv"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--gross",
            str(tmp_path / "gross.csv"),
            "--sd",
            str(tmp_path / "sd.csv"),
            "--pool",
            str(tmp_path / "pool.csv"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    df = pd.read_csv(out)
    assert list(df["signalname"]) == ["S1", "S2", "S4"]
    assert df["n_family"].eq(30).all()
    assert (df["pi_high_12"] > df["posterior_mean"]).all()


def test_script_fails_clearly_without_sd(tmp_path: Path, rng: np.random.Generator) -> None:
    gross, _ = family(rng, 30)
    gross.to_csv(tmp_path / "gross.csv", index=False)
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--gross",
            str(tmp_path / "gross.csv"),
            "--sd",
            str(tmp_path / "missing.csv"),
            "--out",
            str(tmp_path / "out.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "sd" in proc.stderr.lower()
    assert not (tmp_path / "out.csv").exists()
