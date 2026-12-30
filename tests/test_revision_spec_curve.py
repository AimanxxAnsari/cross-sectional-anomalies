"""Tests for the R8 specification curve helpers, on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision import mean_row
from csa.revision.spec_curve import (
    CORRECTION_NAMES,
    GRID_SIZE,
    CellResult,
    build_grid,
    by_choice_table,
    by_signal_table,
    cell_result,
    family_cell,
    hac_mean_fast,
    lags_from_setting,
    ols_hac_reference,
    registered_check,
    summarise_curve,
    summary_table,
)


def synthetic_wide(seed: int = 7, months: int = 120, n_noise: int = 30) -> pd.DataFrame:
    """One planted strong signal and pure-noise columns, monthly decimals."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2005-01", periods=months, freq="M")
    data = {"strong": 0.02 + rng.normal(0, 0.02, months)}
    for i in range(n_noise):
        data[f"noise{i}"] = rng.normal(0, 0.02, months)
    return pd.DataFrame(data, index=idx)


def test_grid_size_and_unique() -> None:
    grid = build_grid()
    assert len(grid) == GRID_SIZE == 1944
    assert grid["spec_id"].is_unique
    assert grid.drop(columns=["spec_id", "is_registered"]).duplicated().sum() == 0


def test_exactly_one_registered_row() -> None:
    grid = build_grid()
    reg = grid.loc[grid["is_registered"]]
    assert len(reg) == 1
    row = reg.iloc[0]
    assert (row["measure"], row["weighting"], row["correction"]) == ("raw", "original", "by")
    assert row["lag_setting"] == "registered" and row["sample_start"] == "all"


def test_lag_settings() -> None:
    assert lags_from_setting("registered") is None
    assert lags_from_setting("12") == 12
    with pytest.raises(StatsInputError):
        lags_from_setting("4")


def test_planted_signal_survives_and_noise_mostly_not() -> None:
    wide = synthetic_wide()
    table = family_cell(wide, "raw", None, "registered")
    assert table is not None
    for corr in CORRECTION_NAMES:
        res = cell_result(table, corr, wide.shape[1])
        assert "strong" in res.survivors
        assert len(res.survivors) <= 3  # BY, BH and Holm control false discoveries


@pytest.mark.parametrize("lags", [0, 4, 12, None])
def test_vectorised_equals_reference(lags: int | None) -> None:
    rng = np.random.default_rng(3)
    e = rng.normal(0, 1, 200)
    y = 0.1 + 0.4 * np.r_[0.0, e[:-1]] + e  # autocorrelated, so lags matter
    ref = mean_row(pd.Series(y), lags=lags)
    mean, se, t, p = hac_mean_fast(y, lags)
    assert mean * 1e4 == pytest.approx(ref["estimate_bps"], abs=1e-9)
    assert se * 1e4 == pytest.approx(ref["se_bps"], abs=1e-9)
    assert t == pytest.approx(ref["t"], abs=1e-9)
    assert p == pytest.approx(ref["p"], abs=1e-9)
    if lags is not None:
        m, s = ols_hac_reference(y, lags)
        assert m == pytest.approx(mean, abs=1e-12)
        assert s == pytest.approx(se, abs=1e-9)


def fake_results(grid: pd.DataFrame) -> dict[str, CellResult]:
    """Every cell tests a, b, c; a always survives, b survives only under BY."""
    out = {}
    for rec in grid.to_dict("records"):
        surv = ("a", "b") if rec["correction"] == "by" else ("a",)
        out[str(rec["spec_id"])] = CellResult(("a", "b", "c"), surv, 0)
    return out


def test_share_arithmetic_and_summary() -> None:
    grid = build_grid()
    res = fake_results(grid)
    names = ["a", "b", "c"]
    by_sig = by_signal_table(res, grid, ["a"], names)
    row = by_sig.set_index("signalname")
    assert row.loc["a", "share_survive"] == 1.0
    assert row.loc["b", "share_survive"] == pytest.approx(1 / 3)
    assert row.loc["b", "share_survive_by"] == 1.0
    assert row.loc["c", "share_survive"] == 0.0
    assert list(by_sig["signalname"]) == ["a", "b", "c"]
    assert not registered_check(res, grid, ["a"])  # registered cell is BY and holds a and b
    curve = summarise_curve(grid, res, ["a"], names)
    assert curve["n_survivors"].isin([1, 2]).all()
    summ = summary_table(curve, by_sig, 2).set_index("item")["value"]
    assert summ["n_specs"] == 1944
    assert summ["share_equal_to_registered"] == pytest.approx(1 / 3)
    assert summ["n_signals_never_survive"] == 1
    assert summ["n_signals_survive_ge_100pct_of_specs"] == 1
    choice = by_choice_table(curve)
    one = choice.query("block == 'one_at_a_time' and choice == 'correction' and value == 'holm'")
    assert one["median"].iloc[0] == 1


def test_empty_cell_is_reported() -> None:
    wide = synthetic_wide(months=40)  # under the 60 month minimum
    assert family_cell(wide, "raw", None, "registered") is None
    res = cell_result(None, "by", 31)
    assert res.n_excluded == 31 and res.survivors == ()
