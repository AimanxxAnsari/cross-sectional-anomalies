"""Known-answer tests for csa.revision.survivor_specs on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision.survivor_specs import (
    break_even_fee_pct,
    fee_grid,
    first_failure,
    halves,
    measure_test,
    net_wide,
    nw_lag_table,
    restrict_start,
    run_spec,
    short_leg_fee,
    trim_months,
)


def _wide(n_months: int = 120, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=n_months, freq="M")
    data = {
        "strong": rng.normal(0.01, 0.01, n_months),
        "noise_a": rng.normal(0.0, 0.01, n_months),
        "noise_b": rng.normal(0.0, 0.01, n_months),
    }
    return pd.DataFrame(data, index=idx)


def _factors(n_months: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    idx = pd.period_range("2000-01", periods=n_months, freq="M")
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    return pd.DataFrame(rng.normal(0, 0.03, (n_months, 6)), index=idx, columns=cols)


def test_strong_signal_survives_noise_does_not() -> None:
    _table, summ = run_spec(_wide(), "raw", _factors())
    assert summ["n_tested"] == 3
    assert summ["survivors"] == "strong"


def test_unknown_measure_raises() -> None:
    with pytest.raises(StatsInputError):
        measure_test("nope", _factors())


def test_alpha_removes_pure_factor_exposure() -> None:
    fac = _factors()
    # a long-short that is only a market bet plus a small constant: CAPM alpha is the constant
    wide = pd.DataFrame({"bet": fac["Mkt-RF"] * 2 + 0.01})
    table, _ = run_spec(wide, "capm", fac)
    assert table["estimate_bps"].iloc[0] == pytest.approx(100.0, abs=1e-6)


def test_too_few_months_is_reported_not_dropped() -> None:
    _, summ = run_spec(_wide(30), "raw", _factors(30))
    assert summ["n_tested"] == 0
    assert summ["n_excluded"] == 3


def test_restrict_start_cuts_early_months() -> None:
    w = restrict_start(_wide(), "2005-01")
    assert w.index.min() == pd.Period("2005-01", freq="M")
    assert restrict_start(_wide(), None).shape == _wide().shape


def test_net_wide_is_gross_minus_cost_only_where_cost_exists() -> None:
    idx = pd.period_range("2000-01", periods=4, freq="M")
    gross = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04]}, index=idx)
    costs = pd.DataFrame(
        {
            "signalname": "A",
            "month": idx[:3],
            "cost": [0.001, 0.002, np.nan],
            "turnover": [1.0, 1.0, 1.0],
        }
    )
    out = net_wide(gross, costs, ["A", "missing"])
    assert list(out.columns) == ["A"]
    assert out["A"].iloc[0] == pytest.approx(0.009)
    assert out["A"].iloc[1] == pytest.approx(0.018)
    assert out["A"].iloc[2:].isna().all()


def test_short_leg_fee_is_a_twelfth_a_month() -> None:
    s = pd.Series([0.01, 0.02])
    out = short_leg_fee(s, 0.12)
    assert out.tolist() == pytest.approx([0.0, 0.01])
    with pytest.raises(StatsInputError):
        short_leg_fee(s, -0.01)


def test_fee_grid_shape() -> None:
    g = fee_grid()
    assert g[0] == 0.0 and g[-1] == pytest.approx(0.10)
    assert 0.0008 in g and 0.005 in g and 0.0055 not in g
    assert g == sorted(g)


def test_first_failure() -> None:
    assert first_failure([0.0, 0.1, 0.2], [True, True, False]) == 0.2
    assert np.isnan(first_failure([0.0, 0.1], [True, True]))


def test_halves_cover_index() -> None:
    idx = pd.period_range("2000-01", periods=5, freq="M")
    h = halves(idx)
    assert len(h["first_half"]) == 3 and len(h["second_half"]) == 2


def test_nw_lag_zero_matches_plain_t_and_registered_rule_is_labelled() -> None:
    wide = _wide()
    tab = nw_lag_table(wide)
    assert set(tab["lag_setting"]) == {"0", "2", "4", "8", "12", "18", "registered"}
    x = wide["strong"].to_numpy()
    plain_t = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    row = tab[(tab["signalname"] == "strong") & (tab["lag_setting"] == "0")].iloc[0]
    assert row["t"] == pytest.approx(plain_t, rel=1e-9)
    assert row["lags_used"] == 0
    reg = tab[(tab["signalname"] == "strong") & (tab["lag_setting"] == "registered")].iloc[0]
    assert reg["lags_used"] == int(4 * (120 / 100) ** (2 / 9))
    # BY is run inside each lag setting: three signals per setting
    assert (tab.groupby("lag_setting").size() == 3).all()


def test_trim_months_drops_exactly_the_extremes() -> None:
    idx = pd.period_range("2000-01", periods=10, freq="M")
    s = pd.Series(np.arange(10.0), index=idx)
    top, dropped_top = trim_months(s, 2, "top")
    assert dropped_top == [idx[8], idx[9]]
    assert top.isna().sum() == 2 and top.dropna().max() == 7.0
    bot, dropped_bot = trim_months(s, 3, "bottom")
    assert dropped_bot == list(idx[:3]) and bot.dropna().min() == 3.0
    with pytest.raises(StatsInputError):
        trim_months(s, 2, "middle")
    with pytest.raises(StatsInputError):
        trim_months(s, 10, "top")


def test_trimming_the_best_months_lowers_the_mean() -> None:
    s = _wide()["strong"]
    top, _ = trim_months(s, 6, "top")
    bot, _ = trim_months(s, 6, "bottom")
    assert top.mean() < s.mean() < bot.mean()


def test_break_even_fee_is_twelve_times_the_monthly_estimate() -> None:
    # 65.675 bps a month is 7.88% a year; 100 bps a month is 12%
    assert break_even_fee_pct(100.0) == pytest.approx(12.0)
    assert break_even_fee_pct(65.675463) == pytest.approx(7.881, abs=1e-3)
    # the fee that zeroes a series: its mean after the fee is zero
    s = pd.Series([0.01, 0.01, 0.01])
    fee = break_even_fee_pct(float(s.mean() * 1e4)) / 100.0
    assert short_leg_fee(s, fee).mean() == pytest.approx(0.0, abs=1e-12)
