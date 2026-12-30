"""Known-answer tests for csa.revision.costs_power, on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision.costs_power import (
    annual_from_monthly,
    compare_to_published,
    cost_status,
    daily_to_monthly,
    h4_ols_rows,
    leg_agreement,
    leg_signal_means,
    min_detectable_effect,
    months_needed,
    normal_interval,
    normal_power,
    parse_daily_factor,
    simulate_holdout_power,
)

Z95 = 1.6448536269514722
Z80 = 0.8416212335729143


def test_normal_power_is_alpha_under_the_null() -> None:
    assert normal_power(0.0, 1.0, alpha=0.05) == pytest.approx(0.05, abs=1e-12)


def test_normal_power_at_the_detectable_effect_is_the_target() -> None:
    se = 3.7
    mde = min_detectable_effect(se, alpha=0.05, power=0.8)
    assert normal_power(mde, se, alpha=0.05) == pytest.approx(0.8, abs=1e-12)


def test_min_detectable_effect_known_answer() -> None:
    # (z_0.95 + z_0.80) * se = 2.4865 * se for one-sided 5% and 80% power.
    assert min_detectable_effect(2.0) == pytest.approx(2.0 * (Z95 + Z80), abs=1e-9)
    assert min_detectable_effect(1.0) == pytest.approx(2.4864748605, abs=1e-6)


def test_normal_interval_known_answer() -> None:
    lo, hi = normal_interval(1.0, 2.0)
    assert lo == pytest.approx(1.0 - 1.959963984540054 * 2.0)
    assert hi == pytest.approx(1.0 + 1.959963984540054 * 2.0)


def test_power_functions_reject_nonpositive_se() -> None:
    with pytest.raises(StatsInputError):
        normal_power(1.0, 0.0)
    with pytest.raises(StatsInputError):
        min_detectable_effect(-1.0)


def test_simulated_power_is_near_one_for_a_huge_effect_and_small_under_the_null() -> None:
    kw = {"n_months": 24, "n_paths": 60, "n_boot": 400, "block_length": 3, "seed": 7}
    big = simulate_holdout_power(0.05, 0.01, **kw)
    null = simulate_holdout_power(0.0, 0.01, **kw)
    assert big["rejection_rate"] > 0.95
    assert null["rejection_rate"] < 0.25


def test_simulated_power_is_reproducible() -> None:
    kw = {"n_months": 24, "n_paths": 20, "n_boot": 200, "block_length": 3, "seed": 11}
    a = simulate_holdout_power(0.01, 0.03, **kw)
    b = simulate_holdout_power(0.01, 0.03, **kw)
    assert a == b


def test_h4_rows_recover_an_exact_linear_relation() -> None:
    rng = np.random.default_rng(1)
    spread = rng.uniform(30, 150, 40)
    ins = rng.uniform(0, 100, 40)
    noise = rng.normal(0, 1e-6, 40)
    df = pd.DataFrame({"decay_bps": 5 - 0.2 * spread + 0.5 * ins + noise, "spread_bps": spread})
    df["in_sample_mean_bps"] = ins
    rows = h4_ols_rows(df, ["spread_bps", "in_sample_mean_bps"], "m", "s")
    est = {r["term"]: r["estimate"] for r in rows}
    assert est["spread_bps"] == pytest.approx(-0.2, abs=1e-4)
    assert est["in_sample_mean_bps"] == pytest.approx(0.5, abs=1e-4)
    assert rows[0]["n"] == 40.0


def test_h4_rows_need_enough_observations() -> None:
    df = pd.DataFrame({"decay_bps": [1.0, 2.0], "spread_bps": [1.0, 2.0]})
    with pytest.raises(StatsInputError):
        h4_ols_rows(df, ["spread_bps"], "m", "s")


def test_cost_status_labels() -> None:
    val = pd.DataFrame(
        {
            "signalname": ["A", "B", "C"],
            "status": ["pass", "fail", "unsupported"],
            "reason": [None, None, "filter"],
            "share_within_5pct": [1.0, 0.5, None],
        }
    )
    out = cost_status(["A", "B", "C", "D"], val, {"A", "B"}).set_index("signalname")
    assert out.loc["A", "cost_status"] == "validated"
    assert out.loc["B", "cost_status"] == "unvalidated"
    assert out.loc["C", "cost_status"] == "no_cost"
    assert out.loc["D", "cost_status"] == "no_cost"
    assert out.loc["D", "validation_status"] == "missing"


def _toy_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Month number 24000 is January 2000. Stocks 1 and 2 are long, 3 and 4 short, from 24000.
    rows = [(p, 200001, v) for p, v in [(1, 10.0), (2, 8.0), (3, -4.0), (4, -6.0)]]
    panel = pd.DataFrame(rows, columns=["permno", "yyyymm", "value"])
    members = pd.DataFrame({"permno": [1, 2, 3, 4], "month": [24001] * 4, "leg": [1, 1, -1, -1]})
    return panel, members


def test_leg_signal_means_uses_the_lagged_signal() -> None:
    panel, members = _toy_panel()
    out = leg_signal_means(panel, members, lag=1)
    assert out.loc[0, "month"] == 24001
    assert out.loc[0, "mean_long"] == pytest.approx(9.0)
    assert out.loc[0, "mean_short"] == pytest.approx(-5.0)
    assert leg_signal_means(panel, members, lag=0).empty


def test_compare_to_published_signed_and_unsigned() -> None:
    rebuilt = pd.DataFrame({"month": [24001], "mean_long": [-9.0], "mean_short": [5.0]})
    # Sign -1: the signed long average is +9 and the signed short average is -5.
    published = pd.DataFrame(
        {"month": [24001, 24001], "port": ["05", "01"], "signallag": [9.0, -5.0]}
    )
    ok = compare_to_published(rebuilt, published, -1, "05", "signed")
    assert ok["sign_match"] and ok["direction_match"]
    assert ok["median_rel_diff_long"] == pytest.approx(0.0)
    bad = compare_to_published(rebuilt, published, -1, "05", "unsigned")
    assert not (bad["sign_match"] and bad["direction_match"])


def test_compare_to_published_treats_inf_as_missing() -> None:
    rebuilt = pd.DataFrame({"month": [1, 2], "mean_long": [2.0, 2.0], "mean_short": [-1.0, -1.0]})
    published = pd.DataFrame(
        {
            "month": [1, 1, 2, 2],
            "port": ["05", "01", "05", "01"],
            "signallag": [np.inf, -1.0, 2.0, -1.0],
        }
    )
    out = compare_to_published(rebuilt, published, 1, "05")
    assert out["months_compared"] == 1.0
    assert out["sign_match"]


def test_compare_to_published_rejects_unknown_convention() -> None:
    rebuilt = pd.DataFrame({"month": [1], "mean_long": [1.0], "mean_short": [-1.0]})
    published = pd.DataFrame({"month": [1, 1], "port": ["05", "01"], "signallag": [1.0, -1.0]})
    with pytest.raises(StatsInputError):
        compare_to_published(rebuilt, published, 1, "05", "other")


def _published(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["month", "port", "signallag"])


def test_leg_agreement_counts_every_class_once() -> None:
    # six months. Long leg: exact, 4% off, 6% off, published inf, published NaN, rebuilt absent.
    reb = pd.DataFrame(
        {"month": [1, 2, 3, 4, 5], "mean_long": [10.0, 10.4, 10.6, 5.0, 5.0], "mean_short": 1.0}
    )
    pub = _published(
        [(m, "05", v) for m, v in zip(range(1, 7), [10, 10, 10, np.inf, np.nan, 10], strict=True)]
        + [(m, "01", 1.0) for m in range(1, 6)]
    )
    out = leg_agreement(reb, pub, 1, "05", pub_cut=3)
    assert out["published_months_long"] == 6
    assert out["published_months_post_long"] == 3
    assert out["published_infinite_long"] == 1
    assert out["published_missing_long"] == 1
    assert out["rebuilt_missing_long"] == 1
    assert out["comparable_long"] == 3
    assert out["within_long"] == 2
    assert out["share_long"] == pytest.approx(2 / 3)
    assert out["share_short"] == 1.0
    assert out["agree"] is False


def test_leg_agreement_sign_and_agree_threshold() -> None:
    # the signed convention multiplies the rebuilt averages by sign; 24 of 25 months is 96%.
    months = list(range(1, 26))
    reb = pd.DataFrame({"month": months, "mean_long": -2.0, "mean_short": -1.0})
    long_vals = [-2.0] * 24 + [-3.0]
    pub = _published(
        [(m, "05", v) for m, v in zip(months, long_vals, strict=True)]
        + [(m, "01", -1.0) for m in months]
    )
    assert leg_agreement(reb, pub, 1, "05", 0)["agree"] is True
    flipped = leg_agreement(reb, pub, -1, "05", 0)
    assert flipped["within_long"] == 0
    assert flipped["agree"] is False


def test_leg_agreement_zero_published_value() -> None:
    reb = pd.DataFrame({"month": [1, 2], "mean_long": [0.0, 0.1], "mean_short": [0.0, 0.0]})
    pub = _published([(m, p, 0.0) for m in (1, 2) for p in ("05", "01")])
    out = leg_agreement(reb, pub, 1, "05", 0)
    assert out["within_long"] == 1
    assert out["within_short"] == 2


def test_months_needed_known_answer() -> None:
    # effect equal to one sd: n = (1.6449 + 0.8416)^2 = 6.1825
    assert months_needed(1.0, 1.0) == pytest.approx((Z95 + Z80) ** 2, abs=1e-9)
    # four times the sd per month needs 16 times the months
    assert months_needed(0.25, 1.0) == pytest.approx(16 * months_needed(1.0, 1.0))
    with pytest.raises(StatsInputError):
        months_needed(-0.1, 1.0)


def test_months_needed_gives_target_power() -> None:
    n = months_needed(0.0066, 0.041)
    assert normal_power(0.0066, 0.041 / np.sqrt(n)) == pytest.approx(0.8, abs=1e-9)


def test_parse_daily_factor_drops_later_rows_and_converts_percent() -> None:
    text = "header\n,Mom\n20231229, 0.50\n20240102, 9.99\nCopyright line\n"
    out = parse_daily_factor(text, 20231231)
    assert list(out.values) == pytest.approx([0.005])
    assert out.index.max() == pd.Timestamp("2023-12-29")
    with pytest.raises(StatsInputError):
        parse_daily_factor("nothing here", 20231231)


def test_daily_to_monthly_compound_and_sum() -> None:
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03"])
    d = pd.Series([0.10, 0.10, -0.05], index=idx)
    comp = daily_to_monthly(d)
    assert comp.iloc[0] == pytest.approx(1.1 * 1.1 - 1.0)
    assert comp.iloc[1] == pytest.approx(-0.05)
    assert daily_to_monthly(d, "sum").iloc[0] == pytest.approx(0.2)
    with pytest.raises(StatsInputError):
        daily_to_monthly(d, "mean")


def test_annual_from_monthly_known_answer() -> None:
    flat = pd.Series([0.01] * 24)
    out = annual_from_monthly(flat)
    assert out["simple_mean_x12_pct"] == pytest.approx(12.0)
    assert out["compounded_annual_pct"] == pytest.approx((1.01**12 - 1.0) * 100.0)
    # zero mean in simple terms but a loss when compounded
    up_down = pd.Series([0.1, -0.1] * 12)
    ud = annual_from_monthly(up_down)
    assert ud["simple_mean_x12_pct"] == pytest.approx(0.0, abs=1e-12)
    assert ud["compounded_annual_pct"] < 0
