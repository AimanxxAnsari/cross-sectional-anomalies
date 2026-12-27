"""Known-answer tests for csa.revision.costs_power, on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision.costs_power import (
    compare_to_published,
    cost_status,
    h4_ols_rows,
    leg_signal_means,
    min_detectable_effect,
    normal_interval,
    normal_power,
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
