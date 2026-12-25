import numpy as np
import pandas as pd
import pytest

from csa.costs import (
    CostInputError,
    PortfolioRules,
    UnsupportedRuleError,
    build_membership,
    leg_counts,
    rules_from_signal_doc,
)


def panel(values_by_month: dict[int, list[float]]) -> pd.DataFrame:
    rows = [(i + 1, ym, v) for ym, vals in values_by_month.items() for i, v in enumerate(vals)]
    return pd.DataFrame(rows, columns=["permno", "yyyymm", "value"])


def rules(**kw) -> PortfolioRules:
    base = dict(quantile=0.2, period=1, start_month=1, sign=1, signal_lag=1)
    return PortfolioRules(**{**base, **kw})


def test_top_and_bottom_fifth_of_ten_stocks():
    p = panel({200001: list(range(10))})
    m = build_membership(p, rules())
    long_ids = set(m.loc[m["leg"] == 1, "permno"])
    short_ids = set(m.loc[m["leg"] == -1, "permno"])
    assert long_ids == {9, 10}  # values 8 and 9
    assert short_ids == {1, 2}  # values 0 and 1


def test_sign_flips_legs():
    p = panel({200001: list(range(10))})
    m = build_membership(p, rules(sign=-1))
    assert set(m.loc[m["leg"] == 1, "permno"]) == {1, 2}


def test_signal_lag_shifts_holding_month():
    p = panel({200001: list(range(10))})
    m1 = build_membership(p, rules(signal_lag=1))
    m0 = build_membership(p, rules(signal_lag=0))
    assert m1["month"].min() == m0["month"].min() + 1


def test_missing_values_dropped():
    vals = [np.nan, np.nan, *range(10)]
    m = build_membership(panel({200001: vals}), rules())
    assert leg_counts(m).loc[0, "nlong"] == 2


def test_ties_inclusive_vs_strict():
    vals = [0.0] * 5 + [1.0] * 5
    p = panel({200001: vals})
    assert leg_counts(build_membership(p, rules(ties="inclusive"))).loc[0, "nshort"] == 5
    assert build_membership(p, rules(ties="strict")).empty


def test_annual_rebalance_holds_twelve_months_from_start_month():
    months = [200000 + 100 * (i // 12) + (i % 12) + 1 for i in range(24)]
    p = panel({ym: list(np.random.default_rng(ym).normal(size=10)) for ym in months})
    r = rules(period=12, start_month=6, signal_lag=1)
    m = build_membership(p, r)
    counts = leg_counts(m)
    # first formation is June 2000 (running month), held from July 2000 for 12 months
    assert counts["month"].min() == 2000 * 12 + 5 + 1
    held = m[(m["month"] >= 2000 * 12 + 6) & (m["month"] < 2001 * 12 + 6)]
    first = set(map(tuple, held[held["month"] == held["month"].min()][["permno", "leg"]].values))
    last = set(map(tuple, held[held["month"] == held["month"].max()][["permno", "leg"]].values))
    assert first == last


def test_duplicate_rows_rejected():
    p = panel({200001: [1.0, 2.0]})
    with pytest.raises(CostInputError):
        build_membership(pd.concat([p, p]), rules())


def test_bad_rules_rejected():
    with pytest.raises(CostInputError):
        PortfolioRules(quantile=0.7, period=1, start_month=1, sign=1)
    with pytest.raises(CostInputError):
        PortfolioRules(quantile=0.2, period=1, start_month=1, sign=0)


def test_signal_doc_rules():
    row = pd.Series(
        {
            "Acronym": "X",
            "Stock Weight": "EW",
            "LS Quantile": 0.2,
            "Portfolio Period": 12.0,
            "Start Month": 6.0,
            "Sign": -1.0,
        }
    )
    r = rules_from_signal_doc(row)
    assert (r.quantile, r.period, r.start_month, r.sign) == (0.2, 12, 6, -1)
    with pytest.raises(UnsupportedRuleError):
        rules_from_signal_doc(
            pd.concat([row.drop("Stock Weight"), pd.Series({"Stock Weight": "VW"})])
        )
    with pytest.raises(UnsupportedRuleError):
        rules_from_signal_doc(pd.concat([row, pd.Series({"Filter": "abs(prc)>5"})]))
