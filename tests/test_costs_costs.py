import numpy as np
import pandas as pd
import pytest

from csa.costs import monthly_costs
from csa.costs.costs import trade_costs


def members(spec):
    rows = []
    for month, (longs, shorts) in spec.items():
        rows += [(p, month, 1) for p in longs] + [(p, month, -1) for p in shorts]
    return pd.DataFrame(rows, columns=["permno", "month", "leg"])


def spreads(table: dict[tuple[int, int], float]) -> pd.DataFrame:
    return pd.DataFrame(
        [(p, m, v) for (p, m), v in table.items()], columns=["permno", "month", "value"]
    )


def test_known_trade_list_gives_known_cost():
    # month 1: long 1,2 -> 1,3 (sell 2 buy 3); short 4,5 -> 4,6 (cover 5 short, sell short 6)
    m = members({0: ([1, 2], [4, 5]), 1: ([1, 3], [4, 6])})
    sp = spreads({(2, 1): 0.02, (3, 1): 0.04, (5, 1): 0.06, (6, 1): 0.08})
    out = monthly_costs(m, sp).iloc[0]
    # each trade is 1/2 of a leg. cost = 0.5*(0.01 + 0.02 + 0.03 + 0.04) = 0.05
    assert out["turnover"] == pytest.approx(2.0)
    assert out["cost"] == pytest.approx(0.05)
    assert out["filled_share"] == 0.0


def test_cost_equals_turnover_times_weighted_mean_spread():
    m = members({0: ([1, 2], [3, 4]), 1: ([5, 6], [7, 8])})
    sp = spreads({(p, 1): 0.02 * p for p in range(5, 9)} | {(p, 0): 0.5 for p in range(1, 5)})
    out = monthly_costs(m, sp).iloc[0]
    # buys at month 1 spreads, sells use the month-1 value if present else the month-0 value
    h_buy = 0.5 * np.array([0.1, 0.12, 0.14, 0.16])
    h_sell = 0.5 * np.full(4, 0.5)
    expected = 0.5 * h_buy.sum() + 0.5 * h_sell.sum()
    assert out["cost"] == pytest.approx(expected)
    assert out["turnover"] == pytest.approx(4.0)


def test_missing_spread_is_filled_with_weighted_mean_and_reported():
    m = members({0: ([1, 2], [3, 4]), 1: ([1, 5], [3, 4])})  # trades: sell 2, buy 5 (long leg)
    sp = spreads({(5, 1): 0.04})  # stock 2 has no spread anywhere
    out = monthly_costs(m, sp).iloc[0]
    assert out["filled_share"] == pytest.approx(0.5)
    assert out["cost"] == pytest.approx(0.5 * 0.02 + 0.5 * 0.02)


def test_no_spreads_at_all_gives_nan_not_zero():
    m = members({0: ([1], [2]), 1: ([3], [4])})
    out = monthly_costs(m, spreads({(9, 9): 0.01})).iloc[0]
    assert np.isnan(out["cost"]) and out["filled_share"] == 1.0


def test_static_book_costs_zero():
    m = members({k: ([1, 2], [3, 4]) for k in range(4)})
    sp = spreads({(p, k): 0.01 for p in range(1, 5) for k in range(4)})
    out = monthly_costs(m, sp)
    assert (out["cost"] == 0.0).all() and (out["turnover"] == 0.0).all()


def test_gap_month_costs_liquidation_and_reentry():
    m = members({0: ([1], [2]), 2: ([1], [2])})
    sp = spreads({(p, k): 0.02 for p in (1, 2) for k in (0, 1, 2)})
    out = monthly_costs(m, sp).set_index("month")
    assert out.loc[1, "cost"] == pytest.approx(2 * 0.01)
    assert out.loc[2, "cost"] == pytest.approx(2 * 0.01)


def test_book_spreads_use_held_names():
    m = members({0: ([1, 2], [3, 4])})
    m = pd.concat([m, m.assign(month=1)])
    sp = spreads({(1, 1): 0.02, (2, 1): 0.04, (3, 1): 0.06, (4, 1): 0.10})
    out = monthly_costs(m, sp).iloc[0]
    assert out["half_spread_long"] == pytest.approx(0.015)
    assert out["half_spread_short"] == pytest.approx(0.04)
    assert out["half_spread"] == pytest.approx(0.0275)


def test_trade_costs_scales_with_spread():
    tl = pd.DataFrame({"permno": [1], "month": [5], "dw": [0.5], "abs_dw": [0.5]})
    c = trade_costs(tl, spreads({(1, 5): 0.02}))
    assert c.loc[0, "cost"] == pytest.approx(0.005)
