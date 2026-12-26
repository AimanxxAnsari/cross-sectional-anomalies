import numpy as np
import pandas as pd
import pytest

from csa.costs import CostInputError, mean_turnover, trade_list, two_sided_turnover


def members(spec: dict[int, tuple[list[int], list[int]]]) -> pd.DataFrame:
    rows = []
    for month, (longs, shorts) in spec.items():
        rows += [(p, month, 1) for p in longs] + [(p, month, -1) for p in shorts]
    return pd.DataFrame(rows, columns=["permno", "month", "leg"])


def test_static_portfolio_has_zero_turnover():
    m = members({m: ([1, 2], [3, 4]) for m in range(5)})
    assert two_sided_turnover(m)["turnover"].abs().max() == 0.0


def test_full_swap_is_four():
    m = members({0: ([1, 2], [3, 4]), 1: ([5, 6], [7, 8])})
    assert two_sided_turnover(m)["turnover"].iloc[0] == pytest.approx(4.0)


def test_swap_long_and_short_between_legs_is_four():
    # same stocks, legs reversed: each stock is a new position in its leg
    m = members({0: ([1, 2], [3, 4]), 1: ([3, 4], [1, 2])})
    assert two_sided_turnover(m)["turnover"].iloc[0] == pytest.approx(4.0)


def test_half_replaced_long_leg():
    m = members({0: ([1, 2], [5, 6]), 1: ([1, 3], [5, 6])})
    # long leg: one of two replaced: |0|+ 1/2 + 1/2 = 1.0 ; short leg 0
    assert two_sided_turnover(m)["turnover"].iloc[0] == pytest.approx(1.0)


def test_leg_size_change_counts_weight_changes():
    m = members({0: ([1, 2], [5, 6]), 1: ([1, 2, 3, 4], [5, 6])})
    # long: stocks 1,2 go 1/2 -> 1/4 (0.25 each), 3,4 new at 1/4 each: 0.5 + 0.5 = 1.0
    assert two_sided_turnover(m)["turnover"].iloc[0] == pytest.approx(1.0)


def test_annual_rebalance_zero_between_rebalances():
    spec = {m: ([1, 2], [3, 4]) for m in range(12)}
    spec.update({m: ([5, 6], [7, 8]) for m in range(12, 24)})
    t = two_sided_turnover(members(spec)).set_index("month")["turnover"]
    assert t.loc[12] == pytest.approx(4.0)
    assert t.drop(12).abs().max() == 0.0
    assert mean_turnover(members(spec)) == pytest.approx(4.0 / 23)


def test_gap_month_liquidates_then_reenters():
    # months 0 and 2 have books, month 1 is empty: sell everything in 1 (2), buy in 2 (2)
    m = members({0: ([1], [2]), 2: ([1], [2])})
    t = two_sided_turnover(m).set_index("month")["turnover"]
    assert t.loc[1] == pytest.approx(2.0)
    assert t.loc[2] == pytest.approx(2.0)


def test_long_gap_trades_nothing_in_the_middle():
    m = members({0: ([1, 2], [3, 4]), 3: ([1, 2], [3, 4])})
    t = two_sided_turnover(m).set_index("month")["turnover"]
    assert t.to_dict() == {1: pytest.approx(2.0), 2: 0.0, 3: pytest.approx(2.0)}


def test_one_leg_empty_for_a_month():
    m = members({0: ([1], [2]), 1: ([1], []), 2: ([1], [2])})
    t = two_sided_turnover(m).set_index("month")["turnover"]
    assert t.loc[1] == pytest.approx(1.0)  # short leg sold
    assert t.loc[2] == pytest.approx(1.0)  # short leg bought back


def test_stock_moving_between_legs_trades_both_sides():
    m = members({0: ([1, 2], [3, 4]), 1: ([3, 4], [1, 2])})
    tl = trade_list(m)
    assert tl["abs_dw"].sum() == pytest.approx(4.0)
    assert (tl["abs_dw"] == 1.0).all()


def test_empty_rejected():
    with pytest.raises(CostInputError):
        two_sided_turnover(pd.DataFrame({"permno": [], "month": [], "leg": []}))


def test_turnover_bounds_on_random_books():
    rng = np.random.default_rng(1)
    spec = {
        m: (
            list(rng.choice(100, 10, replace=False)),
            list(100 + rng.choice(100, 10, replace=False)),
        )
        for m in range(30)
    }
    t = two_sided_turnover(members(spec))["turnover"]
    assert ((t >= 0) & (t <= 4.0 + 1e-12)).all()
