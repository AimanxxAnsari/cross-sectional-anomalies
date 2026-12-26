"""Equal-weight two-sided turnover from membership changes.

Weights: long leg stocks get +1/n_long each, short leg stocks -1/n_short each, so each leg
sums to one in absolute value. Two-sided turnover in month t is sum_i |w_t,i - w_{t-1,i}| over
all stocks, in units of "fraction of one leg": a full swap of both legs gives 4. A stock that
moves from the long to the short leg trades 1/n_long + 1/n_short, the same as selling it from
one leg and buying it into the other. Within-leg price drift is ignored: weights are reset to
equal each month, so a stock that stays only contributes the change in 1/n. This approximates
true traded weight (Chen and Velikov track drifting weights). Between rebalances membership is
fixed in the rebuild, so turnover is exactly zero in those months.

Gaps. If a calendar month has no members at all (the signal is missing for every stock), the
book is treated as flat that month: the previous book is liquidated in the first empty month
(both legs sell, one-sided 1 per leg, total 2) and the next book is bought from nothing in the
re-entry month (total 2). Empty months in between trade nothing. The very first book of a
signal is not counted (there is no previous book), and neither is a final liquidation after the
last member month. A month with one empty leg works the same way for that leg.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csa.costs.errors import CostInputError
from csa.costs.membership import LONG, SHORT


def signed_weights(members: pd.DataFrame) -> pd.DataFrame:
    """Signed equal weights per stock-month. Columns: permno, month, w.

    A stock appearing in both legs in the same month would be netted; the membership builder
    never produces that, and it raises CostInputError here if it happens.
    """
    if members.empty:
        raise CostInputError("empty membership table")
    if members.duplicated(["permno", "month"]).any():
        raise CostInputError("a stock is in more than one leg in the same month")
    n = members.groupby(["month", "leg"])["permno"].transform("size")
    w = members["leg"].to_numpy(dtype=float) / n.to_numpy(dtype=float)
    return pd.DataFrame({"permno": members["permno"], "month": members["month"], "w": w})


def trade_list(members: pd.DataFrame) -> pd.DataFrame:
    """Every trade into each month's book. Columns: permno, month, dw, abs_dw.

    ``dw`` = w_t - w_{t-1} for each stock (0 where it did not change, dropped). Covers months
    from the second member month to the last member month, including gap liquidations and
    re-entries as described in the module docstring.
    """
    w = signed_weights(members)
    prev = w.assign(month=w["month"] + 1).rename(columns={"w": "w_prev"})
    both = w.merge(prev, on=["permno", "month"], how="outer")
    both["dw"] = both["w"].fillna(0.0) - both["w_prev"].fillna(0.0)
    first, last = int(w["month"].min()), int(w["month"].max())
    both = both.loc[(both["month"] > first) & (both["month"] <= last)]
    both = both.loc[both["dw"] != 0.0, ["permno", "month", "dw"]].copy()
    both["abs_dw"] = both["dw"].abs()
    return both.sort_values(["month", "permno"]).reset_index(drop=True)


def two_sided_turnover(members: pd.DataFrame) -> pd.DataFrame:
    """Turnover per month. Columns: month, turnover (float).

    One row for every calendar month from the second member month to the last, zero where
    nothing traded.
    """
    trades = trade_list(members)
    first, last = int(members["month"].min()), int(members["month"].max())
    idx = pd.RangeIndex(first + 1, last + 1, name="month")
    t = trades.groupby("month")["abs_dw"].sum().reindex(idx, fill_value=0.0)
    return t.rename("turnover").reset_index()


def mean_turnover(members: pd.DataFrame) -> float:
    """Mean monthly two-sided turnover (fraction of one leg per month)."""
    t = two_sided_turnover(members)["turnover"]
    if t.empty:
        raise CostInputError("fewer than two months of membership")
    return float(np.mean(t))


__all__ = ["LONG", "SHORT", "mean_turnover", "signed_weights", "trade_list", "two_sided_turnover"]
