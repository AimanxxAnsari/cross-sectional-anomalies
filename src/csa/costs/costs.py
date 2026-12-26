"""Monthly trading cost of a rebuilt anomaly: the sum of traded weight times half-spread.

Registered definition (PREREGISTRATION.md section 5): cost = turnover x cost per unit traded,
with the cost per unit traded equal to half the BidAskSpread. Because names differ in spread,
the exact per-name version is used, and it equals turnover x (traded-weight-weighted mean
half-spread):

    cost_t = sum_i |dw_i,t| * h_i,t        (decimal return units, e.g. 0.001 = 10 bps)

where dw is the change in the signed equal weight (see turnover.py), so sum_i |dw_i,t| is the
month's two-sided turnover, and h_i,t = 0.5 * BidAskSpread (a fraction of price, see spreads.py).
Spread lookup for a traded stock: its value in the trade month, else its value in the month
before (a stock being sold often has no row in the month it leaves), else the traded-weight-
weighted mean half-spread of that month's other traded names. If no traded name that month has
any spread, cost is NaN (never zero). The share of traded weight that needed the last fallback
is reported as ``filled_share``. Months with no trades have cost 0.

The book descriptors half_spread_long, half_spread_short and half_spread are the mean half-
spread of the stocks HELD in the month (long leg, short leg, both legs), over members with a
spread value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csa.costs.errors import CostInputError
from csa.costs.spreads import HALF, monthly_leg_spreads
from csa.costs.turnover import trade_list, two_sided_turnover

OUTPUT_COLUMNS = (
    "month",
    "turnover",
    "cost",
    "filled_share",
    "half_spread_long",
    "half_spread_short",
    "half_spread",
)


def _attach_half_spread(trades: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Add column h (half-spread) to each trade using the lookup order in the module docstring."""
    s = spread.dropna(subset=["value"])[["permno", "month", "value"]]
    cur = s.rename(columns={"value": "s_cur"})
    prev = s.assign(month=s["month"] + 1).rename(columns={"value": "s_prev"})
    t = trades.merge(cur, on=["permno", "month"], how="left").merge(
        prev, on=["permno", "month"], how="left"
    )
    t["h"] = HALF * t["s_cur"].fillna(t["s_prev"])
    return t


def trade_costs(trades: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Cost and filled share per month from a trade list. Columns: month, cost, filled_share."""
    t = _attach_half_spread(trades, spread)
    out = []
    for month, g in t.groupby("month", sort=True):
        ok = g["h"].notna()
        w = g["abs_dw"]
        if not ok.any():
            out.append((month, np.nan, 1.0))
            continue
        mean_h = float((w[ok] * g.loc[ok, "h"]).sum() / w[ok].sum())
        h = g["h"].fillna(mean_h)
        out.append((month, float((w * h).sum()), float(w[~ok].sum() / w.sum())))
    return pd.DataFrame(out, columns=["month", "cost", "filled_share"])


def book_spreads(members: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Mean half-spread of held stocks per month. Columns: month, half_spread_long/short/(both)."""
    b = monthly_leg_spreads(members, spread)
    vl, vs = b["valid_long"].to_numpy(float), b["valid_short"].to_numpy(float)
    num = np.nan_to_num(b["long_mean"].to_numpy(float)) * vl
    num += np.nan_to_num(b["short_mean"].to_numpy(float)) * vs
    both = np.where(vl + vs > 0, num / np.where(vl + vs > 0, vl + vs, 1.0), np.nan)
    return pd.DataFrame(
        {
            "month": b["month"],
            "half_spread_long": HALF * b["long_mean"],
            "half_spread_short": HALF * b["short_mean"],
            "half_spread": HALF * both,
        }
    )


def monthly_costs(members: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Monthly turnover, exact cost and held-book spreads for one signal.

    ``members``: permno, month, leg. ``spread``: permno, month, value (full spread as a
    fraction of price). Returns OUTPUT_COLUMNS, one row per month from the second member
    month on, with ``month`` a running month number (year * 12 + month - 1).
    """
    if not {"permno", "month", "value"} <= set(spread.columns):
        raise CostInputError("spread table needs permno, month, value")
    turn = two_sided_turnover(members)
    trades = trade_list(members)
    c = trade_costs(trades, spread)
    out = turn.merge(c, on="month", how="left")
    traded = turn["turnover"].to_numpy() > 0.0
    out["cost"] = np.where(traded, out["cost"], 0.0)
    out["filled_share"] = np.where(traded, out["filled_share"], 0.0)
    out = out.merge(book_spreads(members, spread), on="month", how="left")
    return out[list(OUTPUT_COLUMNS)]
