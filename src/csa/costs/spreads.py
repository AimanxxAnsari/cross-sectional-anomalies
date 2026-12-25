"""Leg spreads from the public BidAskSpread signal.

BidAskSpread in the OSAP panel is the Corwin-Schultz (2012) high-low estimate "scaled by stock
price" (SignalDoc Detailed Definition), so it is a fraction of price, not percent or bps. The
OSAP text does not state the unit or whether it is the full or half spread. The Corwin-Schultz
estimator is a proportional FULL spread, so the half-spread is half of the value. Both facts
are inferences from the estimator, not from OSAP documentation.

Timing: the spread of a holding month h is the panel value with yyyymm = h, the same month in
which the position is held and traded.
"""

from __future__ import annotations

import pandas as pd

from csa.costs.errors import CostInputError
from csa.costs.membership import LONG, SHORT

HALF = 0.5


def monthly_leg_spreads(members: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Mean spread of each leg per holding month, and how many members had a spread.

    ``members``: permno, month (running month number), leg. ``spread``: permno, month, value
    (fraction of price, may be NaN). Output columns: month, long_mean, short_mean (mean of the
    full spread over members with a value), n_long, n_short, valid_long, valid_short.
    """
    if not {"permno", "month", "value"} <= set(spread.columns):
        raise CostInputError("spread table needs permno, month, value")
    m = members.merge(spread[["permno", "month", "value"]], on=["permno", "month"], how="left")
    m["ok"] = m["value"].notna()
    g = m.groupby(["month", "leg"]).agg(
        mean=("value", "mean"), n=("ok", "size"), valid=("ok", "sum")
    )
    out = pd.DataFrame(index=sorted(m["month"].unique()))
    out.index.name = "month"
    for leg, tag in ((LONG, "long"), (SHORT, "short")):
        part = g.xs(leg, level="leg") if leg in g.index.get_level_values("leg") else None
        out[f"{tag}_mean"] = part["mean"] if part is not None else float("nan")
        out[f"n_{tag}"] = part["n"] if part is not None else 0
        out[f"valid_{tag}"] = part["valid"] if part is not None else 0
    return out.reset_index()
