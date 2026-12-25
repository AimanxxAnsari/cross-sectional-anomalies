"""Equal-weight two-sided turnover from membership changes.

Weights: long leg stocks get +1/n_long each, short leg stocks -1/n_short each, so each leg
sums to one in absolute value. Two-sided turnover in month t is the sum over both legs of
|w_t - w_{t-1}|, in units of "fraction of the long-short book" (a full swap gives 2 per leg,
so 4). Within-leg price drift is ignored: weights are reset to equal each month, so a stock that
stays in the portfolio contributes only the change in 1/n. This is an approximation of true
traded weight (Chen and Velikov track drifting weights). Between rebalances membership is held
fixed in the rebuild, so turnover is exactly zero in those months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csa.costs.errors import CostInputError
from csa.costs.membership import LONG, SHORT, leg_counts


def two_sided_turnover(members: pd.DataFrame) -> pd.DataFrame:
    """Turnover per holding month from a membership table (permno, month, leg).

    Output columns: month, turnover (float). The first month has no previous book and is
    omitted. A month with no row in ``members`` is an error if it lies between the first and
    last month (a gap would be silently treated as a full liquidation).
    """
    if members.empty:
        raise CostInputError("empty membership table")
    counts = leg_counts(members).set_index("month").sort_index()
    months = counts.index.to_numpy()
    if (np.diff(months) != 1).any():
        raise CostInputError("membership has gaps in holding months")
    if (counts[["nlong", "nshort"]] == 0).any().any():
        raise CostInputError("a leg is empty in some month")
    prev = members.assign(month=members["month"] + 1)
    both = members.merge(prev, on=["permno", "month", "leg"], how="inner")
    overlap = both.groupby(["month", "leg"]).size().unstack("leg", fill_value=0)  # noqa: PD010
    overlap = overlap.reindex(index=counts.index, columns=[LONG, SHORT], fill_value=0)
    total = np.zeros(len(counts))
    for leg, col in ((LONG, "nlong"), (SHORT, "nshort")):
        n_now = counts[col].to_numpy(dtype=float)
        n_prev = np.concatenate([[np.nan], n_now[:-1]])
        c = overlap[leg].to_numpy(dtype=float)
        total += (
            c * np.abs(1.0 / n_now - 1.0 / n_prev) + (n_now - c) / n_now + (n_prev - c) / n_prev
        )
    out = pd.DataFrame({"month": months, "turnover": total})
    return out.iloc[1:].reset_index(drop=True)


def mean_turnover(members: pd.DataFrame) -> float:
    """Mean monthly two-sided turnover (fraction of the long-short book per month)."""
    return float(two_sided_turnover(members)["turnover"].mean())
