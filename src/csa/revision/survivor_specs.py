"""W2 survivors: how robust the gross and net BY survivors are (post-registration).

Everything reuses the registered tests (one-sided Newey-West, Student t, BY at 5%) through
``csa.revision.inference``. Returns are monthly decimals; estimates are in bps a month.
A specification is one return measure (raw, CAPM alpha, six-factor alpha), one first month,
one publication shift and one correction family. Nothing here is tuned to a reference number.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from csa.errors import StatsInputError
from csa.revision.factors import CAPM, SIX
from csa.revision.inference import (
    MIN_MONTHS,
    add_corrections,
    alpha_row,
    family_table,
    mean_row,
    survivors,
)
from csa.stats.newey_west import default_lags

BPS = 1e4
MEASURES = ("raw", "capm", "six")
SIGNAL = "signalname"
FEE_STEP_FINE = 0.0001  # 0.01% a year, used below 0.5% to locate the BY failure point
FEE_STEP = 0.005  # 0.5% a year
FEE_MAX = 0.10
NW_LAGS = (0, 2, 4, 8, 12, 18)
TRIM_K = 6


def measure_test(measure: str, factors: pd.DataFrame) -> Callable[[pd.Series], dict[str, float]]:
    """The one-sided Newey-West test for a return measure: raw mean, CAPM or six-factor alpha."""
    if measure == "raw":
        return mean_row
    cols = {"capm": CAPM, "six": SIX}.get(measure)
    if cols is None:
        raise StatsInputError(f"unknown measure {measure!r}")
    fac = factors[list(cols)]
    return lambda s: alpha_row(s, fac)


def restrict_start(wide: pd.DataFrame, start: str | None) -> pd.DataFrame:
    """Keep months from ``start`` (for example 2006-01) on; None keeps everything."""
    if start is None:
        return wide
    return wide.loc[wide.index >= pd.Period(start, freq="M")]


def run_spec(
    wide: pd.DataFrame,
    measure: str,
    factors: pd.DataFrame,
    *,
    min_months: int = MIN_MONTHS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Family table for one specification and its summary row.

    A spec that cannot be estimated (no signal with enough months) returns an empty table and a
    summary with n_tested 0, so it is reported rather than dropped.
    """
    try:
        table = family_table(wide, measure_test(measure, factors), min_months=min_months)
    except StatsInputError:
        return pd.DataFrame(), {
            "n_tested": 0,
            "n_by": 0,
            "n_bh": 0,
            "n_holm": 0,
            "survivors": "",
            "n_excluded": int(wide.shape[1]),
        }
    return table, {
        "n_tested": len(table),
        "n_by": int(table["reject_by"].sum()),
        "n_bh": int(table["reject_bh"].sum()),
        "n_holm": int(table["reject_holm"].sum()),
        "survivors": ";".join(survivors(table, "by")),
        "n_excluded": len(table.attrs.get("excluded", [])),
    }


def tag(table: pd.DataFrame, **labels: object) -> pd.DataFrame:
    """Put label columns (spec id, measure, ...) in front of a result table."""
    out = table.copy()
    for i, (k, v) in enumerate(labels.items()):
        out.insert(i, k, v)  # type: ignore[arg-type]
    return out


def net_wide(gross: pd.DataFrame, costs: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Net monthly returns (gross minus cost) for the named signals, on months with a cost.

    gross: months x anomalies (Period index). costs: signalname, month (Period), cost columns.
    Same rule as the registered H3: net exists only where gross, cost and turnover all exist.
    """
    cols = [n for n in names if n in gross.columns]
    g = gross[cols]
    cost = costs.pivot_table(
        index="month", columns=SIGNAL, values="cost", aggfunc="first", dropna=False
    ).reindex(index=g.index, columns=g.columns)
    turn = costs.pivot_table(
        index="month", columns=SIGNAL, values="turnover", aggfunc="first", dropna=False
    ).reindex(index=g.index, columns=g.columns)
    ok = cost.notna() & turn.notna() & g.notna()
    return (g - cost).where(ok)


def short_leg_fee(net: pd.Series, fee_per_year: float) -> pd.Series:
    """Subtract a borrow fee on the short leg, charged every month at fee / 12.

    The short leg has unit weight (each leg sums to one), so the monthly charge is fee / 12 in
    decimal return. The fee is an assumption, not data.
    """
    if fee_per_year < 0:
        raise StatsInputError("fee must be zero or positive")
    return net - fee_per_year / 12.0


def fee_grid(
    fine_stop: float = 0.005, step: float = FEE_STEP, stop: float = FEE_MAX
) -> list[float]:
    """Fees a year: 0.01% steps up to ``fine_stop``, then 0.5% steps up to ``stop``."""
    fine = np.arange(0.0, fine_stop, FEE_STEP_FINE)
    coarse = np.arange(fine_stop, stop + step / 2, step)
    return [float(round(x, 6)) for x in np.concatenate([fine, coarse])]


def first_failure(fees: Sequence[float], rejects: Sequence[bool]) -> float:
    """Smallest fee at which the test stops rejecting; NaN if it never stops on the grid."""
    for f, r in zip(fees, rejects, strict=True):
        if not r:
            return float(f)
    return float("nan")


def halves(index: pd.PeriodIndex) -> dict[str, pd.PeriodIndex]:
    """Split a monthly index into its first and second half (the first half gets the extra)."""
    k = (len(index) + 1) // 2
    return {"first_half": index[:k], "second_half": index[k:]}


def nw_lag_table(
    wide: pd.DataFrame,
    lags_grid: Sequence[int | None] = (*NW_LAGS, None),
    *,
    min_months: int = MIN_MONTHS,
) -> pd.DataFrame:
    """Mean test of every column at each Newey-West lag setting, BY over the family per setting.

    lags_grid: lag counts; None is the registered rule floor(4 (T/100)^(2/9)). Returns one row
    per signal and setting (estimate in bps a month, se, t, one-sided p, p_by, reject_by,
    lags_used). Columns with fewer than ``min_months`` observations are left out.
    """
    parts = []
    for k in lags_grid:
        rows: dict[str, dict[str, float]] = {}
        for name, col in wide.items():
            n = int(col.notna().sum())
            if n < min_months:
                continue
            rows[str(name)] = {**mean_row(col, lags=k), "lags_used": float(_lags_used(n, k))}
        if not rows:
            raise StatsInputError("no anomaly has enough months")
        t = pd.DataFrame(rows).T
        t.index.name = SIGNAL
        t = add_corrections(t).reset_index()
        t.insert(1, "lag_setting", "registered" if k is None else str(k))
        t["lags_used"] = t["lags_used"].astype(int)
        t["n_months"] = t["n_months"].astype(int)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def _lags_used(n: int, lags: int | None) -> int:
    """The lag count the Newey-West routine will use for n observations."""
    return min(default_lags(n), n - 1) if lags is None else int(lags)


def trim_months(series: pd.Series, k: int, which: str) -> tuple[pd.Series, list[pd.Period]]:
    """Set the k highest ("top") or lowest ("bottom") months of a series to NaN.

    Returns the trimmed series (same index) and the dropped months in date order. Tests then
    treat the remaining months as consecutive, which is an approximation for Newey-West.
    """
    s = series.dropna()
    if which not in ("top", "bottom"):
        raise StatsInputError(f"which must be top or bottom, got {which!r}")
    if not 0 < k < len(s):
        raise StatsInputError("k must be between 1 and the number of months minus one")
    dropped = (s.nlargest(k) if which == "top" else s.nsmallest(k)).index
    out = series.copy()
    out.loc[dropped] = np.nan
    return out, sorted(dropped)


def break_even_fee_pct(estimate_bps_per_month: float) -> float:
    """Annual borrow fee, in percent, that takes a monthly estimate (bps) to zero: 12 x estimate."""
    return estimate_bps_per_month * 12.0 / 100.0
