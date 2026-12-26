"""Revision check: how much did a new OSAP release change an old long-short series?

Registered rule (PREREGISTRATION_v2.md section 4.3): over the months both releases share, up to
2025-12 and after the signal's US publication, compute

    R2 = 1 - SSE / SST,   SSE = sum (new - old)^2,   SST = sum (old - mean(old))^2,

with SST taken around the OLD series' mean. A signal with R2 below 0.95 is labelled "definition
changed". This is the squared-error R2, not the squared correlation, so a rescaled series (for
example percent versus decimals, or a changed leg weighting) is flagged. The squared correlation
is reported beside it for context only.

Inputs are monthly returns in one common unit, indexed by month (month-end Timestamp or Period).
A month present in one series and missing in the other, inside the window, is reported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from csa.errors import StatsInputError

R2_THRESHOLD = 0.95
MIN_COMMON = 12
REVISION_END = pd.Period("2025-12", "M")


class RevisionUndefinedError(StatsInputError):
    """R2 cannot be computed: too few shared months, or a constant old series.

    Under PREREGISTRATION_v2.md section 4.4 step 2 this means the signal is "definition changed".
    ``reason`` is a short label for the results table, ``n_common`` the shared months found.
    """

    def __init__(self, message: str, reason: str, n_common: int = 0) -> None:
        super().__init__(message)
        self.reason = reason
        self.n_common = n_common


@dataclass(frozen=True)
class RevisionResult:
    """Revision statistics for one signal.

    r2 is 1 - SSE/SST (dimensionless, can be negative). corr2 is the squared Pearson correlation
    in [0, 1]. n_common is the number of shared months used. months_only_new and months_only_old
    list months in the window present in one series only (as "YYYY-MM"). changed is
    r2 < threshold or any one-sided missing month.
    """

    signal: str
    n_common: int
    r2: float
    corr2: float
    sse: float
    sst: float
    threshold: float
    r2_below_threshold: bool
    months_only_new: tuple[str, ...]
    months_only_old: tuple[str, ...]
    changed: bool


def _to_period_series(s: pd.Series, name: str) -> pd.Series:
    if not isinstance(s, pd.Series):
        raise StatsInputError(f"{name} must be a pandas Series indexed by month")
    idx = s.index
    if isinstance(idx, pd.PeriodIndex):
        out = s.copy()
        out.index = idx.asfreq("M")
    elif isinstance(idx, pd.DatetimeIndex):
        out = s.copy()
        out.index = idx.to_period("M")
    else:
        raise StatsInputError(f"{name} must have a DatetimeIndex or PeriodIndex")
    if out.index.has_duplicates:
        raise StatsInputError(f"{name} has duplicate months")
    return out.astype(float)


def revision_r2(
    new: pd.Series,
    old: pd.Series,
    *,
    first_month: pd.Period | str | None = None,
    last_month: pd.Period | str = REVISION_END,
    threshold: float = R2_THRESHOLD,
    signal: str = "",
) -> RevisionResult:
    """Compare a signal's new and old monthly series over their shared window months.

    Inputs: new and old, monthly return Series (same unit); first_month, the first
    post-publication month (None keeps all months); last_month, the last month used (default
    2025-12, never later); threshold for the registered flag. Output: a RevisionResult.
    NaN counts as missing. Raises RevisionUndefinedError (a StatsInputError) if fewer than 12
    shared months remain or the old series is constant (SST is zero).
    """
    a = _to_period_series(new, "new").dropna()
    b = _to_period_series(old, "old").dropna()
    last = min(pd.Period(last_month, "M"), REVISION_END)
    lo = pd.Period(first_month, "M") if first_month is not None else None

    def window(s: pd.Series) -> pd.Series:
        keep = s.index <= last
        if lo is not None:
            keep &= s.index >= lo
        return s.loc[keep]

    a, b = window(a), window(b)
    common = a.index.intersection(b.index).sort_values()
    only_new = tuple(str(m) for m in a.index.difference(b.index).sort_values())
    only_old = tuple(str(m) for m in b.index.difference(a.index).sort_values())
    if len(common) < MIN_COMMON:
        raise RevisionUndefinedError(
            f"{signal or 'series'}: only {len(common)} shared months, need at least {MIN_COMMON}",
            "too few common months",
            len(common),
        )
    x = a.loc[common].to_numpy()
    y = b.loc[common].to_numpy()
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst <= 0.0:
        raise RevisionUndefinedError(
            f"{signal or 'old series'} is constant, R2 is undefined",
            "constant old series",
            len(common),
        )
    sse = float(np.sum((x - y) ** 2))
    r2 = 1.0 - sse / sst
    x_sd = float(x.std())
    corr2 = float(np.corrcoef(x, y)[0, 1] ** 2) if x_sd > 0.0 else 0.0
    below = r2 < threshold
    return RevisionResult(
        signal=signal,
        n_common=len(common),
        r2=r2,
        corr2=corr2,
        sse=sse,
        sst=sst,
        threshold=threshold,
        r2_below_threshold=below,
        months_only_new=only_new,
        months_only_old=only_old,
        changed=below or bool(only_new or only_old),
    )


def revision_table(
    new_long: pd.DataFrame,
    old_long: pd.DataFrame,
    first_post_month: Mapping[str, pd.Period | str],
    *,
    signal_col: str = "signalname",
    date_col: str = "date",
    ret_col: str = "ret",
    threshold: float = R2_THRESHOLD,
) -> pd.DataFrame:
    """One row per signal in ``first_post_month``: the RevisionResult fields as a table.

    Inputs: two long frames (signal, date, ret) in the same unit, and a mapping from each
    signal to its first post-publication month (January after the US publication year).
    Output columns: signal, n_common, r2, corr2, threshold, changed, r2_below_threshold,
    n_only_new, n_only_old, only_new, only_old (semicolon-joined months), reason.
    A signal whose R2 cannot be computed (RevisionUndefinedError) gets r2 and corr2 NaN,
    changed True and its reason, as section 4.4 step 2 says. Other errors still propagate.
    """
    rows = []
    for name, first in first_post_month.items():
        series = []
        for frame in (new_long, old_long):
            sub = frame.loc[frame[signal_col] == name]
            if sub.empty:
                raise StatsInputError(f"{name} has no rows in one of the releases")
            series.append(pd.Series(sub[ret_col].to_numpy(), index=pd.DatetimeIndex(sub[date_col])))
        try:
            res = revision_r2(
                series[0], series[1], first_month=first, threshold=threshold, signal=name
            )
        except RevisionUndefinedError as exc:
            rows.append(_undefined_row(name, threshold, exc.reason, exc.n_common))
            continue
        rows.append(
            {
                "signal": name,
                "n_common": res.n_common,
                "r2": res.r2,
                "corr2": res.corr2,
                "threshold": res.threshold,
                "r2_below_threshold": res.r2_below_threshold,
                "changed": res.changed,
                "n_only_new": len(res.months_only_new),
                "n_only_old": len(res.months_only_old),
                "only_new": ";".join(res.months_only_new),
                "only_old": ";".join(res.months_only_old),
                "reason": _reason(res),
            }
        )
    return pd.DataFrame(rows)


def _reason(res: RevisionResult) -> str:
    """Why a computed row is "changed": the failed R2 check, a missing month, both, or empty."""
    parts = []
    if res.r2_below_threshold:
        parts.append(f"r2 below {res.threshold:g}")
    if res.months_only_new or res.months_only_old:
        parts.append("missing month")
    return "; ".join(parts)


def _undefined_row(name: str, threshold: float, reason: str, n_common: int) -> dict[str, object]:
    """Table row for a signal whose R2 is undefined: NaN statistics, changed True."""
    return {
        "signal": name,
        "n_common": n_common,
        "r2": float("nan"),
        "corr2": float("nan"),
        "threshold": threshold,
        "r2_below_threshold": False,
        "changed": True,
        "n_only_new": 0,
        "n_only_old": 0,
        "only_new": "",
        "only_old": "",
        "reason": reason,
    }
