"""Check rebuilt leg sizes against the published Nlong and Nshort (PREREGISTRATION.md section 5).

Registered rule: the rebuild is accepted if the rebuilt count is within 5% of the published
count in at least 90% of months, for both legs. A month counts as within 5% only if BOTH legs
are within 5%. Only months present in both the rebuild and the published file are compared.
Published Nlong and Nshort come from the LS port rows via csa.data.read_ports_meta, never
from returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from csa.costs.errors import CostInputError
from csa.costs.membership import leg_counts, month_to_yyyymm
from csa.data import read_ports_meta

TOLERANCE = 0.05
MIN_SHARE = 0.90


@dataclass(frozen=True)
class ValidationResult:
    """Outcome for one rebuild. Errors are relative: (rebuilt - published) / published."""

    months_compared: int
    share_within: float
    median_abs_rel_error: float
    median_signed_rel_error: float
    passed: bool


PORTS_META_COLUMNS = ("signalname", "port", "date", "Nlong", "Nshort")


def read_published_meta(ports_path: Path) -> pd.DataFrame:
    """Read signalname, port, date, Nlong, Nshort once (pre-holdout, no returns)."""
    return read_ports_meta(ports_path, columns=PORTS_META_COLUMNS)


def published_counts(
    ports_path: Path, signal: str, *, meta: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Published Nlong, Nshort for the LS port of one signal.

    Columns: month (running month number), nlong, nshort. Pass ``meta`` from
    ``read_published_meta`` to avoid re-reading the file for every signal.
    """
    df = meta if meta is not None else read_published_meta(ports_path)
    df = df.loc[(df["signalname"] == signal) & (df["port"] == "LS")]
    if df.empty:
        raise CostInputError(f"no LS rows for {signal!r} in {ports_path}")
    d = pd.to_datetime(df["date"])
    out = pd.DataFrame(
        {
            "month": d.dt.year * 12 + d.dt.month - 1,
            "nlong": df["Nlong"].to_numpy(dtype=float),
            "nshort": df["Nshort"].to_numpy(dtype=float),
        }
    )
    return out.dropna().reset_index(drop=True)


def validate_counts(
    members: pd.DataFrame,
    published: pd.DataFrame,
    *,
    tolerance: float = TOLERANCE,
    min_share: float = MIN_SHARE,
) -> ValidationResult:
    """Compare rebuilt and published leg sizes month by month.

    ``published`` has columns month, nlong, nshort (same running month number as members).
    Months where the published count is not positive are skipped. Raises CostInputError if no
    months overlap.
    """
    merged = leg_counts(members).merge(published, on="month", suffixes=("", "_pub"))
    merged = merged.loc[(merged["nlong_pub"] > 0) & (merged["nshort_pub"] > 0)]
    if merged.empty:
        raise CostInputError("no overlapping months between rebuild and published counts")
    el = (merged["nlong"] - merged["nlong_pub"]) / merged["nlong_pub"]
    es = (merged["nshort"] - merged["nshort_pub"]) / merged["nshort_pub"]
    ok = (el.abs() <= tolerance) & (es.abs() <= tolerance)
    worst = pd.Series(np.maximum(el.abs(), es.abs()))
    signed = pd.concat([el, es])
    share = float(ok.mean())
    return ValidationResult(
        months_compared=len(merged),
        share_within=share,
        median_abs_rel_error=float(worst.median()),
        median_signed_rel_error=float(signed.median()),
        passed=share >= min_share,
    )


__all__ = [
    "ValidationResult",
    "month_to_yyyymm",
    "published_counts",
    "read_published_meta",
    "restrict_to_listed",
    "validate_counts",
]


def restrict_to_listed(members: pd.DataFrame, listed: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic only: keep members that still have a panel row in their holding month.

    Tests the idea that published counts need a valid return in the holding month. The panel
    has no returns, so a row for (permno, yyyymm) in the holding month is the closest public
    proxy for "still listed". ``listed`` has columns permno, yyyymm.
    Not used for turnover: it would count delistings as trades.
    """
    ym = listed["yyyymm"].astype("int64")
    keys = pd.DataFrame(
        {"permno": listed["permno"].astype("int64"), "month": (ym // 100) * 12 + (ym % 100) - 1}
    )
    return members.merge(keys.drop_duplicates(), on=["permno", "month"], how="inner")
