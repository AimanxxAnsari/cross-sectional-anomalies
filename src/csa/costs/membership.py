"""Rebuild equal-weighted long and short leg membership from a stock-month signal panel.

Clean room: written from the SignalDoc field descriptions and the Open Source Asset Pricing
paper (Chen and Zimmermann 2022), not from the OSAP code (GPL-2.0).

Construction choices. Each one says where it comes from or that it is our assumption.

1. Signs. ``Sign`` in SignalDoc is +1 or -1. The public Predictors file is unsigned, so we
   multiply by Sign. The long leg is then the top ``LS Quantile`` share (SignalDoc).
2. Breakpoints. Every month, the cross-section of non-missing signed values gives a lower
   breakpoint at quantile q and an upper one at 1-q, with linear interpolation (pandas
   default). ASSUMPTION: breakpoints use all stocks in the public panel. The paper's text says
   sorts use all stocks unless SignalDoc has a ``Quantile Filter`` (NYSE) or ``Filter``.
   Signals with either filter raise UnsupportedRuleError because the panel has no exchange,
   price or share code fields.
3. Ties. ASSUMPTION, not documented: ``ties="inclusive"`` puts a stock in the long leg if
   value >= upper breakpoint, in the short leg if value <= lower breakpoint. ``"strict"`` uses
   > and <. Both are available so the validation can show what the choice does.
4. Timing. ASSUMPTION, not documented in SignalDoc: a signal observed in month s is used for
   holding month s + ``signal_lag``. Default 1 (standard "signal known at the end of month s,
   earn the return in s+1"). Lag 0 is the documented alternative. The ``signallag`` column of
   the published portfolio file may say which one applies, see validate.py.
5. Rebalancing. ``Portfolio Period`` k means portfolios are re-formed every k months, held for
   k months. ``Start Month`` m is the calendar month of the first signal month used: the signal
   months that form portfolios are those with (month - m) % k == 0. For k = 1 every month
   forms. For k = 12, m = 6 the signal month is June and the portfolio is held from
   June + lag for 12 months. ASSUMPTION: that is how Start Month works. Between rebalances
   membership is held fixed (no drift, no delisting exits).
6. Missing or infinite signal values drop the stock from that month's cross-section
   (infinite values appear in the public panel and cannot be ranked; a warning is logged).
7. Weights are equal within each leg (``Stock Weight`` == "EW" only). Value-weighted signals
   raise UnsupportedRuleError because market caps are not public.
8. The published counts need a valid next-month return, which the public panel cannot show.
   So rebuilt counts can only be too high, never too low. validate.py tests exactly this.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from csa.costs.errors import CostInputError, UnsupportedRuleError

log = logging.getLogger(__name__)

Ties = Literal["inclusive", "strict"]
LONG = 1
SHORT = -1
PANEL_COLUMNS = ("permno", "yyyymm")


@dataclass(frozen=True)
class PortfolioRules:
    """Portfolio rules for one signal. Quantile is a share in (0, 0.5], periods in months."""

    quantile: float
    period: int
    start_month: int
    sign: int
    signal_lag: int = 1
    ties: Ties = "inclusive"

    def __post_init__(self) -> None:
        if not (0.0 < self.quantile <= 0.5):
            raise CostInputError(f"quantile must be in (0, 0.5], got {self.quantile}")
        if self.period < 1:
            raise CostInputError(f"period must be at least 1, got {self.period}")
        if not (1 <= self.start_month <= 12):
            raise CostInputError(f"start_month must be 1 to 12, got {self.start_month}")
        if self.sign not in (-1, 1):
            raise CostInputError(f"sign must be +1 or -1, got {self.sign}")
        if self.signal_lag < 0:
            raise CostInputError(f"signal_lag must be 0 or more, got {self.signal_lag}")
        if self.ties not in ("inclusive", "strict"):
            raise CostInputError(f"unknown ties rule {self.ties!r}")


def rules_from_signal_doc(
    row: pd.Series, *, signal_lag: int = 1, ties: Ties = "inclusive"
) -> PortfolioRules:
    """Build PortfolioRules from one SignalDoc row, or raise UnsupportedRuleError.

    Missing Start Month defaults to 6 only for Portfolio Period 1 (where it does not matter).
    """
    name = row.get("Acronym", "?")
    if row.get("Stock Weight") != "EW":
        raise UnsupportedRuleError(f"{name}: only equal-weighted signals are supported")
    for col in ("Filter", "Quantile Filter"):
        if pd.notna(row.get(col)):
            raise UnsupportedRuleError(f"{name}: {col}={row[col]!r} needs fields not in the panel")
    for col in ("LS Quantile", "Portfolio Period", "Sign"):
        if pd.isna(row.get(col)):
            raise UnsupportedRuleError(f"{name}: {col} is missing in SignalDoc")
    period = int(row["Portfolio Period"])
    start = row.get("Start Month")
    if pd.isna(start):
        if period != 1:
            raise UnsupportedRuleError(f"{name}: Start Month missing with period {period}")
        start = 1.0
    return PortfolioRules(
        quantile=float(row["LS Quantile"]),
        period=period,
        start_month=int(float(str(start))),
        sign=int(row["Sign"]),
        signal_lag=signal_lag,
        ties=ties,
    )


def read_signal_panel(path: Path, signal: str) -> pd.DataFrame:
    """Read (permno, yyyymm, value) for ONE signal column with parquet projection.

    Output columns: permno (int), yyyymm (int, e.g. 199006), value (float, unsigned).
    Raises CostInputError if the column is missing. Never reads any other signal.
    """
    names = pq.read_schema(path).names
    if signal not in names:
        raise CostInputError(f"signal {signal!r} is not a column of {path}")
    tbl = pq.read_table(path, columns=[*PANEL_COLUMNS, signal])
    df: pd.DataFrame = tbl.to_pandas().rename(columns={signal: "value"})
    return df


def _month_index(yyyymm: pd.Series) -> pd.Series:
    """Convert yyyymm integers to a running month number (year * 12 + month - 1)."""
    ym = yyyymm.astype("int64")
    return (ym // 100) * 12 + (ym % 100) - 1


def build_membership(panel: pd.DataFrame, rules: PortfolioRules) -> pd.DataFrame:
    """Build leg membership by holding month.

    Input: columns permno, yyyymm (int), value (float, unsigned signal).
    Output: columns permno, month (int running month number, see ``month_to_yyyymm``), leg
    (+1 long, -1 short). One row per stock per holding month. Rows for holding months beyond
    the last signal month plus ``signal_lag`` are not produced.
    """
    _check_panel(panel)
    finite = np.isfinite(panel["value"].to_numpy(dtype=float))
    if (~finite & panel["value"].notna().to_numpy()).any():
        log.warning(
            "dropping %d infinite signal values",
            int((~finite & panel["value"].notna().to_numpy()).sum()),
        )
    df = panel.loc[finite, ["permno", "yyyymm", "value"]].copy()
    df["m"] = _month_index(df["yyyymm"])
    df["x"] = df["value"] * rules.sign
    cal_month = df["m"] % 12 + 1
    form = df.loc[(cal_month - rules.start_month) % rules.period == 0]
    last_signal_month = int(df["m"].max()) if len(df) else 0
    pieces: list[pd.DataFrame] = []
    for m, grp in form.groupby("m", sort=True):
        legs = _split_legs(grp, rules)
        for k in range(rules.period):
            hold = int(str(m)) + rules.signal_lag + k
            if hold > last_signal_month + rules.signal_lag:
                break
            pieces.append(legs.assign(month=hold))
    if not pieces:
        return pd.DataFrame({"permno": [], "month": [], "leg": []}).astype("int64")
    out = pd.concat(pieces, ignore_index=True)
    return out[["permno", "month", "leg"]].astype("int64")


def _split_legs(grp: pd.DataFrame, rules: PortfolioRules) -> pd.DataFrame:
    """Long and short members of one formation cross-section."""
    x = grp["x"].to_numpy()
    lo = float(np.quantile(x, rules.quantile))
    hi = float(np.quantile(x, 1.0 - rules.quantile))
    if rules.ties == "inclusive":
        is_long, is_short = x >= hi, x <= lo
    else:
        is_long, is_short = x > hi, x < lo
    both = is_long & is_short  # only when every value is equal; drop those stocks
    is_long, is_short = is_long & ~both, is_short & ~both
    perm = grp["permno"].to_numpy()
    return pd.DataFrame(
        {
            "permno": np.concatenate([perm[is_long], perm[is_short]]),
            "leg": np.concatenate([np.full(is_long.sum(), LONG), np.full(is_short.sum(), SHORT)]),
        }
    )


def leg_counts(members: pd.DataFrame) -> pd.DataFrame:
    """Stocks per leg per holding month. Columns: month, nlong, nshort (all int)."""
    c = members.groupby(["month", "leg"]).size().unstack("leg", fill_value=0)  # noqa: PD010
    c = c.reindex(columns=[LONG, SHORT], fill_value=0)
    c.columns = ["nlong", "nshort"]
    return c.reset_index()


def month_to_yyyymm(month: pd.Series) -> pd.Series:
    """Inverse of the running month number: returns yyyymm integers."""
    m = month.astype("int64")
    return (m // 12) * 100 + (m % 12) + 1


def _check_panel(panel: pd.DataFrame) -> None:
    missing = {"permno", "yyyymm", "value"} - set(panel.columns)
    if missing:
        raise CostInputError(f"panel is missing columns {sorted(missing)}")
    if panel.duplicated(["permno", "yyyymm"]).any():
        raise CostInputError("panel has duplicate (permno, yyyymm) rows")
