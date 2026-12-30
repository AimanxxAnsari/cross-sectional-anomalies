"""Shared panel helpers for the post-registration revision round.

Everything here reads returns through ``csa.data.load_returns``, which cuts every month from
2024-01 on, so no revision code can see the holdout. Returns are monthly decimals.

The windows follow the registered McLean-Pontiff convention (``csa.stats.windows_frame``):
in-sample up to December of the sample end year, post-sample up to December of the
publication year, post-publication from the January after.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from csa.data import load_returns
from csa.data.config import REPO_ROOT, TableSchema
from csa.errors import StatsInputError
from csa.stats import label_windows, windows_frame

SIGNAL = "signalname"
FAMILY_PATH = REPO_ROOT / "results" / "family.csv"
RETURNS_PATH = REPO_ROOT / "data" / "raw" / "PredictorPortsFull.parquet"
LAST_MONTH = pd.Period("2023-12", freq="M")


def load_family(path: Path = FAMILY_PATH, *, h2_only: bool = True) -> pd.DataFrame:
    """The v1 test family table (results/family.csv), by default only the H2 family (208)."""
    fam = pd.read_csv(path)
    if h2_only:
        fam = fam.loc[fam["included_h2"].astype(bool)]
    return fam.reset_index(drop=True)


def load_long(
    names: Sequence[str] | None = None,
    *,
    path: Path = RETURNS_PATH,
    schema: TableSchema | None = None,
) -> pd.DataFrame:
    """Long panel with columns anomaly, date, month, ret (decimals), months up to 2023-12.

    names: signals to keep (None keeps all). path: any OSAP portfolio file with the
    signalname, port, date, ret layout; the locked loader applies the port filter and the
    percent-to-decimal conversion.
    """
    raw = load_returns(Path(path), schema=schema)
    if names is not None:
        raw = raw.loc[raw[SIGNAL].isin(list(names))]
    out = raw[[SIGNAL, "date", "ret"]].rename(columns={SIGNAL: "anomaly"}).copy()
    out["ret"] = out["ret"].astype(float)
    out["month"] = pd.to_datetime(out["date"]).dt.to_period("M")
    if (out["month"] > LAST_MONTH).any():
        raise StatsInputError("a month after 2023-12 reached the revision panel")
    return out.sort_values(["anomaly", "month"]).reset_index(drop=True)


def windows_for(
    names: Sequence[str], family: pd.DataFrame, *, publication_shift_years: int = 0
) -> pd.DataFrame:
    """Windows frame (anomaly, sample_end, publication_date) for the named signals.

    publication_shift_years moves every publication year later by that many years, for the
    robustness check that treats the effect as starting later than the paper's date.
    """
    if publication_shift_years < 0:
        raise StatsInputError("publication_shift_years must be zero or positive")
    meta = family.set_index(SIGNAL).loc[list(names)]
    pub = (meta["year"].astype(int) + publication_shift_years).tolist()
    return windows_frame(list(names), meta["sample_end_year"].astype(int).tolist(), pub)


def labelled(long: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """The panel restricted to the windowed anomalies, with post_sample and post_publication."""
    sub = long.loc[long["anomaly"].isin(windows["anomaly"]), ["anomaly", "date", "ret"]]
    return label_windows(sub.reset_index(drop=True), windows)


def post_publication_wide(
    long: pd.DataFrame, windows: pd.DataFrame, *, start: str | None = None
) -> pd.DataFrame:
    """Months x anomalies of post-publication returns, NaN where not observed.

    start: optional first month (for example "2006-01") to keep only later months.
    """
    lab = labelled(long, windows)
    post = lab.loc[lab["post_publication"]]
    wide = post.pivot_table(index="month", columns="anomaly", values="ret", aggfunc="first")
    wide = wide.sort_index()
    if start is not None:
        wide = wide.loc[wide.index >= pd.Period(start, freq="M")]
    return wide[[a for a in windows["anomaly"] if a in wide.columns]]
