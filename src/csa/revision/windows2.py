"""Four exclusive windows per predictor, and the three window versions (post-registration).

The registered convention (``csa.stats.label_windows``, used here unchanged) counts every month
up to December of the last sample year as in-sample, including months before the original sample
started. This module adds the missing boundary, January of the first sample year, so that
``pre_start``, ``in_sample``, ``post_sample`` and ``post_publication`` are exclusive and cover
every row. Returns pass through untouched (monthly decimals).

Versions (``apply_version``):
  * "registered": pre-start months count as in-sample, as in the earlier study;
  * "dropped": pre-start rows are removed (the main version);
  * "dummy": pre-start rows are kept and flagged, for use as their own regressor.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

import pandas as pd

from csa.errors import StatsInputError
from csa.stats import label_windows, windows_frame

Version = Literal["registered", "dropped", "dummy"]
VERSIONS: Final[tuple[Version, ...]] = get_args(Version)
WINDOWS: Final = ("pre_start", "in_sample", "post_sample", "post_publication")
META_COLUMNS: Final = ("signalname", "sample_start_year", "sample_end_year", "year")


def label_four_windows(panel: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Label each row of a long panel with exactly one of the four windows.

    Inputs: panel with columns anomaly, date (month end) and ret (monthly decimal); meta with
    columns signalname, sample_start_year, sample_end_year and year (publication year), one row
    per predictor, covering every anomaly in the panel.
    Output: columns anomaly, date, ret, month (monthly Period) and the four boolean flags, in
    the panel's row order. Raises StatsInputError on missing or inconsistent years.
    """
    missing = [c for c in META_COLUMNS if c not in meta.columns]
    if missing:
        raise StatsInputError(f"meta is missing columns {missing}")
    used = meta.loc[meta["signalname"].isin(panel["anomaly"]), list(META_COLUMNS)]
    if used[list(META_COLUMNS)].isna().any().any():
        raise StatsInputError("meta has missing years")
    if (used["sample_start_year"] > used["sample_end_year"]).any():
        raise StatsInputError("a sample starts after it ends")
    windows = windows_frame(
        used["signalname"].tolist(),
        used["sample_end_year"].astype(int).tolist(),
        used["year"].astype(int).tolist(),
    )
    out = label_windows(panel, windows)
    start = used.set_index("signalname")["sample_start_year"].astype(int)
    out["pre_start"] = out["month"].dt.year < out["anomaly"].map(start)
    out["in_sample"] = ~(out["pre_start"] | out["post_sample"] | out["post_publication"])
    if not (out[list(WINDOWS)].sum(axis=1) == 1).all():
        raise StatsInputError("the four windows do not partition the panel")
    return out


def apply_version(labelled: pd.DataFrame, version: Version) -> pd.DataFrame:
    """Turn the output of ``label_four_windows`` into one of the three versions.

    Output adds mo (months since 1970-01), and integer codes a (predictor) and m (calendar month,
    in time order). The codes are rebuilt after rows are dropped so they have no gaps. Rows are
    sorted by (anomaly, month).
    """
    if version not in VERSIONS:
        raise StatsInputError(f"unknown window version {version!r}")
    out = labelled.copy()
    if version == "registered":
        out["in_sample"] = out["in_sample"] | out["pre_start"]
        out["pre_start"] = False
    elif version == "dropped":
        out = out.loc[~out["pre_start"]].copy()
    out["mo"] = (out["month"].dt.year - 1970) * 12 + out["month"].dt.month - 1
    out = out.sort_values(["anomaly", "mo"]).reset_index(drop=True)
    out["a"] = pd.factorize(out["anomaly"], sort=True)[0]
    out["m"] = pd.factorize(out["mo"], sort=True)[0]
    return out


def window_counts(versioned: pd.DataFrame) -> pd.DataFrame:
    """Months per predictor (index anomaly) in each window (columns as in WINDOWS)."""
    return versioned.groupby("anomaly")[list(WINDOWS)].sum().astype(int)
