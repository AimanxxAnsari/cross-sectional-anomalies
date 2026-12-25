"""Post-publication decay of anomaly returns, in the style of McLean and Pontiff (2016).

Regression, per anomaly and pooled:
    ret = a + b_sample * PostSample + b_pub * PostPublication + e
a is the mean return in the original sample, a + b_sample the mean after the sample ended but
before publication, a + b_pub the mean after publication. Returns are monthly simple returns in
decimals, so coefficients are decimals per month.

Window convention (by calendar month, using the month of each date):
  * in sample:        month <= month of sample_end
  * post-sample:      month of sample_end < month <= month of publication_date (may be empty)
  * post-publication: month > month of publication_date
The publication month itself is therefore in the post-sample window, not the post-publication
one, because a paper released part-way through a month cannot have been traded on for the whole
month. sample_end must not be later than the publication month.

Standard errors: per anomaly, Newey-West (HAC) with the default lag rule. Pooled: clustered by
month, which allows any correlation across anomalies within a month. With
month_fixed_effects=True the pooled regression also removes a month effect (return variation
common to all anomalies in a month), by demeaning within month; the constant is then not
identified and in_sample_mean is NaN.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from csa.errors import StatsInputError
from csa.stats._checks import Alternative, Distribution, check_test_options, p_value_from_t
from csa.stats.newey_west import default_lags

logger = logging.getLogger(__name__)

PANEL_COLUMNS = ("anomaly", "date", "ret")
WINDOW_COLUMNS = ("anomaly", "sample_end", "publication_date")


@dataclass(frozen=True)
class DecayEstimate:
    """Coefficients (decimals per month), standard errors and p-values for one fit.

    decay_fraction = -post_publication / in_sample_mean, the share of the in-sample mean lost
    after publication (NaN if the in-sample mean is zero or not identified). post_sample and
    its se and p-value are NaN when the anomaly has no post-sample months (the dummy is then
    absent from its regression). p-values follow `alternative` ('greater' tests the coefficient
    > 0, so use 'less' to test for decay) and `distribution` ('normal', or 't' with df
    degrees of freedom: observations minus parameters for HAC fits, clusters minus one for
    clustered fits). clustering says how the standard errors were computed.
    """

    label: str
    in_sample_mean: float
    in_sample_se: float
    post_sample: float
    post_sample_se: float
    post_sample_p: float
    post_publication: float
    post_publication_se: float
    post_publication_t: float
    post_publication_p: float
    decay_fraction: float
    n_obs: int
    n_in_sample: int
    n_post_sample: int
    n_post_publication: int
    alternative: str
    distribution: str
    df: float
    clustering: str


@dataclass(frozen=True)
class DecayResult:
    """Per-anomaly estimates (in input window order) and the pooled estimate."""

    per_anomaly: tuple[DecayEstimate, ...]
    pooled: DecayEstimate

    def to_frame(self) -> pd.DataFrame:
        """Per-anomaly estimates as a DataFrame indexed by anomaly."""
        rows = [e.__dict__ for e in self.per_anomaly]
        return pd.DataFrame(rows).set_index("label")


def windows_from_years(
    sample_end_year: int, publication_year: int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Window boundaries on the McLean-Pontiff year convention.

    Returns (sample_end, publication_date) = (Dec 31 of sample_end_year, Dec 31 of
    publication_year). With the month convention in the module docstring, December of the
    publication year is the last post-sample month and the following January is the first
    post-publication month. If both years are equal there are no post-sample months.
    """
    for y in (sample_end_year, publication_year):
        if isinstance(y, bool) or not isinstance(y, int | np.integer):
            raise StatsInputError(f"years must be integers, got {y!r}")
    if sample_end_year > publication_year:
        raise StatsInputError(
            f"sample_end_year {sample_end_year} is after publication_year {publication_year}"
        )
    return pd.Timestamp(int(sample_end_year), 12, 31), pd.Timestamp(int(publication_year), 12, 31)


def windows_frame(
    anomalies: Sequence[str], sample_end_years: Sequence[int], publication_years: Sequence[int]
) -> pd.DataFrame:
    """Build the windows DataFrame (anomaly, sample_end, publication_date) from years."""
    if not len(anomalies) == len(sample_end_years) == len(publication_years):
        raise StatsInputError("anomalies, sample_end_years and publication_years differ in length")
    rows = [
        (a, *windows_from_years(e, p))
        for a, e, p in zip(anomalies, sample_end_years, publication_years, strict=True)
    ]
    return pd.DataFrame(rows, columns=list(WINDOW_COLUMNS))


def _check_inputs(panel: pd.DataFrame, windows: pd.DataFrame) -> None:
    for frame, cols, what in (
        (panel, PANEL_COLUMNS, "panel"),
        (windows, WINDOW_COLUMNS, "windows"),
    ):
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise StatsInputError(f"{what} must be a non-empty DataFrame")
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise StatsInputError(f"{what} is missing columns {missing}")
    if (
        panel[list(PANEL_COLUMNS)].isna().any().any()
        or not np.isfinite(panel["ret"].astype(float)).all()
    ):
        raise StatsInputError("panel contains NaN or infinite values")
    if windows[list(WINDOW_COLUMNS)].isna().any().any():
        raise StatsInputError("windows contains missing values")
    if panel.duplicated(["anomaly", "date"]).any():
        raise StatsInputError("panel has duplicate (anomaly, date) rows")
    if windows["anomaly"].duplicated().any():
        raise StatsInputError("windows has duplicate anomalies")
    unknown = set(panel["anomaly"]) - set(windows["anomaly"])
    if unknown:
        raise StatsInputError(f"no window boundaries for anomalies {sorted(map(str, unknown))[:5]}")


def label_windows(panel: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Add boolean columns post_sample and post_publication (and a month Period) to the panel.

    See the module docstring for which months fall in which window. Returns a new DataFrame.
    """
    _check_inputs(panel, windows)
    bounds = windows.set_index("anomaly")
    end = pd.to_datetime(bounds["sample_end"]).dt.to_period("M")
    pub = pd.to_datetime(bounds["publication_date"]).dt.to_period("M")
    if (end > pub).any():
        bad = list(map(str, end.index[end > pub]))[:5]
        raise StatsInputError(f"sample_end is after the publication month for {bad}")
    out = panel[list(PANEL_COLUMNS)].copy()
    out["month"] = pd.to_datetime(out["date"]).dt.to_period("M")
    out["post_sample"] = (out["month"] > out["anomaly"].map(end)) & (
        out["month"] <= out["anomaly"].map(pub)
    )
    out["post_publication"] = out["month"] > out["anomaly"].map(pub)
    return out


def _counts(frame: pd.DataFrame) -> tuple[int, int, int]:
    n_sample = int(frame["post_sample"].sum())
    n_pub = int(frame["post_publication"].sum())
    return len(frame) - n_sample - n_pub, n_sample, n_pub


def _estimate(
    label: str,
    y: pd.Series,
    dummies: pd.DataFrame,
    cov_type: str,
    cov_kwds: dict[str, object],
    with_constant: bool,
    min_obs: int,
    counts: tuple[int, int, int],
    test: tuple[str, str, float | None],
    clustering: str,
) -> DecayEstimate:
    """One regression. dummies holds post_sample and post_publication; test is
    (alternative, distribution, df) with df None meaning observations minus parameters."""
    n_in, n_sample, n_pub = counts
    for count, name in ((n_in, "in-sample"), (n_pub, "post-publication")):
        if count < min_obs:
            raise StatsInputError(f"{label}: {count} {name} observations, need at least {min_obs}")
    has_sample = n_sample > 0
    x = dummies if has_sample else dummies[["post_publication"]]
    design = (
        sm.add_constant(x.astype(float), has_constant="add") if with_constant else x.astype(float)
    )
    fit = sm.OLS(y.astype(float), design).fit(cov_type=cov_type, cov_kwds=cov_kwds)
    alt, dist, df = test
    df_used = float(len(y) - design.shape[1]) if df is None else df

    def pval(name: str) -> float:
        return p_value_from_t(float(fit.tvalues[name]), alt, dist, df_used)

    const = float(fit.params["const"]) if with_constant else math.nan
    b_pub = float(fit.params["post_publication"])
    nan = math.nan
    return DecayEstimate(
        label=label,
        in_sample_mean=const,
        in_sample_se=float(fit.bse["const"]) if with_constant else nan,
        post_sample=float(fit.params["post_sample"]) if has_sample else nan,
        post_sample_se=float(fit.bse["post_sample"]) if has_sample else nan,
        post_sample_p=pval("post_sample") if has_sample else nan,
        post_publication=b_pub,
        post_publication_se=float(fit.bse["post_publication"]),
        post_publication_t=float(fit.tvalues["post_publication"]),
        post_publication_p=pval("post_publication"),
        decay_fraction=-b_pub / const if with_constant and abs(const) > 1e-15 else nan,
        n_obs=len(y),
        n_in_sample=n_in,
        n_post_sample=n_sample,
        n_post_publication=n_pub,
        alternative=alt,
        distribution=dist,
        df=df_used,
        clustering=clustering,
    )


def estimate_decay(
    panel: pd.DataFrame,
    windows: pd.DataFrame,
    month_fixed_effects: bool = False,
    min_obs: int = 12,
    alternative: Alternative = "two-sided",
    distribution: Distribution = "normal",
    pooled_clustering: Literal["month", "two-way"] = "month",
) -> DecayResult:
    """Estimate post-publication decay per anomaly and pooled across anomalies.

    Inputs: panel, a long DataFrame with columns anomaly, date (month-end timestamps) and ret
    (monthly simple return, decimal); windows, a DataFrame with columns anomaly, sample_end and
    publication_date; month_fixed_effects, whether the pooled fit removes month effects;
    min_obs, the minimum months required in the in-sample and post-publication windows (per
    anomaly, and pooled). The post-sample window may be empty for an anomaly (publication in
    the same month as the sample end), in which case its dummy is dropped for that anomaly.
    alternative and distribution choose the p-values (see DecayEstimate). pooled_clustering is
    "month" (default) or "two-way" (month and anomaly) for the pooled standard errors.
    Raises StatsInputError if any anomaly falls short, so filter such anomalies out explicitly.
    Outputs: a DecayResult with coefficients in decimals per month.
    """
    if min_obs < 1:
        raise StatsInputError(f"min_obs must be at least 1, got {min_obs}")
    check_test_options(alternative, distribution)
    if pooled_clustering not in ("month", "two-way"):
        raise StatsInputError(
            f"pooled_clustering must be 'month' or 'two-way', got {pooled_clustering!r}"
        )
    lab = label_windows(panel, windows)
    lab["ret"] = lab["ret"].astype(float)
    lab = lab.sort_values(["anomaly", "month"], kind="stable")
    present = set(lab["anomaly"])
    names = [a for a in windows["anomaly"] if a in present]
    flags = ["post_sample", "post_publication"]
    per = []
    for name in names:
        sub = lab[lab["anomaly"] == name]
        kwds: dict[str, object] = {"maxlags": default_lags(len(sub))}
        per.append(
            _estimate(
                str(name),
                sub["ret"],
                sub[flags],
                "HAC",
                kwds,
                True,
                min_obs,
                _counts(sub),
                (alternative, distribution, None),
                "newey-west",
            )
        )
    pooled = _pooled(
        lab, flags, month_fixed_effects, min_obs, alternative, distribution, pooled_clustering
    )
    logger.info("decay estimated for %d anomalies", len(per))
    return DecayResult(tuple(per), pooled)


def _pooled(
    lab: pd.DataFrame,
    flags: list[str],
    month_fixed_effects: bool,
    min_obs: int,
    alternative: str,
    distribution: str,
    clustering: str,
) -> DecayEstimate:
    y, x = lab["ret"], lab[flags]
    months = pd.factorize(lab["month"])[0]
    if month_fixed_effects:
        by_month = lab.groupby("month")
        y = y - by_month["ret"].transform("mean")
        x = x.astype(float) - by_month[flags].transform("mean")
    groups = months
    n_clusters = int(months.max()) + 1
    if clustering == "two-way":
        anomalies = pd.factorize(lab["anomaly"])[0]
        groups = np.column_stack([months, anomalies])
        n_clusters = min(n_clusters, int(anomalies.max()) + 1)
    return _estimate(
        "pooled",
        y,
        x,
        "cluster",
        {"groups": groups},
        not month_fixed_effects,
        min_obs,
        _counts(lab),
        (alternative, distribution, float(n_clusters - 1)),
        "month" if clustering == "month" else "month and anomaly",
    )
