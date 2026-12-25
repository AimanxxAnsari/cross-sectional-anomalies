"""Post-publication decay of anomaly returns, in the style of McLean and Pontiff (2016).

Regression, per anomaly and pooled:
    ret = a + b_sample * PostSample + b_pub * PostPublication + e
a is the mean return in the original sample, a + b_sample the mean after the sample ended but
before publication, a + b_pub the mean after publication. Returns are monthly simple returns in
decimals, so coefficients are decimals per month.

Window convention (by calendar month, using the month of each date):
  * in sample:        month <= month of sample_end
  * post-sample:      month of sample_end < month <= month of publication_date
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
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from csa.errors import StatsInputError
from csa.stats.newey_west import default_lags

logger = logging.getLogger(__name__)

PANEL_COLUMNS = ("anomaly", "date", "ret")
WINDOW_COLUMNS = ("anomaly", "sample_end", "publication_date")


@dataclass(frozen=True)
class DecayEstimate:
    """Coefficients (decimals per month) and standard errors for one anomaly or the pooled fit.

    decay_fraction = -post_publication / in_sample_mean, the share of the in-sample mean lost
    after publication (NaN if the in-sample mean is zero or not identified).
    """

    label: str
    in_sample_mean: float
    in_sample_se: float
    post_sample: float
    post_sample_se: float
    post_publication: float
    post_publication_se: float
    post_publication_t: float
    decay_fraction: float
    n_obs: int
    n_in_sample: int
    n_post_sample: int
    n_post_publication: int


@dataclass(frozen=True)
class DecayResult:
    """Per-anomaly estimates (in input window order) and the pooled estimate."""

    per_anomaly: tuple[DecayEstimate, ...]
    pooled: DecayEstimate

    def to_frame(self) -> pd.DataFrame:
        """Per-anomaly estimates as a DataFrame indexed by anomaly."""
        rows = [e.__dict__ for e in self.per_anomaly]
        return pd.DataFrame(rows).set_index("label")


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
) -> DecayEstimate:
    n_in, n_sample, n_pub = counts
    for count, name in (
        (n_in, "in-sample"),
        (n_sample, "post-sample"),
        (n_pub, "post-publication"),
    ):
        if count < min_obs:
            raise StatsInputError(f"{label}: {count} {name} observations, need at least {min_obs}")
    design = (
        sm.add_constant(dummies.astype(float), has_constant="add")
        if with_constant
        else dummies.astype(float)
    )
    fit = sm.OLS(y.astype(float), design).fit(cov_type=cov_type, cov_kwds=cov_kwds)
    const = float(fit.params["const"]) if with_constant else math.nan
    const_se = float(fit.bse["const"]) if with_constant else math.nan
    b_pub = float(fit.params["post_publication"])
    frac = -b_pub / const if with_constant and abs(const) > 1e-15 else math.nan
    return DecayEstimate(
        label,
        const,
        const_se,
        float(fit.params["post_sample"]),
        float(fit.bse["post_sample"]),
        b_pub,
        float(fit.bse["post_publication"]),
        float(fit.tvalues["post_publication"]),
        frac,
        len(y),
        n_in,
        n_sample,
        n_pub,
    )


def estimate_decay(
    panel: pd.DataFrame,
    windows: pd.DataFrame,
    month_fixed_effects: bool = False,
    min_obs: int = 12,
) -> DecayResult:
    """Estimate post-publication decay per anomaly and pooled across anomalies.

    Inputs: panel, a long DataFrame with columns anomaly, date (month-end timestamps) and ret
    (monthly simple return, decimal); windows, a DataFrame with columns anomaly, sample_end and
    publication_date; month_fixed_effects, whether the pooled fit removes month effects;
    min_obs, the minimum months required in each of the three windows (per anomaly, and pooled).
    Raises StatsInputError if any anomaly falls short, so filter such anomalies out explicitly.
    Outputs: a DecayResult with coefficients in decimals per month.
    """
    if min_obs < 1:
        raise StatsInputError(f"min_obs must be at least 1, got {min_obs}")
    lab = label_windows(panel, windows)
    lab["ret"] = lab["ret"].astype(float)
    lab = lab.sort_values(["anomaly", "month"], kind="stable")
    names = [a for a in windows["anomaly"] if a in set(lab["anomaly"])]
    flags = ["post_sample", "post_publication"]
    per = []
    for name in names:
        sub = lab[lab["anomaly"] == name]
        lags = default_lags(len(sub))
        per.append(
            _estimate(
                str(name),
                sub["ret"],
                sub[flags],
                "HAC",
                {"maxlags": lags},
                True,
                min_obs,
                _counts(sub),
            )
        )
    y, x = lab["ret"], lab[flags]
    month_codes = pd.factorize(lab["month"])[0]
    if month_fixed_effects:
        by_month = lab.groupby("month")
        y = y - by_month["ret"].transform("mean")
        x = x.astype(float) - by_month[flags].transform("mean")
    pooled = _estimate(
        "pooled",
        y,
        x,
        "cluster",
        {"groups": month_codes},
        not month_fixed_effects,
        min_obs,
        _counts(lab),
    )
    logger.info("decay estimated for %d anomalies", len(per))
    return DecayResult(tuple(per), pooled)
