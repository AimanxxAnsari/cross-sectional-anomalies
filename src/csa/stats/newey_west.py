"""Mean of a return series with a Newey-West (HAC) standard error.

Conventions: returns are simple periodic returns in decimals. The annualised mean is the
per-period mean times periods_per_year (12 for monthly data), an arithmetic annualisation.

Standard error: Bartlett kernel with L lags,
    long-run variance = g0 + 2 * sum_{l=1..L} (1 - l / (L + 1)) * g_l,
    g_l = (1/T) * sum_t (x_t - xbar)(x_{t-l} - xbar),
    se  = sqrt(long-run variance / T).
With L = 0 this is the plain standard error with a divide-by-T variance (no small-sample
correction), so se = std(ddof=0) / sqrt(T).

P-values: from t = mean / se against a normal (default) or Student-t with T - 1 degrees of
freedom, with an explicit alternative ('two-sided', 'greater' for mean > 0, 'less'). The result
records the alternative and distribution that were used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from csa.errors import StatsInputError
from csa.stats._checks import (
    Alternative,
    Distribution,
    FloatArray,
    as_matrix,
    as_vector,
    check_periods_per_year,
    p_value_from_t,
)

MIN_OBS = 8


def default_lags(n: int) -> int:
    """Default Newey-West lag: floor(4 * (n / 100) ** (2 / 9)), the Newey and West (1994) rule.

    This is the plug-in rule used by many statistics packages. For n = 600 months it gives 5.
    """
    if n < 1:
        raise StatsInputError(f"n must be positive, got {n}")
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))  # noqa: RUF046


@dataclass(frozen=True)
class NeweyWestMean:
    """Mean of a series with HAC inference.

    mean and se are per period, in decimals. annualised_mean = mean * periods_per_year.
    t is mean / se. lags is the number of Bartlett lags used, n the number of observations.
    """

    mean: float
    se: float
    t: float
    lags: int
    n: int
    periods_per_year: float
    annualised_mean: float
    p_value: float
    alternative: str
    distribution: str


def _resolve_lags(lags: int | None, n: int) -> int:
    if lags is None:
        return min(default_lags(n), n - 1)
    if isinstance(lags, bool) or not isinstance(lags, int | np.integer) or lags < 0 or lags >= n:
        raise StatsInputError(f"lags must be an integer in [0, {n - 1}], got {lags!r}")
    return int(lags)


def newey_west_matrix(x: ArrayLike, lags: int | None = None) -> tuple[FloatArray, FloatArray, int]:
    """Means and Newey-West standard errors for each column of a (T, K) panel.

    Inputs: x with T periods in rows and K series in columns, no NaNs. Returns (means, ses, lags),
    both arrays of length K in the same units as x. Raises StatsInputError if any column is
    constant (the standard error would be zero and the t-statistic undefined).
    """
    arr = as_matrix(x, "x", MIN_OBS)
    n = arr.shape[0]
    n_lags = _resolve_lags(lags, n)
    means = arr.mean(axis=0)
    centred = arr - means
    lrv = (centred * centred).sum(axis=0) / n
    for lag in range(1, n_lags + 1):
        weight = 1.0 - lag / (n_lags + 1.0)
        lrv += 2.0 * weight * (centred[lag:] * centred[:-lag]).sum(axis=0) / n
    if np.any(lrv <= 0.0):
        raise StatsInputError("a series has zero long-run variance, the t-statistic is undefined")
    return means, np.sqrt(lrv / n), n_lags


def newey_west_mean(
    returns: ArrayLike,
    periods_per_year: float,
    lags: int | None = None,
    alternative: Alternative = "two-sided",
    distribution: Distribution = "normal",
) -> NeweyWestMean:
    """Mean return with Newey-West standard error and t-statistic.

    Inputs: returns, a 1-D sequence of simple periodic returns (decimals, at least 8, no NaNs);
    periods_per_year, e.g. 12 for monthly; lags, the Bartlett lag count or None for
    floor(4 (T/100)^(2/9)); alternative and distribution select the p-value (normal, or t with
    T - 1 df). Outputs: a NeweyWestMean. Assumes weak stationarity of the series.
    """
    ppy = check_periods_per_year(periods_per_year)
    x = as_vector(returns, "returns", MIN_OBS)
    means, ses, n_lags = newey_west_matrix(x[:, None], lags)
    mean, se = float(means[0]), float(ses[0])
    return NeweyWestMean(
        mean=mean,
        se=se,
        t=mean / se,
        lags=n_lags,
        n=int(x.size),
        periods_per_year=ppy,
        annualised_mean=mean * ppy,
        p_value=p_value_from_t(mean / se, alternative, distribution, x.size - 1),
        alternative=alternative,
        distribution=distribution,
    )
