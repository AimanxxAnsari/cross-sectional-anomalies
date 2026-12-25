"""Sharpe ratios and their inference: PSR, expected maximum Sharpe, deflated Sharpe.

Ideas follow Bailey and Lopez de Prado (2012, 2014). Unlike an implementation that fixes 252
trading days, every function here works in per-period units and takes periods_per_year
explicitly where it annualises (12 for monthly data). Annualised Sharpe = per-period Sharpe *
sqrt(periods_per_year), which assumes returns are serially uncorrelated.

Inside the PSR and expected-max formulas the Sharpe ratio, the benchmark and the variance of
trial Sharpes are all per period. Kurtosis is the ordinary (non-excess) kurtosis, 3 for a normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from csa.errors import StatsInputError
from csa.stats._checks import as_vector, check_periods_per_year

EULER_GAMMA = 0.5772156649015329
MIN_OBS = 8


@dataclass(frozen=True)
class SharpeRatio:
    """Sharpe ratio of a return series, per period and annualised, with sample moments."""

    per_period: float
    annualised: float
    n: int
    skewness: float
    kurtosis: float
    periods_per_year: float


@dataclass(frozen=True)
class DeflatedSharpe:
    """Deflated Sharpe ratio result.

    deflated is PSR measured against expected_max_per_period, the Sharpe the best of n_trials
    would show by luck alone. Probabilities are in [0, 1]; annualised fields use periods_per_year.
    """

    sharpe: SharpeRatio
    n_trials: int
    expected_max_per_period: float
    expected_max_annualised: float
    psr_vs_zero: float
    deflated: float


def annualise_sharpe(sr_per_period: float, periods_per_year: float) -> float:
    """Annualise a per-period Sharpe ratio: sr * sqrt(periods_per_year)."""
    return float(sr_per_period) * math.sqrt(check_periods_per_year(periods_per_year))


def sharpe_ratio(returns: ArrayLike, periods_per_year: float, rf: float = 0.0) -> SharpeRatio:
    """Sharpe ratio of simple periodic returns.

    Inputs: returns (1-D, decimals, at least 8, no NaNs); periods_per_year; rf, the constant
    per-period risk-free return in decimals (use 0 if the returns are already excess returns).
    Uses the sample standard deviation (ddof=1). Raises if the series has zero variance.
    """
    ppy = check_periods_per_year(periods_per_year)
    x = as_vector(returns, "returns", MIN_OBS) - float(rf)
    sd = float(x.std(ddof=1))
    if sd <= 0.0:
        raise StatsInputError("returns have zero variance, the Sharpe ratio is undefined")
    sr = float(x.mean()) / sd
    return SharpeRatio(
        per_period=sr,
        annualised=sr * math.sqrt(ppy),
        n=int(x.size),
        skewness=float(stats.skew(x)),
        kurtosis=float(stats.kurtosis(x, fisher=False)),
        periods_per_year=ppy,
    )


def probabilistic_sharpe_ratio(
    sr: float, n: int, skewness: float = 0.0, kurtosis: float = 3.0, sr_benchmark: float = 0.0
) -> float:
    """P(true Sharpe > sr_benchmark) given an observed per-period Sharpe over n periods.

    PSR = Phi((sr - sr*) sqrt(n - 1) / sqrt(1 - skew sr + (kurt - 1) / 4 sr^2)), all per period.
    Equals 0.5 exactly when sr equals the benchmark.
    """
    if n < 2:
        raise StatsInputError(f"n must be at least 2, got {n}")
    var_term = 1.0 - skewness * sr + (kurtosis - 1.0) / 4.0 * sr**2
    if not math.isfinite(var_term) or var_term <= 0.0:
        raise StatsInputError(
            "non-positive variance term: skewness, kurtosis and sr are inconsistent"
        )
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(var_term)
    return float(stats.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum per-period Sharpe over n_trials trials whose true Sharpe is zero.

    var_sr is the cross-trial variance of the per-period Sharpe estimates. Uses the false
    strategy theorem approximation sqrt(var) ((1 - g) z(1 - 1/N) + g z(1 - 1/(N e))), with g
    Euler's constant. Returns 0 for a single trial.
    """
    if n_trials < 1:
        raise StatsInputError(f"n_trials must be at least 1, got {n_trials}")
    if not math.isfinite(var_sr) or var_sr < 0.0:
        raise StatsInputError(f"var_sr must be finite and non-negative, got {var_sr}")
    if n_trials == 1:
        return 0.0
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe_ratio(
    returns: ArrayLike, trial_sharpes: ArrayLike, periods_per_year: float, rf: float = 0.0
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the selected strategy given all the trials that were run.

    Inputs: returns of the selected strategy; trial_sharpes, the per-period Sharpe ratio of every
    trial including the selected one (at least 2, no NaNs); periods_per_year; rf as in
    sharpe_ratio. The trial Sharpes must be on the same per-period basis as the returns.
    """
    ppy = check_periods_per_year(periods_per_year)
    sr = sharpe_ratio(returns, ppy, rf)
    trials = as_vector(trial_sharpes, "trial_sharpes", 2)
    sr0 = expected_max_sharpe(int(trials.size), float(np.var(trials, ddof=1)))
    psr0 = probabilistic_sharpe_ratio(sr.per_period, sr.n, sr.skewness, sr.kurtosis, 0.0)
    dsr = probabilistic_sharpe_ratio(sr.per_period, sr.n, sr.skewness, sr.kurtosis, sr0)
    return DeflatedSharpe(sr, int(trials.size), sr0, annualise_sharpe(sr0, ppy), psr0, dsr)
