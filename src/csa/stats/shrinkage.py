"""Empirical Bayes shrinkage of a family of estimated means (normal-normal model).

Model, in the form used by Jensen, Kelly and Pedersen (2023, "Is There a Replication Crisis in
Finance?") and in the spirit of Chen and Velikov (2023): each observed mean is
m_i = mu_i + e_i with e_i ~ N(0, se_i^2), and the true means share a prior mu_i ~ N(mu0, tau^2).
mu0 and tau^2 come from maximum likelihood on the marginal m_i ~ N(mu0, tau^2 + se_i^2) with
tau^2 >= 0. The posterior for each mu_i is normal with mean w_i m_i + (1 - w_i) mu0, where
w_i = tau^2 / (tau^2 + se_i^2), and variance w_i se_i^2.

Units: m and se must share one unit (for example decimals per month or basis points per month);
mu0, tau and the posterior mean and sd come back in that same unit.

Assumptions and limits: the m_i are treated as independent. Anomaly returns are correlated, so
the posterior sds here are too small and P(mu > 0) is too confident. JKP handle this with a
factor-structured prior; this module does not. The standard errors are taken as known.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, stats

from csa.errors import StatsInputError
from csa.stats._checks import FloatArray, as_vector

logger = logging.getLogger(__name__)

MIN_FAMILY = 3


@dataclass(frozen=True)
class ShrinkageResult:
    """Fitted hyperparameters and per-anomaly posteriors.

    mu0, tau2 and tau are scalars in the unit of the input means. observed and se echo the input.
    posterior_mean and posterior_sd are in the input unit. prob_positive is P(mu_i > 0 | data) in
    [0, 1]. weight is w_i in [0, 1], the share of the raw mean kept. log_likelihood is the
    marginal log-likelihood at the fit.
    """

    mu0: float
    tau2: float
    tau: float
    observed: FloatArray
    se: FloatArray
    posterior_mean: FloatArray
    posterior_sd: FloatArray
    prob_positive: FloatArray
    weight: FloatArray
    log_likelihood: float


def _check_inputs(means: ArrayLike, se: ArrayLike) -> tuple[FloatArray, FloatArray]:
    m = as_vector(means, "means", min_obs=MIN_FAMILY)
    s = as_vector(se, "se", min_obs=MIN_FAMILY)
    if m.size != s.size:
        raise StatsInputError(f"means and se differ in length: {m.size} vs {s.size}")
    if np.any(s <= 0.0):
        raise StatsInputError("se must be strictly positive for every anomaly")
    return m, s


def _weighted_mu(m: FloatArray, var: FloatArray) -> float:
    """Precision-weighted mean, the ML estimate of mu0 for given marginal variances."""
    return float(np.sum(m / var) / np.sum(1.0 / var))


def marginal_log_likelihood(m: FloatArray, se: FloatArray, mu0: float, tau2: float) -> float:
    """Log-likelihood of m under m_i ~ N(mu0, tau2 + se_i^2), independent across i."""
    var = tau2 + se**2
    return float(-0.5 * np.sum(np.log(2.0 * np.pi * var) + (m - mu0) ** 2 / var))


def _profile_score(tau2: float, m: FloatArray, se2: FloatArray) -> float:
    """Derivative of the profile log-likelihood in tau2 (mu0 profiled out; envelope theorem)."""
    var = tau2 + se2
    mu = _weighted_mu(m, var)
    return float(0.5 * np.sum((m - mu) ** 2 / var**2 - 1.0 / var))


def fit_hyperparameters(means: ArrayLike, se: ArrayLike) -> tuple[float, float]:
    """ML estimates (mu0, tau2) of the normal-normal model, with tau2 >= 0.

    Inputs: means and se in one common unit. Output: (mu0, tau2) in that unit and its square.
    The profile likelihood has its maximum at tau2 = 0 when the score there is not positive;
    otherwise the score is solved with a bracketed root finder.
    """
    m, s = _check_inputs(means, se)
    se2 = s**2
    if _profile_score(0.0, m, se2) <= 0.0:
        return _weighted_mu(m, se2), 0.0
    # The score is negative for large tau2, so grow the upper end until it changes sign.
    hi = max(float(np.var(m)), float(np.max(se2)), 1e-300)
    for _ in range(200):
        if _profile_score(hi, m, se2) < 0.0:
            break
        hi *= 2.0
    else:
        raise StatsInputError("could not bracket the ML estimate of tau2")
    tau2 = float(optimize.brentq(_profile_score, 0.0, hi, args=(m, se2), xtol=1e-14, rtol=1e-12))
    return _weighted_mu(m, se2 + tau2), tau2


def shrink(means: ArrayLike, se: ArrayLike) -> ShrinkageResult:
    """Fit the prior by ML and return the posterior of every mu_i.

    Inputs: means (observed means) and se (their standard errors, strictly positive), equal
    length of at least 3, in one common unit. Output: a ShrinkageResult in the same unit.
    When tau2 = 0 the prior is a point mass at mu0, so every posterior sd is 0 and
    P(mu > 0) is 1 or 0 (0.5 if mu0 is exactly 0).
    """
    m, s = _check_inputs(means, se)
    mu0, tau2 = fit_hyperparameters(m, s)
    weight = tau2 / (tau2 + s**2)
    post_mean = weight * m + (1.0 - weight) * mu0
    post_sd = np.sqrt(weight) * s
    safe_sd = np.where(post_sd > 0.0, post_sd, 1.0)
    prob = np.where(
        post_sd > 0.0,
        stats.norm.cdf(post_mean / safe_sd),
        np.where(post_mean > 0.0, 1.0, np.where(post_mean < 0.0, 0.0, 0.5)),
    )
    ll = marginal_log_likelihood(m, s, mu0, tau2)
    logger.debug("shrinkage fit: mu0=%.6g tau=%.6g n=%d", mu0, np.sqrt(tau2), m.size)
    return ShrinkageResult(
        mu0=mu0,
        tau2=tau2,
        tau=float(np.sqrt(tau2)),
        observed=m,
        se=s,
        posterior_mean=np.asarray(post_mean, dtype=np.float64),
        posterior_sd=np.asarray(post_sd, dtype=np.float64),
        prob_positive=np.asarray(prob, dtype=np.float64),
        weight=np.asarray(weight, dtype=np.float64),
        log_likelihood=ll,
    )
