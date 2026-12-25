"""Block bootstrap of whole time blocks, and a Romano-Wolf max-t test for many anomalies.

The resampling indices are drawn once per replication and applied to every column (anomaly) at
the same time, so the cross-anomaly correlation and the short-range time dependence inside
blocks are preserved in each resampled panel. Resampling is circular, so every date can start
a block and the sample wraps around at the end.

Block length rule (default): ceil(T ** (1/3)), a common rule of thumb for the mean (9 for
T = 600). For the stationary bootstrap (Politis and Romano 1994) this is the mean block length
and actual lengths are geometric; for the moving bootstrap it is the fixed block length.

Romano-Wolf (2005) stepdown: the family is the means of the K series, tested against zero.
Each statistic is a score of t_k = mean_k / se_k: t_k for alternative "greater" (mean > 0),
-t_k for "less", |t_k| for "two-sided" (signed max-t, no abs, for the one-sided versions). The
bootstrap distribution is built on series re-centred to mean zero (the null), and the critical
values come from the max of the replicated scores over the hypotheses still standing at each
step.

Studentisation (se_k), the same rule for the data and for every replication:
  * "iid" (default): se_k = sd_k / sqrt(T). Cheap. The block resampling carries the dependence,
    so the max-t distribution is still a consistent approximation, but the statistic is not
    asymptotically pivotal when the series are autocorrelated.
  * "hac": se_k is the Newey-West standard error with hac_lags lags (default rule if None).
    Slower (one HAC pass per replication) but pivotal under serial dependence, which is what
    the bootstrap theory wants. Use it when the returns are autocorrelated.
Bootstrap p-values use the (1 + count) / (B + 1) convention, so they are never exactly zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from csa.errors import StatsInputError
from csa.stats._checks import (
    Alternative,
    FloatArray,
    as_matrix,
    as_vector,
    check_positive_int,
    check_test_options,
    check_unit_interval,
    make_rng,
)
from csa.stats.newey_west import newey_west_matrix

BlockMethod = Literal["stationary", "moving"]
Studentisation = Literal["iid", "hac"]
MIN_OBS = 20


def default_block_length(n: int) -> int:
    """Default block length ceil(n ** (1/3)), at least 1."""
    check_positive_int(n, "n")
    return max(1, math.ceil(n ** (1.0 / 3.0)))


def block_bootstrap_indices(
    n: int,
    n_boot: int,
    block_length: int | None = None,
    rng: np.random.Generator | int = 0,
    method: BlockMethod = "stationary",
) -> NDArray[np.int64]:
    """Row indices of shape (n_boot, n) for a circular block bootstrap of n time points.

    method "stationary": a new random block starts at each step with probability 1 / block_length
    (geometric block lengths). method "moving": fixed blocks of block_length consecutive dates,
    each starting at a random date. Use the same index row for every column to keep dependence.
    """
    n = check_positive_int(n, "n", 2)
    n_boot = check_positive_int(n_boot, "n_boot")
    length = default_block_length(n) if block_length is None else block_length
    length = check_positive_int(length, "block_length")
    if length > n:
        raise StatsInputError(f"block_length {length} exceeds the sample size {n}")
    if method not in ("stationary", "moving"):
        raise StatsInputError(f"unknown method {method!r}, use 'stationary' or 'moving'")
    gen = make_rng(rng)
    steps = np.arange(n)
    starts = gen.integers(0, n, size=(n_boot, n))
    if method == "stationary":
        restart = gen.random((n_boot, n)) < 1.0 / length
    else:
        restart = np.broadcast_to(steps % length == 0, (n_boot, n)).copy()
    restart[:, 0] = True
    last_restart = np.maximum.accumulate(np.where(restart, steps, 0), axis=1)
    anchor = np.take_along_axis(starts, last_restart, axis=1)
    out: NDArray[np.int64] = ((anchor + steps - last_restart) % n).astype(np.int64)
    return out


def _score(t: FloatArray, alternative: str) -> FloatArray:
    """Test score for which large values mean evidence against the null."""
    if alternative == "greater":
        return t
    if alternative == "less":
        return -t
    return np.abs(t)


@dataclass(frozen=True)
class RomanoWolfResult:
    """Romano-Wolf output, one entry per column of the input, in input order.

    means are per period (decimals). t_stats are signed. pvalues_adjusted are familywise
    adjusted p-values for the stated alternative; reject is True where pvalues_adjusted <= alpha.
    alternative, studentisation and hac_lags record how the test was run (hac_lags is None for
    iid studentisation).
    """

    means: FloatArray
    t_stats: FloatArray
    pvalues_unadjusted: FloatArray
    pvalues_adjusted: FloatArray
    reject: NDArray[np.bool_]
    alpha: float
    n_boot: int
    block_length: int
    method: str
    n: int
    alternative: str
    studentisation: str
    hac_lags: int | None


def _t_stats(sample: FloatArray, studentisation: str, hac_lags: int | None) -> FloatArray:
    """Signed t-statistics of the column means of sample under the chosen studentisation."""
    n = sample.shape[0]
    if studentisation == "hac":
        means, ses, _ = newey_west_matrix(sample, hac_lags)
        out: FloatArray = means / ses
        return out
    sd = sample.std(axis=0, ddof=1)
    if np.any(sd <= 0.0):
        raise StatsInputError("a series has zero variance, the t-statistic is undefined")
    out = sample.mean(axis=0) / (sd / math.sqrt(n))
    return out


def _bootstrap_scores(
    centred: FloatArray,
    idx: NDArray[np.int64],
    alternative: str,
    studentisation: str,
    hac_lags: int | None,
) -> FloatArray:
    out = np.empty((idx.shape[0], centred.shape[1]))
    for b in range(idx.shape[0]):
        out[b] = _score(_t_stats(centred[idx[b]], studentisation, hac_lags), alternative)
    return out


def romano_wolf(
    returns: ArrayLike,
    alpha: float = 0.05,
    n_boot: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int = 0,
    block_method: BlockMethod = "stationary",
    stepdown: bool = True,
    alternative: Alternative = "two-sided",
    studentisation: Studentisation = "iid",
    hac_lags: int | None = None,
) -> RomanoWolfResult:
    """Max-t multiple-testing bootstrap for the means of K return series (H0: every mean is zero).

    Inputs: returns, a (T, K) array of periodic returns (decimals, at least 20 rows, no NaNs);
    alpha, the familywise level in (0, 1); n_boot replications; block_length (None for
    ceil(T^(1/3))); rng a Generator or integer seed; stepdown False gives the single-step
    max-t test (White's reality check style); alternative "two-sided" (default, kept for
    backwards compatibility), "greater" (mean > 0, signed max-t) or "less"; studentisation
    "iid" or "hac" with hac_lags Newey-West lags (see module docstring). Output:
    RomanoWolfResult. Controls the familywise error rate, which is stricter than FDR control.
    """
    x = as_matrix(returns, "returns", MIN_OBS)
    level = check_unit_interval(alpha, "alpha")
    check_test_options(alternative, "normal")
    if studentisation not in ("iid", "hac"):
        raise StatsInputError(f"studentisation must be 'iid' or 'hac', got {studentisation!r}")
    n, k = x.shape
    length = default_block_length(n) if block_length is None else block_length
    idx = block_bootstrap_indices(n, n_boot, length, rng, block_method)
    t_stats = _t_stats(x, studentisation, hac_lags)
    means = x.mean(axis=0)
    score = _score(t_stats, alternative)
    boot = _bootstrap_scores(x - means, idx, alternative, studentisation, hac_lags)
    unadjusted = (1.0 + (boot >= score).sum(axis=0)) / (n_boot + 1.0)
    order = np.argsort(-score, kind="stable")
    # Max over the hypotheses ranked j..K in every replication, for each rank j.
    tail_max = np.maximum.accumulate(boot[:, order][:, ::-1], axis=1)[:, ::-1]
    if not stepdown:
        tail_max = np.repeat(tail_max[:, :1], k, axis=1)
    ranked = (1.0 + (tail_max >= score[order]).sum(axis=0)) / (n_boot + 1.0)
    ranked = np.minimum(np.maximum.accumulate(ranked), 1.0)
    adjusted = np.empty(k)
    adjusted[order] = ranked
    used_lags = None
    if studentisation == "hac":
        used_lags = newey_west_matrix(x, hac_lags)[2]
    return RomanoWolfResult(
        means=means,
        t_stats=t_stats,
        pvalues_unadjusted=unadjusted,
        pvalues_adjusted=adjusted,
        reject=adjusted <= level,
        alpha=level,
        n_boot=n_boot,
        block_length=length,
        method="romano_wolf" if stepdown else "single_step_max_t",
        n=n,
        alternative=alternative,
        studentisation=studentisation,
        hac_lags=used_lags,
    )


@dataclass(frozen=True)
class PooledMeanBootstrap:
    """Block-bootstrap test of one mean. mean and the CI are per period (decimals).

    t_stat is mean / (sd / sqrt(n)) (iid studentiser). p_value is for the stated alternative.
    The CI is a percentile interval from the resampled means at level ci_level.
    """

    mean: float
    t_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    ci_level: float
    alternative: str
    n: int
    n_boot: int
    block_length: int
    method: str


def pooled_mean_bootstrap(
    returns_1d: ArrayLike,
    block_length: int | None = None,
    n_boot: int = 2000,
    rng: np.random.Generator | int = 0,
    alternative: Alternative = "greater",
    ci_level: float = 0.95,
    block_method: BlockMethod = "stationary",
) -> PooledMeanBootstrap:
    """Block-bootstrap test of H0: mean = 0 for a single return series (for a pooled portfolio).

    Inputs: returns_1d, periodic returns (decimals, at least 20, no NaNs); block_length (None for
    ceil(n^(1/3))); n_boot replications; rng a Generator or integer seed; alternative "greater"
    (default, mean > 0), "less" or "two-sided"; ci_level in (0, 1) for the percentile CI.
    The null distribution comes from the series re-centred to mean zero, studentised by the
    iid standard error in the data and in each replication. p = (1 + count) / (B + 1).
    """
    x = as_vector(returns_1d, "returns_1d", MIN_OBS)
    level = check_unit_interval(ci_level, "ci_level")
    check_test_options(alternative, "normal")
    n = x.size
    length = default_block_length(n) if block_length is None else block_length
    idx = block_bootstrap_indices(n, n_boot, length, rng, block_method)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    if sd <= 0.0:
        raise StatsInputError("returns have zero variance, the t-statistic is undefined")
    t_obs = mean / (sd / math.sqrt(n))
    centred = (x - mean)[idx]
    sd_b = centred.std(axis=1, ddof=1)
    if np.any(sd_b <= 0.0):
        raise StatsInputError("a bootstrap replication had zero variance")
    t_boot = centred.mean(axis=1) / (sd_b / math.sqrt(n))
    score_obs = _score(np.array(t_obs), alternative)
    count = int((_score(t_boot, alternative) >= score_obs).sum())
    means_boot = x[idx].mean(axis=1)
    low, high = np.quantile(means_boot, [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
    return PooledMeanBootstrap(
        mean=mean,
        t_stat=t_obs,
        p_value=(1.0 + count) / (n_boot + 1.0),
        ci_low=float(low),
        ci_high=float(high),
        ci_level=level,
        alternative=alternative,
        n=n,
        n_boot=n_boot,
        block_length=length,
        method=block_method,
    )
