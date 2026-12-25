"""Block bootstrap of whole time blocks, and a Romano-Wolf max-t test for many anomalies.

The resampling indices are drawn once per replication and applied to every column (anomaly) at
the same time, so the cross-anomaly correlation and the short-range time dependence inside
blocks are preserved in each resampled panel. Resampling is circular, so every date can start
a block and the sample wraps around at the end.

Block length rule (default): ceil(T ** (1/3)), a common rule of thumb for the mean (9 for
T = 600). For the stationary bootstrap (Politis and Romano 1994) this is the mean block length
and actual lengths are geometric; for the moving bootstrap it is the fixed block length.

Romano-Wolf (2005) stepdown: the family is the means of the K series, tested against zero.
Each statistic is |t_k| with t_k = mean_k / (sd_k / sqrt(T)). The bootstrap distribution is
built on series re-centred to mean zero (the null), and the critical values come from the max
of |t*| over the hypotheses still standing at each step. The studentiser sd_k uses the plain
(iid) standard deviation both in the data and in each replication; block resampling carries
the dependence, so the max-t distribution stays valid, and it keeps the loop cheap.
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
    FloatArray,
    as_matrix,
    check_positive_int,
    check_unit_interval,
    make_rng,
)

BlockMethod = Literal["stationary", "moving"]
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


@dataclass(frozen=True)
class RomanoWolfResult:
    """Romano-Wolf output, one entry per column of the input, in input order.

    means are per period (decimals). t_stats are signed. pvalues_adjusted are familywise
    adjusted two-sided p-values; reject is True where pvalues_adjusted <= alpha.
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


def _bootstrap_abs_t(centred: FloatArray, idx: NDArray[np.int64]) -> FloatArray:
    n = centred.shape[0]
    out = np.empty((idx.shape[0], centred.shape[1]))
    for b in range(idx.shape[0]):
        sample = centred[idx[b]]
        sd = sample.std(axis=0, ddof=1)
        if np.any(sd <= 0.0):
            raise StatsInputError("a bootstrap replication had zero variance in some series")
        out[b] = np.abs(sample.mean(axis=0) / (sd / math.sqrt(n)))
    return out


def romano_wolf(
    returns: ArrayLike,
    alpha: float = 0.05,
    n_boot: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int = 0,
    block_method: BlockMethod = "stationary",
    stepdown: bool = True,
) -> RomanoWolfResult:
    """Max-t multiple-testing bootstrap for the means of K return series (H0: every mean is zero).

    Inputs: returns, a (T, K) array of periodic returns (decimals, at least 20 rows, no NaNs);
    alpha, the familywise level in (0, 1); n_boot replications; block_length (None for
    ceil(T^(1/3))); rng a Generator or integer seed; stepdown False gives the single-step
    max-t test (White's reality check style). Output: RomanoWolfResult. Controls the
    familywise error rate, which is stricter than FDR control.
    """
    x = as_matrix(returns, "returns", MIN_OBS)
    level = check_unit_interval(alpha, "alpha")
    n, k = x.shape
    length = default_block_length(n) if block_length is None else block_length
    idx = block_bootstrap_indices(n, n_boot, length, rng, block_method)
    means = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    if np.any(sd <= 0.0):
        raise StatsInputError("a series has zero variance, the t-statistic is undefined")
    t_stats = means / (sd / math.sqrt(n))
    abs_t = np.abs(t_stats)
    boot = _bootstrap_abs_t(x - means, idx)
    unadjusted = (1.0 + (boot >= abs_t).sum(axis=0)) / (n_boot + 1.0)
    order = np.argsort(-abs_t, kind="stable")
    # Max over the hypotheses ranked j..K in every replication, for each rank j.
    tail_max = np.maximum.accumulate(boot[:, order][:, ::-1], axis=1)[:, ::-1]
    if not stepdown:
        tail_max = np.repeat(tail_max[:, :1], k, axis=1)
    ranked = (1.0 + (tail_max >= abs_t[order]).sum(axis=0)) / (n_boot + 1.0)
    ranked = np.minimum(np.maximum.accumulate(ranked), 1.0)
    adjusted = np.empty(k)
    adjusted[order] = ranked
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
    )
