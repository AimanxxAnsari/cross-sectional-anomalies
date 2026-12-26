"""Calibrated rejection rule for the v2 forward test F1 (and F1w), on the bootstrap's own grid.

The registered test is csa.stats.pooled_mean_bootstrap with studentise="hac" (one-sided, mean
block 3, 10,000 draws). Its p-value is (1 + count) / (B + 1), with count the number of
bootstrap t-statistics at or above the observed one. Rounded p-value cutoffs are ambiguous on
that grid, so the rule is written on the integer c = 1 + count instead: reject at look k if and
only if c <= max_count[k]. max_count[k] is the largest integer such that the share of null
paths with c <= max_count[k] does not exceed alphas[k].

Null paths (length max(looks) months, each look uses the first n months):
  * "block_resample": the pool's own balanced monthly returns, demeaned, resampled with the
    stationary block bootstrap (mean block length block_length). This keeps fat tails,
    volatility clustering and the real autocorrelation, which a Gaussian AR(1) does not.
  * "ar1_normal": Gaussian AR(1) with the series' volatility and lag-1 autocorrelation.
  * "ar1_t4": AR(1) with Student t(4) innovations, rescaled to unit variance (a fat-tailed
    comparison, used for size checks only).

Every path has its own random stream, default_rng([seed, path_index]), so results do not depend
on the number of worker processes.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import ArrayLike, NDArray

from csa.errors import StatsInputError
from csa.stats import block_bootstrap_indices, newey_west_matrix

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

PERIODS = 12
MIN_SERIES = 36
NULLS = ("block_resample", "ar1_normal")
ALL_NULLS = (*NULLS, "ar1_t4")
T_DF = 4.0
# Guards floor(alpha * n) against float noise such as 0.02 * 10_000 = 200.00000000000003.
_FLOOR_EPS = 1e-9


@dataclass(frozen=True)
class NullCutoffs:
    """One null's own calibration inside a robust rule.

    max_count and own_achieved_* are for the rule calibrated on this null alone.
    robust_achieved_* are the rates of the final (minimum) rule on this null's paths.
    """

    null: str
    max_count: tuple[int, ...]
    own_achieved_marginal: tuple[float, ...]
    own_achieved_any_look: float
    robust_achieved_marginal: tuple[float, ...]
    robust_achieved_any_look: float


@dataclass(frozen=True)
class CalibratedCutoffs:
    """Registered rejection rule: reject at look k iff 1 + #{t_boot >= t_obs} <= max_count[k].

    looks are the months at each look, alphas the target marginal null rejection per look.
    achieved_marginal and achieved_any_look are the null rejection rates of this rule on the
    paths it was calibrated on (in sample). per_null is empty for a single-null rule and, for a
    robust rule, holds each null's own max_count and rates (see calibrate_robust_cutoffs).
    """

    looks: tuple[int, ...]
    alphas: tuple[float, ...]
    max_count: tuple[int, ...]
    n_boot: int
    n_paths: int
    block_length: int
    seed: int
    null: str
    achieved_marginal: tuple[float, ...]
    achieved_any_look: float
    per_null: tuple[NullCutoffs, ...] = ()


def _check_series(noise_months: ArrayLike) -> FloatArray:
    x = np.asarray(noise_months, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise StatsInputError("noise_months must be a non-empty 1-D array")
    if not np.isfinite(x).all():
        raise StatsInputError("noise_months must be finite")
    if x.size < MIN_SERIES:
        raise StatsInputError(f"noise_months needs at least {MIN_SERIES} months, got {x.size}")
    if float(x.std(ddof=1)) <= 0.0:
        raise StatsInputError("noise_months has zero variance")
    return x


def _check_looks(looks: Sequence[int], alphas: Sequence[float] | None = None) -> None:
    if len(looks) == 0:
        raise StatsInputError("looks must not be empty")
    if any(isinstance(m, bool) or not isinstance(m, int | np.integer) for m in looks):
        raise StatsInputError("looks must be integers")
    if looks[0] < 12 or any(b <= a for a, b in itertools.pairwise(looks)):
        raise StatsInputError(f"looks must be increasing and start at 12 or more, got {looks}")
    if alphas is not None:
        if len(alphas) != len(looks):
            raise StatsInputError("one alpha per look is needed")
        if any(not (0.0 < a < 1.0) for a in alphas):
            raise StatsInputError(f"alphas must lie in (0, 1), got {alphas}")


def _check_run(n_paths: int, n_boot: int, block_length: int) -> None:
    for name, v in (("n_paths", n_paths), ("n_boot", n_boot), ("block_length", block_length)):
        if isinstance(v, bool) or not isinstance(v, int | np.integer) or v < 1:
            raise StatsInputError(f"{name} must be a positive integer, got {v!r}")


def _stationary_indices(
    n_source: int, length: int, mean_block: int, rng: np.random.Generator
) -> IntArray:
    """One stationary-bootstrap index path of `length` over a circular source of n_source."""
    steps = np.arange(length)
    starts = rng.integers(0, n_source, size=length)
    restart = rng.random(length) < 1.0 / mean_block
    restart[0] = True
    last = np.maximum.accumulate(np.where(restart, steps, 0))
    out: IntArray = ((starts[last] + steps - last) % n_source).astype(np.int64)
    return out


def _ar1_path(
    rng: np.random.Generator, length: int, vol: float, phi: float, heavy_tails: bool
) -> FloatArray:
    """Zero-mean AR(1) with marginal volatility vol and a stationary start."""
    if heavy_tails:
        scale = math.sqrt((T_DF - 2.0) / T_DF)
        draw = rng.standard_t(T_DF, size=length + 1) * scale
    else:
        draw = rng.standard_normal(length + 1)
    shocks = draw[1:] * vol * math.sqrt(1.0 - phi * phi)
    x = np.empty(length)
    x[0] = draw[0] * vol
    for t in range(1, length):
        x[t] = phi * x[t - 1] + shocks[t]
    return x


def _lag1(x: FloatArray) -> float:
    c = x - x.mean()
    return float((c[1:] * c[:-1]).sum() / (c * c).sum())


def _look_counts(
    x: FloatArray, shifts: FloatArray, n_boot: int, block_length: int, rng: np.random.Generator
) -> IntArray:
    """1 + #{t_boot >= t_obs} for each shift of the mean, one look (series x of n months).

    The bootstrap null (x re-centred, stationary blocks, Newey-West studentised in every
    replication) does not depend on the mean, so one draw serves every shift. Same stream and
    same arithmetic as csa.stats.pooled_mean_bootstrap(..., studentise="hac").
    """
    n = x.size
    _, se_obs, _ = newey_west_matrix(x[:, None])
    idx = block_bootstrap_indices(n, n_boot, block_length, rng, "stationary")
    centred = (x - x.mean())[idx]
    means, ses, _ = newey_west_matrix(centred.T)
    t_boot = np.sort(means / ses)
    t_obs = (x.mean() + shifts) / se_obs[0]
    above = n_boot - np.searchsorted(t_boot, t_obs, side="left")
    out: IntArray = (1 + above).astype(np.int64)
    return out


def _chunk_counts(
    paths: range,
    *,
    series: FloatArray,
    looks: tuple[int, ...],
    shifts: FloatArray,
    n_boot: int,
    block_length: int,
    seed: int,
    null: str,
) -> IntArray:
    centred = series - series.mean()
    vol, phi = float(series.std(ddof=1)), _lag1(series)
    length = max(looks)
    out = np.empty((len(shifts), len(paths), len(looks)), dtype=np.int64)
    for j, i in enumerate(paths):
        rng = np.random.default_rng([seed, i])
        if null == "block_resample":
            noise = centred[_stationary_indices(series.size, length, block_length, rng)]
        else:
            noise = _ar1_path(rng, length, vol, phi, heavy_tails=null == "ar1_t4")
        for k, n in enumerate(looks):
            out[:, j, k] = _look_counts(noise[:n], shifts, n_boot, block_length, rng)
    return out


def null_counts(
    noise_months: ArrayLike,
    *,
    looks: Sequence[int] = (12, 24, 36),
    n_paths: int = 20_000,
    n_boot: int = 10_000,
    block_length: int = 3,
    seed: int = 20261225,
    null: str = "block_resample",
    sharpes: Sequence[float] = (0.0,),
    n_jobs: int = 1,
) -> IntArray:
    """Exceedance counts 1 + #{t_boot >= t_obs}, shape (n_sharpes, n_paths, n_looks).

    Each path is drawn from the chosen null (see the module docstring) and a constant mean is
    added for each annual Sharpe in sharpes: shift = sharpe * sd(noise_months) / sqrt(12), so
    sharpes=(0.0,) is the null. All Sharpe levels share the paths and bootstrap draws, so counts
    fall as the Sharpe rises. Inputs: noise_months, a pool's balanced monthly returns (decimals,
    at least 36). n_jobs > 1 uses worker processes and gives identical numbers.
    """
    x = _check_series(noise_months)
    lk = tuple(int(m) for m in looks)
    _check_looks(lk)
    _check_run(n_paths, n_boot, block_length)
    if null not in ALL_NULLS:
        raise StatsInputError(f"null must be one of {ALL_NULLS}, got {null!r}")
    if not all(math.isfinite(s) for s in sharpes) or len(sharpes) == 0:
        raise StatsInputError("sharpes must be finite and non-empty")
    shifts = np.asarray(sharpes, dtype=float) * float(x.std(ddof=1)) / math.sqrt(PERIODS)
    work = partial(
        _chunk_counts,
        series=x,
        looks=lk,
        shifts=shifts,
        n_boot=n_boot,
        block_length=block_length,
        seed=seed,
        null=null,
    )
    jobs = max(1, int(n_jobs))
    if jobs == 1:
        return work(range(n_paths))
    bounds = np.linspace(0, n_paths, min(jobs * 4, n_paths) + 1).astype(int)
    chunks = [range(int(a), int(b)) for a, b in itertools.pairwise(bounds) if b > a]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        parts = list(pool.map(work, chunks))
    return np.concatenate(parts, axis=1)


def _max_count(counts: IntArray, alpha: float) -> int:
    """Largest m with #{counts <= m} / N <= alpha (0 if even count 1 is too common)."""
    n = counts.size
    allowed = math.floor(alpha * n + _FLOOR_EPS)
    if allowed >= n:
        return int(counts.max())
    return int(np.sort(counts)[allowed]) - 1


def cutoffs_from_counts(
    counts: IntArray,
    *,
    looks: Sequence[int],
    alphas: Sequence[float],
    n_boot: int,
    block_length: int,
    seed: int,
    null: str,
) -> CalibratedCutoffs:
    """Registered max_count per look from null counts of shape (n_paths, n_looks)."""
    lk = tuple(int(m) for m in looks)
    _check_looks(lk, alphas)
    if counts.ndim != 2 or counts.shape[1] != len(lk) or counts.shape[0] < 1:
        raise StatsInputError("counts must have shape (n_paths, n_looks)")
    if (counts < 1).any():
        raise StatsInputError("counts are 1 + a non-negative count, so at least 1")
    m = tuple(_max_count(counts[:, k], float(a)) for k, a in enumerate(alphas))
    rej = counts <= np.asarray(m)
    return CalibratedCutoffs(
        looks=lk,
        alphas=tuple(float(a) for a in alphas),
        max_count=m,
        n_boot=n_boot,
        n_paths=int(counts.shape[0]),
        block_length=block_length,
        seed=seed,
        null=null,
        achieved_marginal=tuple(float(v) for v in rej.mean(axis=0)),
        achieved_any_look=float(rej.any(axis=1).mean()),
    )


def calibrate_cutoffs(
    noise_months: np.ndarray,
    *,
    looks: Sequence[int] = (12, 24, 36),
    alphas: Sequence[float] = (0.01, 0.02, 0.02),
    n_paths: int = 20_000,
    n_boot: int = 10_000,
    block_length: int = 3,
    seed: int = 20261225,
    null: str = "block_resample",
) -> CalibratedCutoffs:
    """Calibrate max_count per look so each look rejects a true null at most alphas[k] of the time.

    noise_months: a pool's monthly returns from balanced v1 months (decimals, finite, at least
    36). null is "block_resample" (demeaned months, stationary block resampling) or "ar1_normal".
    The bootstrap is the registered one (HAC studentised, one-sided). Raises StatsInputError on
    bad input.
    """
    if null not in NULLS:
        raise StatsInputError(f"null must be one of {NULLS}, got {null!r}")
    _check_looks(tuple(looks), alphas)
    counts = null_counts(
        noise_months,
        looks=looks,
        n_paths=n_paths,
        n_boot=n_boot,
        block_length=block_length,
        seed=seed,
        null=null,
    )[0]
    return cutoffs_from_counts(
        counts,
        looks=looks,
        alphas=alphas,
        n_boot=n_boot,
        block_length=block_length,
        seed=seed,
        null=null,
    )


ROBUST_NULL = "robust_min(block_resample,ar1_normal,ar1_t4)"


def calibrate_robust_cutoffs(
    noise_months: np.ndarray,
    *,
    looks: Sequence[int] = (12, 24, 36),
    alphas: Sequence[float] = (0.01, 0.02, 0.02),
    n_paths: int = 20_000,
    n_boot: int = 10_000,
    block_length: int = 3,
    seed: int = 20261225,
    nulls: Sequence[str] = ("block_resample", "ar1_normal", "ar1_t4"),
    n_jobs: int = 1,
) -> CalibratedCutoffs:
    """Strictest rule across several nulls: max_count[k] is the minimum over the nulls.

    Each null is calibrated on its own paths (same seed, per-path streams default_rng([seed, i]))
    to give its own max_count with marginal rate at most alphas[k]. The registered max_count is
    the smallest of them at each look, so under every listed null each look rejects at most
    alphas[k] of the time (in sample), and the rule never rejects where any single-null rule
    would not. null is set to ROBUST_NULL when the nulls are the three standard ones, else to
    "robust_min(" + names + ")". achieved_* are the rates of the final rule averaged by taking
    the worst (largest) over the nulls; per_null has the detail.
    """
    names = tuple(nulls)
    if not names or len(set(names)) != len(names) or any(n not in ALL_NULLS for n in names):
        raise StatsInputError(f"nulls must be distinct values of {ALL_NULLS}, got {names!r}")
    lk = tuple(int(m) for m in looks)
    _check_looks(lk, alphas)
    counts = {
        n: null_counts(
            noise_months,
            looks=lk,
            n_paths=n_paths,
            n_boot=n_boot,
            block_length=block_length,
            seed=seed,
            null=n,
            n_jobs=n_jobs,
        )[0]
        for n in names
    }
    own = {
        n: cutoffs_from_counts(
            c,
            looks=lk,
            alphas=alphas,
            n_boot=n_boot,
            block_length=block_length,
            seed=seed,
            null=n,
        )
        for n, c in counts.items()
    }
    final = tuple(min(own[n].max_count[k] for n in names) for k in range(len(lk)))
    thr = np.asarray(final)
    detail = []
    for n in names:
        rej = counts[n] <= thr
        detail.append(
            NullCutoffs(
                null=n,
                max_count=own[n].max_count,
                own_achieved_marginal=own[n].achieved_marginal,
                own_achieved_any_look=own[n].achieved_any_look,
                robust_achieved_marginal=tuple(float(v) for v in rej.mean(axis=0)),
                robust_achieved_any_look=float(rej.any(axis=1).mean()),
            )
        )
    label = ROBUST_NULL if names == ALL_NULLS else f"robust_min({','.join(names)})"
    return CalibratedCutoffs(
        looks=lk,
        alphas=tuple(float(a) for a in alphas),
        max_count=final,
        n_boot=n_boot,
        n_paths=n_paths,
        block_length=block_length,
        seed=seed,
        null=label,
        achieved_marginal=tuple(
            max(d.robust_achieved_marginal[k] for d in detail) for k in range(len(lk))
        ),
        achieved_any_look=max(d.robust_achieved_any_look for d in detail),
        per_null=tuple(detail),
    )


def look_rejects(count_plus_one: int, look_index: int, cutoffs: CalibratedCutoffs) -> bool:
    """True iff count_plus_one (1 + #{t_boot >= t_obs}) is at most max_count at that look."""
    if isinstance(count_plus_one, bool) or count_plus_one < 1:
        raise StatsInputError(f"count_plus_one must be an integer >= 1, got {count_plus_one!r}")
    if not 0 <= look_index < len(cutoffs.looks):
        raise StatsInputError(f"look_index {look_index} is outside 0..{len(cutoffs.looks) - 1}")
    return int(count_plus_one) <= cutoffs.max_count[look_index]
