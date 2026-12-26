"""Lower-tail (mirrored test) calibration for a shrunk pool, PREREGISTRATION_v2.md section 7.

The mirrored test is the section 4.2 procedure on the negated pool series. Its max counts are
calibrated like the registered upper-tail ones (strictest over the block-resample, Gaussian AR(1)
and t(4) AR(1) nulls, per look marginal rule from csa.v2.calibration.cutoffs_from_counts) but on
negated null paths. Each path uses the same random stream as the upper-tail calibration,
default_rng([seed, path_index]), and is negated before the looks are counted. This reproduces the
calibration of scripts/power_v2_lower_tail.py.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from csa.errors import StatsInputError
from csa.v2.calibration import (
    ALL_NULLS,
    ROBUST_NULL,
    CalibratedCutoffs,
    _ar1_path,
    _check_looks,
    _check_run,
    _check_series,
    _lag1,
    _look_counts,
    _stationary_indices,
    cutoffs_from_counts,
)
from csa.v2.forward import MIN_NOISE_MONTHS, cutoffs_for_membership

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def _negated_chunk(
    paths: range,
    *,
    series: FloatArray,
    looks: tuple[int, ...],
    n_boot: int,
    block_length: int,
    seed: int,
    null: str,
) -> IntArray:
    """Counts 1 + #{t_boot >= t_obs} of each negated null path, shape (n_paths, n_looks)."""
    centred = series - series.mean()
    vol, phi = float(series.std(ddof=1)), _lag1(series)
    length = max(looks)
    zero = np.zeros(1)
    out = np.empty((len(paths), len(looks)), dtype=np.int64)
    for j, i in enumerate(paths):
        rng = np.random.default_rng([seed, i])
        if null == "block_resample":
            noise = centred[_stationary_indices(series.size, length, block_length, rng)]
        else:
            noise = _ar1_path(rng, length, vol, phi, heavy_tails=null == "ar1_t4")
        flipped = -noise
        for k, n in enumerate(looks):
            out[j, k] = _look_counts(flipped[:n], zero, n_boot, block_length, rng)[0]
    return out


def lower_null_counts(
    series: FloatArray,
    *,
    looks: Sequence[int],
    n_paths: int,
    n_boot: int,
    block_length: int,
    seed: int,
    null: str,
    n_jobs: int = 1,
) -> IntArray:
    """Mirrored-test counts for n_paths negated null paths. Same numbers for any n_jobs."""
    work = partial(
        _negated_chunk,
        series=series,
        looks=tuple(int(m) for m in looks),
        n_boot=n_boot,
        block_length=block_length,
        seed=seed,
        null=null,
    )
    if n_jobs <= 1:
        return work(range(n_paths))
    bounds = np.linspace(0, n_paths, min(n_jobs * 4, n_paths) + 1).astype(int)
    chunks = [range(int(a), int(b)) for a, b in itertools.pairwise(bounds) if b > a]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        parts = list(ex.map(work, chunks))
    return np.concatenate(parts, axis=0)


def calibrate_lower_series(
    noise_months: FloatArray,
    *,
    looks: Sequence[int] = (12, 24, 36),
    alphas: Sequence[float] = (0.01, 0.02, 0.02),
    n_paths: int = 20_000,
    n_boot: int = 10_000,
    block_length: int = 3,
    seed: int = 20261225,
    nulls: Sequence[str] = ALL_NULLS,
    n_jobs: int = 1,
) -> CalibratedCutoffs:
    """Strictest mirrored max count over the nulls, from a pool's balanced noise months.

    Inputs: the pool's v1 balanced monthly returns (decimals) and the registered settings.
    Each null gives its own max count per look; the result is the minimum over nulls. The
    achieved_* fields are the worst rate over the nulls, as in the upper-tail rule.
    """
    x = _check_series(noise_months)
    names = tuple(nulls)
    if not names or len(set(names)) != len(names) or any(n not in ALL_NULLS for n in names):
        raise StatsInputError(f"nulls must be distinct values of {ALL_NULLS}, got {names!r}")
    lk = tuple(int(m) for m in looks)
    _check_looks(lk, alphas)
    _check_run(n_paths, n_boot, block_length)
    counts = {
        n: lower_null_counts(
            x,
            looks=lk,
            n_paths=n_paths,
            n_boot=n_boot,
            block_length=block_length,
            seed=seed,
            null=n,
            n_jobs=n_jobs,
        )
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
    final = tuple(min(o.max_count[k] for o in own.values()) for k in range(len(lk)))
    thr = np.asarray(final)
    rej = {n: c <= thr for n, c in counts.items()}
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
            max(float(r[:, k].mean()) for r in rej.values()) for k in range(len(lk))
        ),
        achieved_any_look=max(float(r.any(axis=1).mean()) for r in rej.values()),
    )


def calibrate_lower_cutoffs(
    noise_panel: pd.DataFrame,
    members: Sequence[str],
    *,
    min_months: int = MIN_NOISE_MONTHS,
    **settings: object,
) -> CalibratedCutoffs:
    """Mirrored-test max counts for a (possibly reduced) pool, from its v1 balanced noise months.

    Same inputs as csa.v2.forward.cutoffs_for_membership: the v1 post-publication panel (months
    by signals, decimals, NaN if missing), the members, and the calibration settings as keyword
    arguments (looks, alphas, n_paths, n_boot, block_length, seed, nulls, n_jobs). Output:
    CalibratedCutoffs whose max_count is the lower-tail rule. Raises StatsInputError if fewer
    than ``min_months`` balanced months remain. Commit the result before the look's data are
    opened.
    """
    return cutoffs_for_membership(
        noise_panel, members, calibrate=calibrate_lower_series, min_months=min_months, **settings
    )
