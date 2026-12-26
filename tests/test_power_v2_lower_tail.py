"""The mirrored test counts equal upper-tail counts of the negated path."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from power_v2_lower_tail import lower_tail_counts

from csa.v2.calibration import null_counts


def test_counts_are_deterministic_and_in_range() -> None:
    """Same seed gives the same counts for any n_jobs, and counts stay in 1..n_boot + 1."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(60) * 0.01
    a = lower_tail_counts(x, n_paths=6, n_boot=200, seed=7, null="ar1_normal", n_jobs=1)
    b = lower_tail_counts(x, n_paths=6, n_boot=200, seed=7, null="ar1_normal", n_jobs=2)
    assert a.shape == (6, 3)
    assert (a == b).all()
    assert a.min() >= 1 and a.max() <= 201


def test_shape_matches_upper_tail_counts() -> None:
    """Output has the same (paths, looks) shape as the upper-tail counts."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal(60) * 0.01
    n_boot = 300
    up = null_counts(x, n_paths=5, n_boot=n_boot, seed=3, null="block_resample")[0]
    low = lower_tail_counts(x, n_paths=5, n_boot=n_boot, seed=3, null="block_resample", n_jobs=1)
    assert up.shape == low.shape


def test_robust_lower_cutoffs_take_the_strictest_null() -> None:
    """The registered max count at each look is the minimum over the per null max counts."""
    from power_v2_lower_tail import robust_lower_cutoffs

    from csa.v2.calibration import cutoffs_from_counts

    rng = np.random.default_rng(5)
    a = rng.integers(1, 1001, size=(4000, 3)).astype(np.int64)
    b = rng.integers(1, 501, size=(4000, 3)).astype(np.int64)
    rule = robust_lower_cutoffs({"ar1_normal": a, "ar1_t4": b}, n_boot=1000)
    own = [
        cutoffs_from_counts(
            c,
            looks=(12, 24, 36),
            alphas=(0.01, 0.02, 0.02),
            n_boot=1000,
            block_length=3,
            seed=20261225,
            null="x",
        ).max_count
        for c in (a, b)
    ]
    assert rule.max_count == tuple(min(o[k] for o in own) for k in range(3))
    assert rule.n_paths == 4000
    assert max(rule.achieved_marginal) <= 0.02 + 1e-9
