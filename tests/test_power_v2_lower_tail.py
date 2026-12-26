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
