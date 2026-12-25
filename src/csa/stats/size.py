"""Empirical size of the Newey-West t-test of a mean at small T, by simulation.

Draws iid standard normal series (the null is true, no autocorrelation), computes the
Newey-West t-statistic of each mean and reports how often the test rejects at the nominal
level, for a normal and a Student-t (T - 1 df) reference. A well-behaved test rejects at about
the nominal rate. Used to decide which reference distribution to register at small T.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from csa.stats._checks import (
    Alternative,
    check_positive_int,
    check_test_options,
    check_unit_interval,
    p_values_from_t,
)
from csa.stats.newey_west import newey_west_matrix


@dataclass(frozen=True)
class SizeResult:
    """Rejection rate under a true null for one sample size and reference distribution.

    size is the share of simulations rejecting at `level`; size_se its Monte Carlo standard error.
    """

    n: int
    lags: int
    distribution: str
    alternative: str
    level: float
    n_sims: int
    size: float
    size_se: float


def nw_size_study(
    sample_sizes: tuple[int, ...] = (24, 60, 120),
    n_sims: int = 20_000,
    lags: int | None = None,
    level: float = 0.05,
    alternative: Alternative = "two-sided",
    seed: int = 0,
) -> tuple[SizeResult, ...]:
    """Empirical size of the Newey-West t-test of a mean under iid normal nulls.

    Inputs: sample_sizes (each at least 8); n_sims simulated series per size; lags (None for the
    default rule floor(4 (T/100)^(2/9)), which is 2 at T=24); nominal level in (0, 1);
    alternative; an integer seed. Output: one SizeResult per sample size and distribution
    (normal first, then t with T - 1 df).
    """
    n_sims = check_positive_int(n_sims, "n_sims")
    lvl = check_unit_interval(level, "level")
    check_test_options(alternative, "normal")
    rng = np.random.default_rng(seed)
    out: list[SizeResult] = []
    for n in sample_sizes:
        x = rng.standard_normal((check_positive_int(n, "sample size", 8), n_sims))
        means, ses, used = newey_west_matrix(x, lags)
        for dist in ("normal", "t"):
            p = p_values_from_t(means / ses, alternative, dist, n - 1)
            size = float(np.mean(p <= lvl))
            se = math.sqrt(size * (1.0 - size) / n_sims)
            out.append(SizeResult(n, used, dist, alternative, lvl, n_sims, size, se))
    return tuple(out)
