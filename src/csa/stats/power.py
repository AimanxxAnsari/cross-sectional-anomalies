"""Power and error rates of the whole multiple-testing procedure, by simulation.

Each simulation draws T months of returns for K anomalies. The first n_true anomalies have a
real mean (set through an annualised Sharpe ratio); the rest have mean zero. Returns share one
common factor so every pair of anomalies has correlation rho (equicorrelated, 0 <= rho < 1).
For the p-value procedures (bh, by, holm, bonferroni) each anomaly gets a Newey-West t-statistic
for its mean and a p-value for the chosen alternative ('two-sided', 'greater' for mean > 0, or
'less') against a normal (default) or Student-t reference with T - 1 degrees of freedom, so the
run can use exactly the registered test. The romano_wolf procedure runs the block bootstrap
test on the whole panel with the same alternative. Then the procedure decides which
anomalies to reject, and the result is scored against the truth.

Units: monthly returns in decimals, Sharpe annualised with periods_per_year. A true anomaly
with annualised Sharpe S has monthly mean S * monthly_vol / sqrt(periods_per_year).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from csa.errors import StatsInputError
from csa.stats._checks import (
    Alternative,
    Distribution,
    check_periods_per_year,
    check_positive_int,
    check_test_options,
    check_unit_interval,
    make_rng,
    p_values_from_t,
)
from csa.stats.bootstrap import romano_wolf
from csa.stats.fdr import adjust_pvalues
from csa.stats.newey_west import newey_west_matrix

logger = logging.getLogger(__name__)

Procedure = Literal["bh", "by", "holm", "bonferroni", "romano_wolf"]
PROCEDURES = ("bh", "by", "holm", "bonferroni", "romano_wolf")


@dataclass(frozen=True)
class PowerResult:
    """Simulation summary.

    detection_rate: mean over simulations of (true anomalies rejected / n_true), NaN if n_true is 0.
    realised_fdr: mean over simulations of the false discovery proportion
      FDP = false rejections / total rejections, with FDP defined as 0 when nothing is rejected.
    fwer: share of simulations with at least one false rejection (separate from the FDR).
    alternative and distribution record the test that produced the p-values.
    *_se are Monte Carlo standard errors of the means over n_sims simulations.
    """

    procedure: str
    q: float
    n_months: int
    n_anomalies: int
    n_true: int
    annual_sharpe: float
    correlation: float
    n_sims: int
    detection_rate: float
    detection_rate_se: float
    realised_fdr: float
    realised_fdr_se: float
    fwer: float
    alternative: str
    distribution: str


def _simulate_panel(
    rng: np.random.Generator,
    n_months: int,
    n_anomalies: int,
    means: np.ndarray,
    correlation: float,
    vol: float,
) -> np.ndarray:
    common = rng.standard_normal((n_months, 1))
    idio = rng.standard_normal((n_months, n_anomalies))
    unit = math.sqrt(correlation) * common + math.sqrt(1.0 - correlation) * idio
    return np.asarray(unit * vol + means)


def _reject(
    panel: np.ndarray,
    procedure: str,
    q: float,
    lags: int | None,
    n_boot: int,
    rng: np.random.Generator,
    alternative: str,
    distribution: str,
) -> np.ndarray:
    if procedure == "romano_wolf":
        return romano_wolf(
            panel,
            alpha=q,
            n_boot=n_boot,
            rng=rng,
            alternative=alternative,  # type: ignore[arg-type]
        ).reject
    means, ses, _ = newey_west_matrix(panel, lags)
    t = means / ses
    p = p_values_from_t(t, alternative, distribution, panel.shape[0] - 1)
    return adjust_pvalues(p, q, procedure).reject  # type: ignore[arg-type]


def simulate_power(
    n_months: int,
    n_anomalies: int,
    n_true: int,
    annual_sharpe: float,
    correlation: float,
    procedure: Procedure = "bh",
    q: float = 0.05,
    n_sims: int = 200,
    seed: int = 0,
    periods_per_year: float = 12.0,
    monthly_vol: float = 0.05,
    lags: int | None = None,
    n_boot: int = 300,
    alternative: Alternative = "two-sided",
    distribution: Distribution = "normal",
) -> PowerResult:
    """Run the multiple-testing procedure on simulated anomaly panels and score it.

    Inputs: panel size (n_months, n_anomalies), n_true real anomalies with annualised Sharpe
    annual_sharpe, cross-anomaly correlation in [0, 1), procedure and level q, n_sims
    simulations, an integer seed (the whole run is deterministic), periods_per_year,
    monthly_vol (monthly return volatility, decimal), Newey-West lags (None for the default
    rule) n_boot (only used by romano_wolf), and alternative and distribution for the test (defaults
    two-sided, normal; pass 'greater' to match a one-sided registration; romano_wolf ignores
    distribution). Output: a PowerResult.
    """
    check_periods_per_year(periods_per_year)
    check_test_options(alternative, distribution)
    n_months = check_positive_int(n_months, "n_months", 24)
    n_anomalies = check_positive_int(n_anomalies, "n_anomalies")
    n_sims = check_positive_int(n_sims, "n_sims")
    level = check_unit_interval(q, "q")
    if not 0 <= n_true <= n_anomalies:
        raise StatsInputError(f"n_true must be between 0 and n_anomalies, got {n_true}")
    if not 0.0 <= correlation < 1.0:
        raise StatsInputError(f"correlation must be in [0, 1), got {correlation}")
    if monthly_vol <= 0.0 or procedure not in PROCEDURES:
        raise StatsInputError(f"bad monthly_vol {monthly_vol} or procedure {procedure!r}")
    rng = make_rng(seed)
    means = np.zeros(n_anomalies)
    means[:n_true] = annual_sharpe * monthly_vol / math.sqrt(periods_per_year)
    detect, fdp, any_false = np.full(n_sims, np.nan), np.zeros(n_sims), np.zeros(n_sims)
    for i in range(n_sims):
        panel = _simulate_panel(rng, n_months, n_anomalies, means, correlation, monthly_vol)
        rej = _reject(panel, procedure, level, lags, n_boot, rng, alternative, distribution)
        false_pos = int(rej[n_true:].sum())
        if n_true:
            detect[i] = rej[:n_true].mean()
        fdp[i] = false_pos / max(1, int(rej.sum()))
        any_false[i] = false_pos > 0
    logger.info("power simulation %s done: %d sims", procedure, n_sims)
    det_mean = float(np.mean(detect)) if n_true else math.nan
    det_se = (
        float(np.std(detect, ddof=1) / math.sqrt(n_sims)) if n_true and n_sims > 1 else math.nan
    )
    fdp_se = float(np.std(fdp, ddof=1) / math.sqrt(n_sims)) if n_sims > 1 else math.nan
    return PowerResult(
        procedure,
        level,
        n_months,
        n_anomalies,
        n_true,
        float(annual_sharpe),
        float(correlation),
        n_sims,
        det_mean,
        det_se,
        float(fdp.mean()),
        fdp_se,
        float(any_false.mean()),
        alternative,
        distribution,
    )
