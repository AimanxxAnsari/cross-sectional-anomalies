"""Power of the primary two-way test against a fall at publication (post-registration, task A9).

Residuals of the primary model are moved in circular blocks of whole months, a known b2 - b1 is
added and the primary test is rerun. Effects are "falls": a fall of delta means b2 - b1 = -delta.
b1 and the fixed effects drop out of the test, so they are not added back. Units are those of the
residuals (monthly decimals here).

Two ways of moving residuals over an unbalanced panel:
  * fixed design: rows, windows and fixed effects stay where they are. Each cell takes the same
    predictor's residual from the month its block points to. If the predictor has no residual
    there, it takes the month from the next backup set of blocks that has one. Backups are
    shared, so predictors missing the same month tend to borrow from the same one.
  * rows design: whole months are resampled with their rows, windows attached.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.revision.contrast import LEVEL, Absorber, circular_block_indices, fit_contrast
from csa.stats import newey_west_matrix
from csa.stats.newey_west import MIN_OBS

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
MAX_BACKUPS = 2000


@dataclass(frozen=True)
class Design:
    """The primary model's rows: codes a (predictor) and m (month, in calendar order), dummies."""

    a: IntArray
    m: IntArray
    post_sample: FloatArray
    post_pub: FloatArray

    @property
    def shape(self) -> tuple[int, int]:
        """(predictors, months)."""
        return int(self.a.max()) + 1, int(self.m.max()) + 1


@dataclass(frozen=True)
class PrimaryFit:
    """Primary-model estimates on the real rows: b2 - b1, its se, residuals and test df."""

    contrast: float
    se: float
    df: float
    residual: FloatArray


def primary_fit(y: FloatArray, design: Design) -> PrimaryFit:
    """Two-way fixed effects, two-way clustering, through the frozen contrast code."""
    absorber = Absorber([design.a, design.m], y.size)
    fit = fit_contrast(
        y, design.post_sample, design.post_pub, [design.m, design.a], absorber=absorber
    )
    x = np.column_stack([design.post_sample, design.post_pub])
    z = absorber.transform(np.column_stack([y, x]))
    effect = fit.b2_minus_b1
    return PrimaryFit(effect.estimate, effect.se, effect.df, z[:, 0] - z[:, 1:] @ fit.params)


def fixed_design_sources(
    observed: BoolArray, first: IntArray, block: int, rng: np.random.Generator
) -> tuple[IntArray, BoolArray]:
    """Source month for every observed cell of an (N, T) grid.

    Inputs: observed cells; first, the T source months of the main block draw; block length for
    the backup draws; rng for the backups. Output: (N, T) source months (only meaningful on
    observed cells) and the cells that needed a backup.
    """
    n, t = observed.shape
    source = np.broadcast_to(first, (n, t)).copy()
    missing = observed & ~observed[:, first]
    backup_used = missing.copy()
    for _ in range(MAX_BACKUPS):
        if not missing.any():
            return source, backup_used
        cand = circular_block_indices(t, block, 1, rng)[0]
        take = missing & observed[:, cand]
        source[take] = np.broadcast_to(cand, (n, t))[take]
        missing &= ~take
    raise StatsInputError("could not fill every cell; a predictor has too few months")


def rows_for_months(m: IntArray, months: IntArray) -> tuple[IntArray, IntArray]:
    """(row positions, draw-position month codes) when whole months are picked with repeats.

    A month picked twice appears as two months with identical rows, which gives the same
    coefficients as one month with weight two.
    """
    order = np.argsort(m, kind="stable")
    edges = np.concatenate([[0], np.cumsum(np.bincount(m))])
    parts = [order[edges[s] : edges[s + 1]] for s in months]
    label = np.repeat(np.arange(len(months)), [len(p) for p in parts])
    return np.concatenate(parts), label.astype(np.int64)


def spread_fits(
    residual: FloatArray, design: Design, unit_effects: list[FloatArray]
) -> tuple[FloatArray, FloatArray]:
    """(b2 - b1, se) of the primary test on residual, once per set of predictor effects.

    Each entry of unit_effects is one extra post-publication effect per predictor (all zeros for
    a common effect). The common part of the effect is added afterwards, because it shifts the
    estimate one for one and leaves the standard error unchanged.
    """
    absorber = Absorber([design.a, design.m], residual.size)
    est, se = np.empty(len(unit_effects)), np.empty(len(unit_effects))
    for k, eta in enumerate(unit_effects):
        fit = fit_contrast(
            residual + eta[design.a] * design.post_pub,
            design.post_sample,
            design.post_pub,
            [design.m, design.a],
            absorber=absorber,
        )
        est[k], se[k] = fit.b2_minus_b1.estimate, fit.b2_minus_b1.se
    return est, se


def decisions(
    est: FloatArray, se: FloatArray, df: float, fall: float, benchmarks: dict[str, float]
) -> dict[str, BoolArray]:
    """Per-draw outcomes of the primary test when the true fall is added to the noise estimate.

    reject: two-sided 5% test of b2 - b1 = 0; reject_fall: rejected with a negative estimate.
    For each benchmark fall: excludes_<name> if the 95% interval lies above minus the
    benchmark, and excludes_and_includes_zero_<name>.
    """
    value = est - fall
    half = float(sps.t.ppf(0.5 + LEVEL / 2, df)) * se
    low, high = value - half, value + half
    out = {"reject": (low > 0) | (high < 0), "reject_fall": high < 0}
    zero = (low <= 0) & (high >= 0)
    for name, bench in benchmarks.items():
        out[f"excludes_{name}"] = low > -bench
        out[f"excludes_and_includes_zero_{name}"] = (low > -bench) & zero
    return out


def smallest_detectable(falls: FloatArray, power: FloatArray, target: float = 0.8) -> float:
    """Smallest fall with power >= target, linear between grid points; NaN if never reached."""
    hit = np.flatnonzero(power >= target)
    if hit.size == 0:
        return float("nan")
    k = int(hit[0])
    if k == 0:
        return float(falls[0])
    step = (target - power[k - 1]) / (power[k] - power[k - 1])
    return float(falls[k - 1] + step * (falls[k] - falls[k - 1]))


@dataclass(frozen=True)
class Spread:
    """Per-predictor contrasts, their standard errors and the spread net of sampling error."""

    contrast: FloatArray
    se: FloatArray
    var_contrast: float
    mean_se2: float

    @property
    def tau2(self) -> float:
        """var(d_i) - mean(se_i^2); may be negative."""
        return self.var_contrast - self.mean_se2

    @property
    def tau(self) -> float:
        """Spread used in the simulation: the square root of tau2, or zero."""
        return float(np.sqrt(max(self.tau2, 0.0)))


def signal_spread(fit: PrimaryFit, design: Design, nw_lags: int) -> Spread:
    """Spread of b2 - b1 across predictors, net of sampling error.

    d_i = contrast + mean(u_i over post-publication) - mean(u_i over post-sample), u the primary
    residuals (so month effects are removed). se_i^2 is the sum of the two window means'
    Newey-West variances with nw_lags lags (0 gives the plain variance of a mean).
    tau^2 = var(d_i, ddof 1) - mean(se_i^2). Predictors missing either window are left out.
    """
    d, se = [], []
    for i in range(design.shape[0]):
        mine = design.a == i
        parts = [fit.residual[mine & (flag == 1)] for flag in (design.post_pub, design.post_sample)]
        if min(p.size for p in parts) < max(nw_lags + 1, MIN_OBS):
            continue
        means, errors = zip(
            *(newey_west_matrix(p[:, None], nw_lags)[:2] for p in parts), strict=True
        )
        d.append(fit.contrast + float(means[0][0] - means[1][0]))
        se.append(float(np.hypot(errors[0][0], errors[1][0])))
    dv, sv = np.array(d), np.array(se)
    if dv.size < 2:
        raise StatsInputError("need at least two predictors with both windows")
    return Spread(dv, sv, float(dv.var(ddof=1)), float(np.mean(sv**2)))
