"""Cluster-robust OLS/WLS that keeps the full covariance, and a month-block bootstrap.

(Post-registration.) b1 is the coefficient on post_sample, b2 on post_publication, and the
publication effect b2 - b1 is a linear contrast whose variance needs the covariance between them.

Conventions, matching ``csa.revision.decay_models.cluster_fit`` (statsmodels CR1):
  * each clustering dimension is scaled by G/(G-1) * (N-1)/(N-k), where k counts the columns
    of the design (slopes, plus the constant when there are no fixed effects); absorbed fixed
    effects are not charged;
  * two-way is V(first) + V(second) - V(intersection), each with its own factor;
  * tests and 95% intervals use Student t with (smallest cluster count - 1) degrees of freedom.

Everything is numpy, so shuffles and simulations can call it many times. Estimates are in the
units of y (decimals per month for returns).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse
from scipy import stats as sps
from scipy.sparse.csgraph import connected_components

from csa.errors import StatsInputError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
LEVEL = 0.95
# Relative tolerance below which an eigenvalue counts as zero.
EIG_TOL = 1e-10


def _codes(groups: ArrayLike, n: int) -> IntArray:
    """Contiguous integer codes, so gaps left by dropped rows cannot create empty groups."""
    arr = np.asarray(groups)
    if arr.shape != (n,):
        raise StatsInputError(f"group codes must have shape ({n},), got {arr.shape}")
    return np.unique(arr, return_inverse=True)[1].astype(np.int64)


def _sums(codes: IntArray, values: FloatArray, size: int) -> FloatArray:
    cols = [
        np.bincount(codes, weights=values[:, j], minlength=size) for j in range(values.shape[1])
    ]
    return np.column_stack(cols)


class Absorber:
    """Exact weighted within transformation for one or two sets of fixed effects.

    Inputs: groups, one or two arrays of group labels (any values, one per row); weights,
    positive row weights or None. With two sets the larger one is demeaned out and the smaller
    one is solved exactly (no iteration), one level fixed in each disconnected block. The
    factorisation is reused by every ``transform`` call.
    """

    def __init__(self, groups: Sequence[ArrayLike], n: int, weights: ArrayLike | None = None):
        if len(groups) > 2:
            raise StatsInputError("at most two sets of fixed effects are supported")
        self.n = n
        self.weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if self.weights.shape != (n,) or not np.all(self.weights > 0):
            raise StatsInputError("weights must be positive, one per row")
        codes = [_codes(g, n) for g in groups]
        codes.sort(key=lambda c: int(c.max()))
        self._small = codes[0] if len(codes) == 2 else None
        self._big = codes[-1] if codes else None
        self._big_weight = (
            np.bincount(self._big, weights=self.weights) if self._big is not None else None
        )
        if self._small is not None:
            self._factorise()

    @property
    def absorbs(self) -> bool:
        """True if any fixed effect is removed."""
        return self._big is not None

    def _factorise(self) -> None:
        small, big = self._small, self._big
        assert small is not None and big is not None and self._big_weight is not None
        n_small, n_big = int(small.max()) + 1, int(big.max()) + 1
        cross = sparse.csr_matrix((self.weights, (small, big)), shape=(n_small, n_big))
        schur = np.diag(np.bincount(small, weights=self.weights)) - np.asarray(
            (cross @ sparse.diags(1.0 / self._big_weight) @ cross.T).todense()
        )
        # One small-set level per connected block is redundant with the big-set effects.
        _, block = connected_components(cross @ cross.T, directed=False)
        grounded = np.unique(block, return_index=True)[1]
        self._free = np.setdiff1d(np.arange(n_small), grounded)
        self._chol = (
            linalg.cho_factor(schur[np.ix_(self._free, self._free)]) if self._free.size else None
        )

    def _demean_big(self, values: FloatArray) -> FloatArray:
        assert self._big is not None and self._big_weight is not None
        size = self._big_weight.size
        means = _sums(self._big, values * self.weights[:, None], size) / self._big_weight[:, None]
        return np.asarray(values - means[self._big])

    def transform(self, values: ArrayLike) -> FloatArray:
        """Residuals of each column of values (n,) or (n, k) on the fixed effects."""
        arr = np.asarray(values, dtype=float)
        x = arr[:, None] if arr.ndim == 1 else arr
        if x.shape[0] != self.n:
            raise StatsInputError(f"values must have {self.n} rows")
        if self._big is None:
            return arr.copy()
        out = self._demean_big(x)
        if self._small is not None and self._chol is not None:
            n_small = int(self._small.max()) + 1
            rhs = _sums(self._small, out * self.weights[:, None], n_small)
            alpha = np.zeros_like(rhs)
            alpha[self._free] = linalg.cho_solve(self._chol, rhs[self._free])
            out = out - self._demean_big(alpha[self._small])
        return out[:, 0] if arr.ndim == 1 else out


@dataclass(frozen=True)
class Estimate:
    """One coefficient or contrast: units of y, two-sided p, 95% interval, t with df."""

    estimate: float
    se: float
    t: float
    p: float
    ci_low: float
    ci_high: float
    df: float


@dataclass(frozen=True)
class ContrastFit:
    """A fitted regression with its full cluster-robust covariance.

    names gives the order of params and cov. psd is False when the (two-way) covariance matrix
    has a negative eigenvalue beyond rounding; nothing is adjusted in that case, and any
    contrast with a negative variance has NaN se, t, p and interval.
    """

    names: tuple[str, ...]
    params: FloatArray
    cov: FloatArray
    df: float
    n_obs: int
    n_clusters: tuple[int, ...]
    min_eig: float
    psd: bool

    def combo(self, weights: Mapping[str, float]) -> Estimate:
        """The linear combination sum(weights[name] * coefficient) with its test and interval."""
        unknown = set(weights) - set(self.names)
        if unknown:
            raise StatsInputError(f"unknown coefficients {sorted(unknown)}")
        c = np.array([weights.get(name, 0.0) for name in self.names])
        value = float(c @ self.params)
        var = float(c @ self.cov @ c)
        se = float(np.sqrt(var)) if var > 0 else float("nan")
        t = value / se
        half = float(sps.t.ppf(0.5 + LEVEL / 2, self.df)) * se
        p = float(2.0 * sps.t.sf(abs(t), self.df))
        return Estimate(value, se, t, p, value - half, value + half, self.df)

    @property
    def b1(self) -> Estimate:
        """Sample-end effect (post_sample)."""
        return self.combo({"post_sample": 1.0})

    @property
    def b2(self) -> Estimate:
        """Post-publication mean minus in-sample mean."""
        return self.combo({"post_publication": 1.0})

    @property
    def b2_minus_b1(self) -> Estimate:
        """Publication effect."""
        return self.combo({"post_publication": 1.0, "post_sample": -1.0})


def _meat(scores: FloatArray, codes: IntArray, n: int, k: int) -> tuple[FloatArray, int]:
    g = int(codes.max()) + 1
    if g < 2:
        raise StatsInputError("need at least two clusters")
    s = _sums(codes, scores, g)
    return s.T @ s * (g / (g - 1) * (n - 1) / (n - k)), g


def fit_ols(
    y: ArrayLike,
    x: ArrayLike,
    names: Sequence[str],
    clusters: Sequence[ArrayLike],
    *,
    fe: Sequence[ArrayLike] = (),
    weights: ArrayLike | None = None,
    absorber: Absorber | None = None,
) -> ContrastFit:
    """OLS (or WLS) of y on the columns of x with one-way or two-way clustered errors.

    Inputs: y (n,); x (n, k), including a constant column if wanted and no fixed effects; names
    of the k columns; clusters, one or two label arrays; fe, up to two label arrays to absorb;
    weights, positive row weights applied to the fixed effects too; absorber, a prebuilt
    Absorber for the same rows and weights (then fe and weights must be left empty).
    """
    yv = np.asarray(y, dtype=float)
    xm = np.asarray(x, dtype=float)
    n, k = yv.size, len(names)
    if xm.shape != (n, k) or n <= k:
        raise StatsInputError(f"x must have shape ({n}, {k}) with more rows than columns")
    if not (np.isfinite(yv).all() and np.isfinite(xm).all()):
        raise StatsInputError("y or x has NaN or infinite values")
    if len(clusters) not in (1, 2):
        raise StatsInputError("give one or two sets of clusters")
    if absorber is None:
        absorber = Absorber(fe, n, weights)
    elif fe or weights is not None:
        raise StatsInputError("pass either an absorber or fe and weights, not both")
    w = absorber.weights
    raw_scale = np.sqrt((xm**2 * w[:, None]).sum(axis=0))
    z = absorber.transform(np.column_stack([xm, yv]))
    xd, yd = z[:, :k], z[:, k]
    xtx = xd.T @ (xd * w[:, None])
    # A column explained by the fixed effects leaves only rounding noise behind.
    scaled = xtx / np.outer(raw_scale, raw_scale) if np.all(raw_scale > 0) else xtx * 0.0
    if np.linalg.eigvalsh(scaled)[0] < EIG_TOL:
        raise StatsInputError(f"regressors {list(names)} are not separately identified")
    bread = np.linalg.inv(xtx)
    beta = bread @ (xd.T @ (yd * w))
    scores = xd * (w * (yd - xd @ beta))[:, None]
    codes = [_codes(c, n) for c in clusters]
    meat, g_first = _meat(scores, codes[0], n, k)
    counts = [g_first]
    if len(codes) == 2:
        second, g_second = _meat(scores, codes[1], n, k)
        pair = _codes(codes[0] * (int(codes[1].max()) + 1) + codes[1], n)
        both, _ = _meat(scores, pair, n, k)
        meat = meat + second - both
        counts.append(g_second)
    cov = bread @ meat @ bread
    cov = (cov + cov.T) / 2
    eig = np.linalg.eigvalsh(cov)
    return ContrastFit(
        names=tuple(names),
        params=beta,
        cov=cov,
        df=float(min(counts) - 1),
        n_obs=n,
        n_clusters=tuple(counts),
        min_eig=float(eig[0]),
        psd=bool(eig[0] >= -EIG_TOL * max(float(eig[-1]), 0.0)),
    )


def fit_contrast(
    y: ArrayLike,
    post_sample: ArrayLike,
    post_publication: ArrayLike,
    clusters: Sequence[ArrayLike],
    *,
    fe: Sequence[ArrayLike] = (),
    extra: Mapping[str, ArrayLike] | None = None,
    weights: ArrayLike | None = None,
    absorber: Absorber | None = None,
) -> ContrastFit:
    """The decay regression: y on post_sample, post_publication and any extra regressors.

    With no fixed effects a constant "const" is added (the in-sample mean, or the mean of the
    omitted group). Other arguments as in ``fit_ols``.
    """
    cols: dict[str, ArrayLike] = {
        "post_sample": post_sample,
        "post_publication": post_publication,
        **(extra or {}),
    }
    no_fe = not fe if absorber is None else not absorber.absorbs
    n = np.asarray(y).size
    if no_fe:
        cols = {"const": np.ones(n), **cols}
    x = np.column_stack([np.asarray(v, dtype=float) for v in cols.values()])
    return fit_ols(y, x, tuple(cols), clusters, fe=fe, weights=weights, absorber=absorber)


def circular_block_indices(
    n_months: int, block: int, n_draws: int, rng: np.random.Generator
) -> IntArray:
    """(n_draws, n_months) month positions from circular blocks of `block` months.

    Each draw joins ceil(n_months / block) blocks with uniform random starts, wrapping past the
    last month to the first, and is cut to n_months.
    """
    if not (0 < block <= n_months) or n_draws < 1:
        raise StatsInputError("need 0 < block <= n_months and at least one draw")
    starts = rng.integers(0, n_months, size=(n_draws, -(-n_months // block)))
    idx = (starts[:, :, None] + np.arange(block)) % n_months
    return np.asarray(idx.reshape(n_draws, -1)[:, :n_months], dtype=np.int64)


def month_multiplicities(indices: IntArray, n_months: int) -> FloatArray:
    """(n_draws, n_months) count of how often each month appears in each draw."""
    return np.stack([np.bincount(row, minlength=n_months) for row in indices]).astype(float)


Effects = Literal["none", "unit", "both"]


@dataclass(frozen=True)
class BootstrapDraws:
    """Coefficients per draw (NaN row if not estimable), in the order of names.

    units_lost counts, per draw, the units with no drawn month (they drop out of that draw).
    """

    names: tuple[str, ...]
    coefs: FloatArray
    units_lost: IntArray


def month_bootstrap(
    y: ArrayLike,
    x: ArrayLike,
    names: Sequence[str],
    month: ArrayLike,
    unit: ArrayLike,
    multiplicity: FloatArray,
    effects: Effects,
) -> BootstrapDraws:
    """Re-estimate a regression when whole months are resampled.

    A month drawn twice has weight two and, with month effects, one month effect, so each draw
    is a weighted regression with the fixed effects re-estimated. Month demeaning does not
    change when a month's rows share one weight, so only per-month sums are needed.

    Inputs: y (n,); x (n, k) without a constant; names of the k columns; month and unit labels
    (sorted month labels must be in calendar order); multiplicity (n_draws, n_months);
    effects "none" (constant added as "const"), "unit" or "both" (unit and month).
    """
    yv = np.asarray(y, dtype=float)
    xm = np.asarray(x, dtype=float).reshape(yv.size, len(names))
    mc, uc = _codes(month, yv.size), _codes(unit, yv.size)
    n_months, n_units = int(mc.max()) + 1, int(uc.max()) + 1
    if multiplicity.ndim != 2 or multiplicity.shape[1] != n_months:
        raise StatsInputError(f"multiplicity must have {n_months} columns")
    if effects not in ("none", "unit", "both"):
        raise StatsInputError(f"unknown effects {effects!r}")
    cols = tuple(names)
    if effects == "none":
        cols = ("const", *cols)
        xm = np.column_stack([np.ones(yv.size), xm])
    z = np.column_stack([xm, yv])
    if effects == "both":
        z = Absorber([mc], yv.size).transform(z)
    p = z.shape[1]
    k = p - 1
    month_cross = np.zeros((n_months, p, p))
    np.add.at(month_cross, mc, z[:, :, None] * z[:, None, :])
    cell_sum = np.zeros((n_units, n_months, p))
    np.add.at(cell_sum, (uc, mc), z)
    count = np.zeros((n_units, n_months))
    np.add.at(count, (uc, mc), 1.0)

    totals = np.tensordot(multiplicity, month_cross, axes=1)
    unit_obs = multiplicity @ count.T
    coefs = np.full((len(multiplicity), k), np.nan)
    rhs = (
        None
        if effects == "none"
        else np.tensordot(multiplicity, cell_sum, axes=([1], [1]))  # draws x units x p
    )
    month_size = count.sum(axis=0)
    for d, w in enumerate(multiplicity):
        cross = totals[d]
        if rhs is not None:
            have = unit_obs[d] > 0
            r = rhs[d][have]
            if effects == "unit":
                cross = cross - r.T @ (r / unit_obs[d][have, None])
            else:
                c = count[have]
                schur = np.diag(unit_obs[d][have]) - (c * (w / month_size)) @ c.T
                cross = cross - r.T @ (linalg.pinvh(schur) @ r)
        coefs[d] = _solve_identified(cross, totals[d], k)
    return BootstrapDraws(cols, coefs, (unit_obs == 0).sum(axis=1).astype(np.int64))


def _solve_identified(cross: FloatArray, raw: FloatArray, k: int) -> FloatArray:
    """Coefficients from a (k+1) cross-product matrix, or NaN if not identified."""
    scale = np.sqrt(np.diag(raw)[:k])
    if not np.all(scale > 0):
        return np.full(k, np.nan)
    a = cross[:k, :k]
    if np.linalg.eigvalsh(a / np.outer(scale, scale))[0] < EIG_TOL:
        return np.full(k, np.nan)
    return np.asarray(np.linalg.solve(a, cross[:k, k]), dtype=float)
