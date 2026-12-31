"""Constrained reassignment of dates between predictors (post-registration, task A6).

A "token" is what a predictor can be handed: a publication lag (publication year minus last
sample year) or a whole (first sample year, last sample year, publication year) set. Token j is
the one predictor j really has, so the real data is the identity assignment. ``valid[i, j]``
says predictor i keeps enough months of real data if it holds token j.

The chain proposes to swap the tokens of two predictors picked at random and counts a refused
swap as a step, so its stationary distribution is uniform over the valid assignments it can
reach. Coefficients are units of the returns passed in (monthly decimals here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from csa.errors import StatsInputError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Kind = Literal["lag", "dates"]
MIN_MONTHS = 12
CHUNK = 1_000_000


@dataclass(frozen=True)
class DatePanel:
    """Returns on a predictor x month grid, with each predictor's real dates.

    y and present are (N, T); y is zero where there is no data. year holds the calendar year of
    each of the T months. start, end, pub are years, one per predictor, in the order of names.
    """

    names: tuple[str, ...]
    month: IntArray
    year: IntArray
    y: FloatArray
    present: BoolArray
    start: IntArray
    end: IntArray
    pub: IntArray

    @property
    def n(self) -> int:
        """Number of predictors."""
        return len(self.names)


def date_panel(rows: pd.DataFrame, meta: pd.DataFrame) -> DatePanel:
    """Grid form of a long panel that still holds every month, pre-start ones included.

    Inputs: rows with anomaly, mo (months since 1970-01) and ret, one row per predictor-month
    (windows2.apply_version(..., "registered") gives this); meta with signalname,
    sample_start_year, sample_end_year and year (publication).
    """
    names = tuple(sorted(rows["anomaly"].unique()))
    a = pd.Index(names).get_indexer(rows["anomaly"])
    mo = rows["mo"].to_numpy(dtype=np.int64)
    month = np.arange(mo.min(), mo.max() + 1, dtype=np.int64)
    m = mo - month[0]
    if len(np.unique(a * len(month) + m)) != len(rows):
        raise StatsInputError("panel has repeated predictor-month rows")
    y = np.zeros((len(names), len(month)))
    present = np.zeros(y.shape, dtype=bool)
    y[a, m] = rows["ret"].to_numpy(dtype=float)
    present[a, m] = True
    if not np.isfinite(y).all():
        raise StatsInputError("returns have NaN or infinite values")
    info = meta.set_index("signalname").loc[list(names)]
    start, end, pub = (
        info[c].to_numpy(dtype=np.int64) for c in ("sample_start_year", "sample_end_year", "year")
    )
    if (start > end).any() or (end > pub).any():
        raise StatsInputError("need start <= end <= publication for every predictor")
    return DatePanel(names, month, 1970 + month // 12, y, present, start, end, pub)


def assigned_dates(panel: DatePanel, kind: Kind, perm: IntArray) -> tuple[IntArray, ...]:
    """(start, end, publication) years per predictor when predictor i holds token perm[i]."""
    if kind == "lag":
        return panel.start, panel.end, panel.end + (panel.pub - panel.end)[perm]
    return panel.start[perm], panel.end[perm], panel.pub[perm]


def window_masks(
    panel: DatePanel, start: IntArray, end: IntArray, pub: IntArray
) -> tuple[BoolArray, BoolArray, BoolArray]:
    """(kept, post_sample, post_publication) cells for one set of dates; pre-start dropped."""
    year = panel.year
    keep = panel.present & (year >= start[:, None])
    post_sample = keep & (year > end[:, None]) & (year <= pub[:, None])
    post_pub = keep & (year > pub[:, None])
    return keep, post_sample, post_pub


def valid_tokens(panel: DatePanel, kind: Kind, min_months: int = MIN_MONTHS) -> BoolArray:
    """(N, N) array: may predictor i hold token j, counting months with real data.

    Both the in-sample and the post-publication window must have at least min_months.
    """
    n = panel.n
    years, group = np.unique(panel.year, return_inverse=True)
    per_year = np.zeros((n, len(years)))
    np.add.at(per_year.T, group, panel.present.T.astype(float))
    valid = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if kind == "lag":
                start, end = panel.start[i], panel.end[i]
                pub = end + panel.pub[j] - panel.end[j]
            else:
                start, end, pub = panel.start[j], panel.end[j], panel.pub[j]
            in_sample = per_year[i, (years >= start) & (years <= end)].sum()
            after = per_year[i, years > pub].sum()
            valid[i, j] = in_sample >= min_months and after >= min_months
    return valid


def token_classes(panel: DatePanel, kind: Kind) -> IntArray:
    """One code per token; tokens with the same code are interchangeable."""
    if kind == "lag":
        values = (panel.pub - panel.end)[:, None]
    else:
        values = np.column_stack([panel.start, panel.end, panel.pub])
    codes = np.unique(values, axis=0, return_inverse=True)[1]
    return np.asarray(codes, dtype=np.int64).reshape(-1)


def is_nested(valid: BoolArray) -> bool:
    """True if every pair of predictors has one eligible set inside the other."""
    ordered = valid[np.argsort(valid.sum(axis=1), kind="stable")]
    return bool(np.all(ordered[:-1] <= ordered[1:]))


def nested_draw(valid: BoolArray, rng: np.random.Generator) -> IntArray:
    """One exact uniform draw from the valid assignments when the eligible sets are nested.

    Predictors are served from the most to the least restricted, each taking a random eligible
    token still left. The number of choices at each step does not depend on earlier picks, so
    every valid assignment is equally likely.
    """
    if not is_nested(valid):
        raise StatsInputError("eligible sets are not nested")
    n = len(valid)
    order = np.lexsort((rng.random(n), valid.sum(axis=1)))
    free = np.ones(n, dtype=bool)
    out = np.empty(n, dtype=np.int64)
    for i in order:
        options = np.flatnonzero(valid[i] & free)
        if options.size == 0:
            raise StatsInputError("no valid assignment exists")
        out[i] = options[rng.integers(options.size)]
        free[out[i]] = False
    return out


def random_start(valid: BoolArray, rng: np.random.Generator) -> IntArray:
    """A valid assignment built without reference to the real one (random-cost matching)."""
    n = len(valid)
    cost = rng.random((n, n)) + np.where(valid, 0.0, 10.0 * n)
    _, col = linear_sum_assignment(cost)
    if not valid[np.arange(n), col].all():
        raise StatsInputError("no valid assignment exists")
    return np.asarray(col, dtype=np.int64)


@dataclass(frozen=True)
class ChainResult:
    """Kept assignments (n_keep, N) and counts over all attempted swaps.

    accepted counts swaps that passed the month limits; changed counts those among them that
    also gave the two predictors different dates.
    """

    kept: IntArray
    attempted: int
    accepted: int
    changed: int


def swap_chain(
    valid: BoolArray,
    classes: IntArray,
    start: IntArray,
    burn: int,
    thin: int,
    n_keep: int,
    rng: np.random.Generator,
) -> ChainResult:
    """Run the pairwise-swap chain: burn attempts, then one kept draw every thin attempts.

    The first kept draw is the state after exactly burn attempted swaps.
    """
    n = len(valid)
    if n < 2 or min(burn, thin) < 1 or n_keep < 1:
        raise StatsInputError("need two predictors and positive burn, thin and n_keep")
    if not valid[np.arange(n), start].all() or len(np.unique(start)) != n:
        raise StatsInputError("the starting assignment is not a valid one")
    ok = [bytes(row) for row in valid.astype(np.uint8)]
    cls = classes.tolist()
    state = [int(v) for v in start]
    kept = np.empty((n_keep, n), dtype=np.int64)
    accepted = changed = 0
    for k in range(n_keep):
        steps = burn if k == 0 else thin
        while steps:
            size = min(steps, CHUNK)
            first = rng.integers(0, n, size)
            second = rng.integers(0, n - 1, size)
            second += second >= first
            for i, j in zip(first.tolist(), second.tolist(), strict=True):
                ti, tj = state[i], state[j]
                if ok[i][tj] and ok[j][ti]:
                    state[i] = tj
                    state[j] = ti
                    accepted += 1
                    if cls[ti] != cls[tj]:
                        changed += 1
            steps -= size
        kept[k] = state
    return ChainResult(kept, burn + thin * (n_keep - 1), accepted, changed)


class TwoWay:
    """b1 and b2 with predictor and month fixed effects for one set of kept cells.

    Month effects are removed by demeaning and the N x N predictor block is solved exactly. The
    factorisation is reused across ``fit`` calls, which helps when only the window dummies move.
    """

    def __init__(self, y: FloatArray, keep: BoolArray):
        self.used = keep.any(axis=0)
        w = keep[:, self.used].astype(float)
        if not w.any(axis=1).all():
            raise StatsInputError("a predictor has no kept month")
        self.y = y[:, self.used] * w
        self.count = w.sum(axis=0)
        self.share = w / self.count
        schur = np.diag(w.sum(axis=1)) - self.share @ w.T
        # One predictor level is redundant with the month effects, so ground the first.
        self.chol = linalg.cho_factor(schur[1:, 1:])
        self.y_month = self.y.sum(axis=0)
        self.y_unit = self.y.sum(axis=1) - self.share @ self.y_month

    def fit(self, post_sample: BoolArray, post_pub: BoolArray) -> tuple[float, float]:
        """(b1, b2) for two disjoint (N, T) dummies that lie inside the kept cells."""
        x = [d[:, self.used].astype(float) for d in (post_sample, post_pub)]
        month = np.stack([v.sum(axis=0) for v in x])
        unit = np.stack([v.sum(axis=1) for v in x]) - month @ self.share.T
        xtx = np.diag([v.sum() for v in x]) - (month / self.count) @ month.T
        xty = np.array([np.vdot(v, self.y) for v in x]) - (month / self.count) @ self.y_month
        solved = linalg.cho_solve(self.chol, unit[:, 1:].T)
        xtx = xtx - unit[:, 1:] @ solved
        xty = xty - solved.T @ self.y_unit[1:]
        if np.linalg.matrix_rank(xtx) < 2:
            raise StatsInputError("window dummies are collinear with the fixed effects")
        beta = np.linalg.solve(xtx, xty)
        return float(beta[0]), float(beta[1])


def chain_statistics(panel: DatePanel, kind: Kind, kept: IntArray) -> FloatArray:
    """(draws, 2) array of b1 and b2 - b1 for each kept assignment.

    Lag swaps leave the kept months alone, so their projection is built once; date swaps change
    the kept months and rebuild it every draw.
    """
    fixed = None
    if kind == "lag":
        keep = window_masks(panel, panel.start, panel.end, panel.pub)[0]
        fixed = TwoWay(panel.y, keep)
    out = np.empty((len(kept), 2))
    for d, perm in enumerate(kept):
        keep, post_sample, post_pub = window_masks(panel, *assigned_dates(panel, kind, perm))
        model = fixed if fixed is not None else TwoWay(panel.y, keep)
        b1, b2 = model.fit(post_sample, post_pub)
        out[d] = b1, b2 - b1
    return out


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------


def _split(chains: FloatArray) -> FloatArray:
    half = chains.shape[1] // 2
    if chains.ndim != 2 or half < 2:
        raise StatsInputError("need a (chains, draws) array with at least four draws")
    return np.vstack([chains[:, :half], chains[:, -half:]])


def split_rhat(chains: FloatArray) -> float:
    """Gelman-Rubin R-hat on half chains. NaN if every draw is the same value."""
    x = _split(chains)
    n = x.shape[1]
    within = float(x.var(axis=1, ddof=1).mean())
    between = float(x.mean(axis=1).var(ddof=1))
    if within == 0:
        return float("nan") if between == 0 else float("inf")
    return float(np.sqrt((n - 1) / n + between / within))


def effective_size(chains: FloatArray) -> float:
    """Total effective sample size over half chains (Geyer's initial monotone sequence).

    NaN if every draw is the same value.
    """
    x = _split(chains)
    m, n = x.shape
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x - x.mean(axis=1, keepdims=True), size, axis=1)
    acov = np.fft.irfft(spec * np.conj(spec), size, axis=1)[:, :n] / n
    within = float(acov[:, 0].mean()) * n / (n - 1)
    total = within * (n - 1) / n + float(x.mean(axis=1).var(ddof=1))
    if total == 0:
        return float("nan")
    rho = 1.0 - (within - acov.mean(axis=0)) / total
    rho[0] = 1.0
    pairs = rho[: n - n % 2].reshape(-1, 2).sum(axis=1)
    negative = np.flatnonzero(pairs < 0)
    pairs = pairs[: negative[0]] if negative.size else pairs
    tau = -1.0 + 2.0 * float(np.minimum.accumulate(pairs).sum())
    # Cap for antithetic chains, so a tiny tau cannot report an absurd size.
    return float(m * n / max(tau, 1.0 / np.log10(m * n)))


def autocorrelation(x: FloatArray, lag: int) -> float:
    """Sample autocorrelation of one series at a positive lag. NaN for a constant series."""
    d = x - x.mean()
    denom = float(d @ d)
    return float(d[lag:] @ d[:-lag] / denom) if denom > 0 else float("nan")


def shuffle_p(draws: FloatArray, estimate: float) -> tuple[float, int, int]:
    """(two-sided p, draws <= estimate, draws >= estimate), one added to counts and draws."""
    x = np.ravel(draws)
    low, high = int((x <= estimate).sum()), int((x >= estimate).sum())
    p = min(1.0, 2.0 * (1 + min(low, high)) / (x.size + 1))
    return p, low, high
