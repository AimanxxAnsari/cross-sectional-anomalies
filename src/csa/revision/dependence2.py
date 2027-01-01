"""Related predictors, paper clustering, and the selection check (post-registration).

Task A8 (plan section 5.6): predictors that come from the same paper share one cluster, so the
standard errors allow for a paper's predictors moving together. This module holds the paper rule,
the two-way (paper and month) fits, the one-predictor-per-paper draws, and the 162-predictor
subset helpers.

Task A10 (plan section 5.8, exploratory): each predictor's fall at sample end (post-sample mean
minus in-sample mean) is related to its in-sample Newey-West t. The in-sample mean sits in both
quantities, so noise alone links them. A null simulation keeps each predictor's own window
lengths and residual scale, and resamples whole calendar months in 12-month blocks so that the
cross-section stays dependent.

Units: returns are monthly decimals inside this module. Callers convert to basis points (bps) a
month by multiplying by 1e4. Slopes of the change on t are in decimals per unit of t.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.revision.contrast import ContrastFit, fit_contrast
from csa.stats.newey_west import default_lags

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

SEED = 20261230
# The rule is written once here, so the CSV notes and the report use the same words.
PAPER_RULE = (
    "Two Authors/Year strings are one paper if they have the same Year and the same Journal, "
    "the same first-listed author, and one author list is contained in the other. 'et al.' "
    "counts as the first author alone. Strings with the same Year and a shared author but a "
    "different Journal are listed as doubtful and kept apart."
)
EIG_TOL = 1e-12


# ---------------------------------------------------------------------------------------------
# Paper rule
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Citation:
    """One predictor's citation as written in SignalDoc (Authors, Year, Journal)."""

    signalname: str
    authors: str
    year: int
    journal: str

    @property
    def pieces(self) -> tuple[str, ...]:
        """Lower-case author names, with 'and', commas and 'et al.' removed."""
        return name_pieces(self.authors)


def name_pieces(authors: str) -> tuple[str, ...]:
    """Split an Authors string into lower-case name pieces.

    'Ali, Hwang, and Trombley' gives ('ali', 'hwang', 'trombley'); 'Ang et al.' gives ('ang',).
    Splitting on the word 'and' keeps 'Anderson' whole. Raises StatsInputError on an empty string.
    """
    text = authors.lower().replace("et al.", "").replace("et al", "")
    parts = re.split(r",|\band\b|&", text)
    pieces = tuple(p.strip(" .") for p in parts if p.strip(" ."))
    if not pieces:
        raise StatsInputError(f"no author names in {authors!r}")
    return pieces


def same_paper(first: Citation, second: Citation) -> tuple[bool, str]:
    """Decide whether two citations are one paper, and say why (rule in PAPER_RULE)."""
    if first.year != second.year:
        return False, "different year"
    j1, j2 = first.journal.strip().lower(), second.journal.strip().lower()
    if not j1 or not j2:
        return False, "journal missing"
    if j1 != j2:
        return False, f"different journal ({first.journal} vs {second.journal})"
    p1, p2 = first.pieces, second.pieces
    if p1[0] != p2[0]:
        return False, "different first author"
    short, long_ = sorted((set(p1), set(p2)), key=len)
    if short <= long_:
        return True, "same year, journal and first author; one list contained in the other"
    return False, "same year and journal, but the author lists differ"


def _find(parent: dict[str, str], key: str) -> str:
    while parent[key] != key:
        parent[key] = parent[parent[key]]
        key = parent[key]
    return key


def paper_table(doc: pd.DataFrame, names: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paper id for each predictor, and the pairs that look like one paper.

    Inputs: doc with columns Acronym, Authors, Year, Journal (SignalDoc); names, the predictors
    to place (each must appear once in doc's Acronym column).
    Outputs: (signals, pairs). signals has one row per name with the raw key (Authors and Year),
    paper_id and the number of predictors in the paper. pairs lists every pair of distinct
    Authors/Year strings in the same Year that share an author or the first author, with the
    decision and the reason. Raises StatsInputError on a missing or duplicated predictor.
    """
    sub = doc.loc[doc["Acronym"].isin(names)]
    if sub["Acronym"].duplicated().any():
        raise StatsInputError("predictor names must appear exactly once in SignalDoc")
    missing = sorted(set(names) - set(sub["Acronym"]))
    if missing:
        raise StatsInputError(f"predictors missing from SignalDoc: {missing[:5]}")
    rows = sub.set_index("Acronym").loc[list(names)]
    cites = [
        Citation(str(n), str(r["Authors"]), int(r["Year"]), str(r["Journal"]))
        for n, (_, r) in zip(names, rows.iterrows(), strict=True)
    ]
    keys = sorted({(c.authors, c.year) for c in cites}, key=lambda k: (k[1], k[0]))
    rep = {k: next(c for c in cites if (c.authors, c.year) == k) for k in keys}
    parent = {_key_str(k): _key_str(k) for k in keys}
    pair_rows: list[dict[str, object]] = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if a[1] != b[1]:
                continue
            shared = set(rep[a].pieces) & set(rep[b].pieces)
            if not shared:
                continue
            merge, reason = same_paper(rep[a], rep[b])
            if merge:
                parent[_find(parent, _key_str(b))] = _find(parent, _key_str(a))
            pair_rows.append(
                {
                    "first": _key_str(a),
                    "second": _key_str(b),
                    "year": a[1],
                    "decision": "merged" if merge else "kept apart",
                    "reason": reason,
                    "first_journal": rep[a].journal,
                    "second_journal": rep[b].journal,
                }
            )
    roots = sorted({_find(parent, _key_str(k)) for k in keys})
    paper_of = {r: f"P{i + 1:03d}" for i, r in enumerate(roots)}
    signals = pd.DataFrame(
        {
            "signalname": [c.signalname for c in cites],
            "authors": [c.authors for c in cites],
            "year": [c.year for c in cites],
            "journal": [c.journal for c in cites],
            "raw_key": [_key_str((c.authors, c.year)) for c in cites],
        }
    )
    signals["paper_id"] = signals["raw_key"].map(lambda k: paper_of[_find(parent, k)])
    signals["paper_size"] = signals.groupby("paper_id")["signalname"].transform("size")
    pair_cols = ["first", "second", "year", "decision", "reason", "first_journal", "second_journal"]
    pairs = pd.DataFrame(pair_rows, columns=pair_cols)
    return signals, pairs


def _key_str(key: tuple[str, int]) -> str:
    return f"{key[0]} | {key[1]}"


def journal_conflicts(signals: pd.DataFrame) -> pd.DataFrame:
    """Authors/Year strings whose predictors list more than one journal (the opposite error)."""
    grouped = signals.groupby("raw_key")["journal"].agg(lambda s: sorted(set(s)))
    bad = grouped[grouped.map(len) > 1]
    return pd.DataFrame({"raw_key": bad.index, "journals": bad.map(" / ".join).to_numpy()})


# ---------------------------------------------------------------------------------------------
# Two-way fits
# ---------------------------------------------------------------------------------------------

FE_COLUMNS: dict[str, tuple[str, ...]] = {
    "pooled": (),
    "anomaly": ("a",),
    "month": ("m",),
    "both": ("a", "m"),
}


def fit_two_way(panel: pd.DataFrame, fe: str, second_cluster: str) -> ContrastFit:
    """The decay regression with month clusters and a second set of cluster codes.

    Inputs: panel with ret (decimal), post_sample, post_publication, m (month codes) and the
    column named by second_cluster (e.g. 'a' for predictor, 'paper' for paper). fe is a key of
    FE_COLUMNS. Fixed effects stay at the predictor level; only the second cluster changes.
    Output: ContrastFit with names post_sample, post_publication and const if no fixed effects.
    """
    if fe not in FE_COLUMNS:
        raise StatsInputError(f"unknown fixed effects {fe!r}")
    for col in ("ret", "post_sample", "post_publication", "m", second_cluster, *FE_COLUMNS[fe]):
        if col not in panel.columns:
            raise StatsInputError(f"panel is missing column {col!r}")
    fe_arrays = [panel[c] for c in FE_COLUMNS[fe]]
    return fit_contrast(
        panel["ret"].to_numpy(dtype=float),
        panel["post_sample"].to_numpy(dtype=float),
        panel["post_publication"].to_numpy(dtype=float),
        [panel["m"], panel[second_cluster]],
        fe=fe_arrays,
    )


def one_per_paper(paper: IntArray, n_draws: int, rng: np.random.Generator) -> IntArray:
    """Indices of one predictor per paper in each draw, shape (n_draws, n_papers).

    Inputs: paper, an integer paper code per predictor, in the order the caller wants to sort
    by (the caller sorts predictors by name first, so the seed reproduces); n_draws; rng.
    Output: row d holds, for each paper in increasing code order, the index of the predictor
    drawn for it. Each paper's members are equally likely. Raises StatsInputError if empty.
    """
    if paper.size == 0 or n_draws < 1:
        raise StatsInputError("need predictors and at least one draw")
    order = np.argsort(paper, kind="stable")
    _, start, counts = np.unique(paper[order], return_index=True, return_counts=True)
    u = rng.random((n_draws, counts.size))
    return np.asarray(order[start[None, :] + np.floor(u * counts[None, :]).astype(np.int64)])


def pooled_mean_bps(panel: pd.DataFrame) -> float:
    """In-sample mean in bps a month from the pooled model (no fixed effects)."""
    fit = fit_two_way(panel, "pooled", "a")
    return float(fit.combo({"const": 1.0}).estimate) * 1e4


# ---------------------------------------------------------------------------------------------
# Vectorised statistics for A10
# ---------------------------------------------------------------------------------------------


def nw_lags(n: int) -> int:
    """Bartlett lag count used by csa.stats (default rule, capped at n - 1)."""
    if n < 2:
        raise StatsInputError(f"need at least two observations, got {n}")
    return min(default_lags(n), n - 1)


def nw_mean_se(x: FloatArray, lags: int) -> tuple[FloatArray, FloatArray]:
    """Means and Newey-West standard errors of each row of x (shape (D, n)), no NaN.

    Same weights and n-denominators as csa.stats.newey_west_matrix, so the two agree column by
    column (checked in the tests). Raises StatsInputError on NaN or a zero long-run variance.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2 or not np.isfinite(arr).all():
        raise StatsInputError("x must be a finite (D, n) array with n >= 2")
    n = arr.shape[1]
    if not 0 <= lags < n:
        raise StatsInputError(f"lags must be in [0, {n - 1}], got {lags}")
    mean = arr.mean(axis=1)
    c = arr - mean[:, None]
    lrv = (c * c).sum(axis=1) / n
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        lrv += 2.0 * weight * (c[:, lag:] * c[:, :-lag]).sum(axis=1) / n
    if np.any(lrv <= 0.0):
        raise StatsInputError("a row has zero long-run variance")
    return mean, np.sqrt(lrv / n)


def _rows(a: ArrayLike, shape: tuple[int, int], name: str) -> FloatArray:
    """Broadcast a vector (N,) or matrix (D, N) to the shape of y, or raise."""
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        arr = np.broadcast_to(arr, shape)
    if arr.shape != shape:
        raise StatsInputError(f"{name} must have shape {shape[1:]} or {shape}, got {arr.shape}")
    return arr


def slope_points(y: ArrayLike, x: ArrayLike, w: ArrayLike | None = None) -> FloatArray:
    """Slope of each row of y (D, N) on x, optionally weighted. Point estimates only.

    x is (N,) for a common regressor, or (D, N) when the regressor differs by row (as the
    in-sample t does across simulation draws). w is None or positive weights (D, N), one set per
    row. Returns shape (D,).
    """
    yv = np.atleast_2d(np.asarray(y, dtype=float))
    xv = _rows(x, yv.shape, "x")
    if w is None:
        xc = xv - xv.mean(axis=1, keepdims=True)
        yc = yv - yv.mean(axis=1, keepdims=True)
        return np.asarray((xc * yc).sum(axis=1) / (xc * xc).sum(axis=1), dtype=float)
    wv = _rows(w, yv.shape, "w")
    if not np.all(wv > 0):
        raise StatsInputError("weights must be positive")
    sw = wv.sum(axis=1)
    xbar = (wv * xv).sum(axis=1) / sw
    ybar = (wv * yv).sum(axis=1) / sw
    num = (wv * (xv - xbar[:, None]) * (yv - ybar[:, None])).sum(axis=1)
    den = (wv * (xv - xbar[:, None]) ** 2).sum(axis=1)
    return np.asarray(num / den, dtype=float)


def spearman_rows(y: ArrayLike, x: ArrayLike) -> FloatArray:
    """Spearman rank correlation of each row of y (D, N) with x ((N,) or (D, N)). Average ranks."""
    yv = np.atleast_2d(np.asarray(y, dtype=float))
    xv = _rows(x, yv.shape, "x")
    ry = sps.rankdata(yv, axis=1)
    rx = sps.rankdata(xv, axis=1)
    ryc = ry - ry.mean(axis=1, keepdims=True)
    rxc = rx - rx.mean(axis=1, keepdims=True)
    den = np.sqrt((ryc * ryc).sum(axis=1) * (rxc * rxc).sum(axis=1))
    return np.asarray((ryc * rxc).sum(axis=1) / den, dtype=float)


def hc3_slope(
    y: FloatArray, x: FloatArray, w: FloatArray | None = None
) -> tuple[float, float, float]:
    """Slope of y on x with a constant, HC3 standard error and two-sided normal p-value.

    Inputs: y and x (N,); w, optional positive weights (N,), in which case the weighted model is
    fitted and HC3 is applied to the transformed (square-root weighted) regression, as in
    statsmodels WLS. Outputs (slope, se, p). Raises StatsInputError if x is constant.
    """
    yv = np.asarray(y, dtype=float)
    xv = np.asarray(x, dtype=float)
    if yv.shape != xv.shape or yv.ndim != 1 or yv.size < 4:
        raise StatsInputError("y and x must be matching vectors with at least four values")
    if np.ptp(xv) <= 0:
        raise StatsInputError("x is constant, the slope is undefined")
    design = np.column_stack([np.ones_like(xv), xv])
    if w is not None:
        sw = np.sqrt(np.asarray(w, dtype=float))
        if sw.shape != yv.shape or not np.all(sw > 0):
            raise StatsInputError("weights must be positive and match y")
        design = design * sw[:, None]
        yv = yv * sw
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ yv
    resid = yv - design @ beta
    lev = np.einsum("ij,jk,ik->i", design, bread, design)
    if np.any(lev >= 1.0):
        raise StatsInputError("a leverage is one, HC3 is undefined")
    meat = (design * (resid**2 / (1.0 - lev) ** 2)[:, None]).T @ design
    cov = bread @ meat @ bread
    se = math.sqrt(float(cov[1, 1]))
    slope = float(beta[1])
    p = 2.0 * float(sps.norm.sf(abs(slope / se)))
    return slope, se, p


@dataclass(frozen=True)
class WindowMoments:
    """Means, Newey-West standard errors and derived quantities for each predictor.

    Arrays are (D, N): D rows (1 for the real data, the draws for the simulation), N predictors.
    change = post-sample mean minus in-sample mean; t_in is the in-sample Newey-West t.
    """

    mean_in: FloatArray
    se_in: FloatArray
    mean_post: FloatArray
    se_post: FloatArray

    @property
    def change(self) -> FloatArray:
        """Post-sample mean minus in-sample mean."""
        return self.mean_post - self.mean_in

    @property
    def t_in(self) -> FloatArray:
        """In-sample Newey-West t."""
        return self.mean_in / self.se_in

    @property
    def se_change(self) -> FloatArray:
        """Standard error of the change (the two windows do not overlap, so no covariance)."""
        return np.sqrt(self.se_in**2 + self.se_post**2)


def window_moments_from(
    in_values: Sequence[FloatArray], post_values: Sequence[FloatArray]
) -> WindowMoments:
    """Moments from lists (one entry per predictor) of (D, n_i) window values.

    Each predictor's window is passed as an array with its own months; the lag count comes from
    nw_lags on that window's length. Raises StatsInputError on mismatched lists.
    """
    if len(in_values) != len(post_values) or not in_values:
        raise StatsInputError("need one in-sample and one post-sample array per predictor")
    cols: dict[str, list[tuple[FloatArray, FloatArray]]] = {"in": [], "post": []}
    for key, lists in (("in", in_values), ("post", post_values)):
        for arr in lists:
            cols[key].append(nw_mean_se(arr, nw_lags(arr.shape[1])))
    mean_in = np.column_stack([m for m, _ in cols["in"]])
    se_in = np.column_stack([s for _, s in cols["in"]])
    mean_post = np.column_stack([m for m, _ in cols["post"]])
    se_post = np.column_stack([s for _, s in cols["post"]])
    return WindowMoments(mean_in, se_in, mean_post, se_post)


# ---------------------------------------------------------------------------------------------
# Null simulation for A10
# ---------------------------------------------------------------------------------------------


def source_months(
    span: int, n_slots: int, block: int, n_draws: int, rng: np.random.Generator
) -> IntArray:
    """Block-resampled source months for each draw, shape (n_draws, n_slots).

    Each draw joins blocks of `block` consecutive source months, with uniform random starts that
    wrap around inside a span of `span` months, and cuts the sequence to n_slots. The same draw
    is used for every predictor, so the cross-section stays dependent.
    """
    if not (0 < block <= span) or n_slots < 1 or n_draws < 1:
        raise StatsInputError("need 0 < block <= span and positive slot and draw counts")
    starts = rng.integers(0, span, size=(n_draws, -(-n_slots // block)))
    idx = (starts[:, :, None] + np.arange(block)) % span
    return np.asarray(idx.reshape(n_draws, -1)[:, :n_slots], dtype=np.int64)


def standardise_by_window(
    values: FloatArray, window: IntArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Residuals demeaned and scaled within each predictor and window.

    Inputs: values (T, N) monthly returns with NaN for unobserved cells; window (T, N) integer
    codes (0 means not in any window, which is never used). Each (predictor, window) block is
    demeaned by its own mean and divided by its own sample sd (ddof 1).
    Outputs: (z, means, sds) where z (T, N) has NaN for unobserved cells, and means and sds have
    shape (N, 4) indexed by window code 0 to 3.
    """
    if values.shape != window.shape:
        raise StatsInputError("values and window codes must have the same shape")
    t_len, n = values.shape
    z = np.full((t_len, n), np.nan)
    means = np.full((n, 4), np.nan)
    sds = np.full((n, 4), np.nan)
    for i in range(n):
        for code in (1, 2, 3):
            sel = (window[:, i] == code) & np.isfinite(values[:, i])
            if sel.sum() < 2:
                continue
            m = float(values[sel, i].mean())
            s = float(values[sel, i].std(ddof=1))
            if s <= 0:
                raise StatsInputError("a predictor has a constant return in one window")
            means[i, code] = m
            sds[i, code] = s
            z[sel, i] = (values[sel, i] - m) / s
    return z, means, sds


def fill_missing_from_own(
    z: FloatArray, span: slice, rng: np.random.Generator
) -> tuple[FloatArray, float]:
    """Source residuals over the span with gaps filled from the same predictor's own residuals.

    Returns (filled, share), where filled is the (span length, N) array and share is the fraction
    of cells that were filled. A predictor with no residuals at all raises StatsInputError.
    """
    sub = np.array(z[span], dtype=float)
    filled = 0
    for i in range(sub.shape[1]):
        miss = ~np.isfinite(sub[:, i])
        if not miss.any():
            continue
        pool = z[:, i][np.isfinite(z[:, i])]
        if pool.size == 0:
            raise StatsInputError("a predictor has no residuals to fill from")
        sub[miss, i] = pool[rng.integers(0, pool.size, size=int(miss.sum()))]
        filled += int(miss.sum())
    return sub, filled / sub.size


def shrink_means(mean: FloatArray, se: FloatArray) -> FloatArray:
    """Empirical-Bayes shrinkage of each predictor's mean toward the precision-weighted mean.

    tau^2 is the spread of the means beyond sampling noise (method of moments, floored at zero).
    A predictor with a precise mean keeps most of its own value. Inputs and output in the same
    units (decimals a month).
    """
    if mean.shape != se.shape or mean.size < 2 or not np.all(se > 0):
        raise StatsInputError("need matching mean and positive se vectors, at least two")
    w = 1.0 / se**2
    grand = float((w * mean).sum() / w.sum())
    tau2 = max(float(np.var(mean, ddof=1) - np.mean(se**2)), 0.0)
    k = tau2 / (tau2 + se**2) if tau2 > 0 else np.zeros_like(se)
    return np.asarray(grand + k * (mean - grand), dtype=float)


def derived_stats(mom: WindowMoments, positive: NDArray[np.bool_]) -> dict[str, FloatArray]:
    """The A10 statistics for each row (draw) of the window moments.

    positive selects the predictors whose in-sample mean is above zero. Only those enter the
    share version (change divided by the in-sample mean), so its denominator never changes sign
    within a row set. Returns per-row arrays: slope (unweighted), slope_w (weights 1 / se^2),
    slope_share, rho (Spearman, unweighted), t_in_mean and t_in_sd (across predictors).
    """
    change = mom.change
    t_in = mom.t_in
    w = 1.0 / mom.se_change**2
    share = change[:, positive] / mom.mean_in[:, positive]
    return {
        "slope": slope_points(change, t_in),
        "slope_w": slope_points(change, t_in, w),
        "slope_share": slope_points(share, t_in[:, positive]),
        "rho": spearman_rows(change, t_in),
        "t_in_mean": t_in.mean(axis=1),
        "t_in_sd": t_in.std(axis=1, ddof=1),
    }


def _predictor_slots(window: IntArray, values: FloatArray, code: int, i: int) -> IntArray:
    """Calendar slots of one predictor's window with an observed return."""
    return np.flatnonzero((window[:, i] == code) & np.isfinite(values[:, i]))


def observed_moments(values: FloatArray, window: IntArray) -> WindowMoments:
    """Window moments of the real returns (one row). Window codes: 1 in-sample, 2 post-sample."""
    in_vals = []
    post_vals = []
    for i in range(values.shape[1]):
        in_idx = _predictor_slots(window, values, 1, i)
        post_idx = _predictor_slots(window, values, 2, i)
        in_vals.append(values[in_idx, i][None, :])
        post_vals.append(values[post_idx, i][None, :])
    return window_moments_from(in_vals, post_vals)


def null_moments(
    z: FloatArray,
    sds: FloatArray,
    window: IntArray,
    values: FloatArray,
    source: IntArray,
    mu: FloatArray,
) -> WindowMoments:
    """Window moments for simulated returns under a constant true mean per predictor.

    Inputs: z (T, N) standardised residuals on the source span (no NaN); sds (N, 4) window sds;
    window (T, N) codes on the calendar; values (T, N) to find each predictor's observed slots
    (the simulated returns sit on the same slots); source (D, T) indices into z's rows, one row
    per draw; mu (N,) true means. Simulated return = mu + sd(window) x z(source month).
    Returns moments with D = source.shape[0] rows.
    """
    n_draws = source.shape[0]
    means_in = np.empty((n_draws, values.shape[1]))
    ses_in = np.empty_like(means_in)
    means_post = np.empty_like(means_in)
    ses_post = np.empty_like(means_in)
    for i in range(values.shape[1]):
        for code, means, ses in ((1, means_in, ses_in), (2, means_post, ses_post)):
            slots = _predictor_slots(window, values, code, i)
            sim = mu[i] + sds[i, code] * z[:, i][source[:, slots]]
            m, s = nw_mean_se(sim, nw_lags(slots.size))
            means[:, i] = m
            ses[:, i] = s
    return WindowMoments(means_in, ses_in, means_post, ses_post)
