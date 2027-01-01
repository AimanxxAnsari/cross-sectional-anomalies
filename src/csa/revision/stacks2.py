"""Two separate stacks, event-time paths and staggered-timing estimators (post-registration).

Plan: docs/revision2_plan.md sections 5.1 and 5.3 and Amendment 1. All estimates are in the
units of the returns passed in (monthly decimals in the study, bps in the simulations).

Calendar convention, as in ``csa.revision.windows2``: dates are years, so an event year Y
(last sample year, or publication year) lies wholly before the event and January of Y+1 is
event month 1. ``mo`` is months since 1970-01.

Stacks. A window of K years around event year Y is January of Y-K+1 to December of Y+K. The
builders are new: ``decay_models.build_stack`` lets in-sample months in before publication,
lets controls change status, and has no cohort-by-predictor effects.

Staggered-timing estimators. Every candidate is linear in returns, so each is returned as one
weight per row (``v``), and the estimate is ``v @ y``. Sources, read from arXiv because
docs/revision/literature2.md gives no formulas:

* imputation: Borusyak, Jaravel and Spiess, arXiv:2108.12419 (January 2024), Theorem 2;
* several treatments: de Chaisemartin and D'Haultfoeuille, arXiv:2012.10077v8, Theorem 5 and
  the DID definitions before it, for the second treatment (publication);
* comparison only: Callaway and Sant'Anna, arXiv:1803.09015 (1 December 2020), equation 2.9.

Variance: Borusyak et al., Theorem 3 and equation 8, which they state for any linear unbiased
estimator, with one group of treated rows. They cluster by unit only. Adding the calendar
month (unit plus month minus row) is this study's extension, required by Amendment 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse
from scipy import stats as sps
from scipy.sparse.csgraph import connected_components

from csa.errors import StatsInputError
from csa.revision.contrast import Absorber, ContrastFit, fit_ols

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Kind = Literal["sample_end", "publication"]
KINDS: Final[tuple[Kind, ...]] = ("sample_end", "publication")
CLUSTERINGS: Final = ("month", "two-way")
LEVEL = 0.95
PUB_WINDOW_MONTHS = 24


def dec_ordinal(year: ArrayLike) -> IntArray:
    """Months since 1970-01 of December of a year."""
    return np.asarray((np.asarray(year) - 1970) * 12 + 11, dtype=np.int64)


def attach_years(panel: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Add columns start, end and pub (years) to a panel with columns anomaly and mo."""
    years = meta.set_index("signalname")
    out = panel.copy()
    for new, old in (("start", "sample_start_year"), ("end", "sample_end_year"), ("pub", "year")):
        col = out["anomaly"].map(years[old])
        if col.isna().any():
            raise StatsInputError(f"meta lacks {old} for some predictors")
        out[new] = col.astype(int)
    return out


# ---------------------------------------------------------------------------------------------
# Stacks
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stack:
    """A stacked design.

    rows: cohort, anomaly, mo, ret, treated (bool), treated_post (0/1). cohorts: one line per
    event year with treated and control counts. signals: one line per predictor with what
    happened to it as a treated unit. controls: (cohort, anomaly) pairs that were used.
    """

    rows: pd.DataFrame
    cohorts: pd.DataFrame
    signals: pd.DataFrame
    controls: pd.DataFrame


def _control_masks(
    years: pd.DataFrame, kind: Kind, event: int, k: int
) -> tuple[pd.Series, pd.Series]:
    """(right status at the event, right status over the whole window), by predictor."""
    if kind == "publication":
        at_event = (years["end"] < event) & (years["pub"] > event)
        whole = (years["end"] <= event - k) & (years["pub"] >= event + k)
    else:
        at_event = (years["start"] <= event) & (years["end"] > event)
        whole = (years["start"] <= event - k + 1) & (years["end"] >= event + k)
    return at_event, whole


def _treated_rows(panel: pd.DataFrame, kind: Kind, event: int, k: int) -> pd.DataFrame:
    """Rows of the predictors whose event year is `event`, inside the window."""
    lo, mid, hi = dec_ordinal(event - k), dec_ordinal(event), dec_ordinal(event + k)
    win = (panel["mo"] > lo) & (panel["mo"] <= hi)
    if kind == "publication":
        # Before is post-sample only; in-sample months are never used.
        sub = panel[win & (panel["pub"] == event) & (panel["mo"] > dec_ordinal(panel["end"]))]
    else:
        # After stops at the predictor's own publication, so no publication effect gets in.
        own_pub = dec_ordinal(panel["pub"])
        keep = (panel["mo"] <= mid) | (panel["mo"] <= own_pub)
        sub = panel[win & (panel["end"] == event) & keep]
    return sub.assign(treated=True, treated_post=(sub["mo"] > mid).astype(float))


def build_stack(
    panel: pd.DataFrame,
    kind: Kind,
    months: int,
    *,
    full_before: bool = True,
    treated_only: Sequence[str] | None = None,
) -> Stack:
    """Stack one sub-experiment per event year.

    Inputs: panel with columns anomaly, mo, ret, start, end, pub, one row per predictor-month
    with pre-start months already dropped; kind of event; months each side (a multiple of 12);
    full_before, publication stack only: treated predictors need all `months` months of
    post-sample returns before publication (otherwise at least one); treated_only, restrict
    the treated predictors (controls are unaffected).

    Controls hold their status over the whole window by date: publication stack, past sample
    end and unpublished; sample-end stack, past sample start and still in sample. Cohort-months
    without both a treated and a control row are dropped.
    """
    if kind not in KINDS:
        raise StatsInputError(f"unknown stack kind {kind!r}")
    if months < 12 or months % 12:
        raise StatsInputError("months must be a positive multiple of 12")
    need = {"anomaly", "mo", "ret", "start", "end", "pub"}
    if missing := need - set(panel.columns):
        raise StatsInputError(f"panel is missing columns {sorted(missing)}")
    if (panel["mo"] < (panel["start"] - 1970) * 12).any():
        raise StatsInputError("pre-start rows must be dropped before stacking")
    k = months // 12
    years = panel.groupby("anomaly")[["start", "end", "pub"]].first()
    wanted = set(years.index if treated_only is None else treated_only)
    event_col = "pub" if kind == "publication" else "end"
    parts: list[pd.DataFrame] = []
    cohorts: list[dict[str, object]] = []
    used: list[pd.DataFrame] = []
    status: dict[str, str] = {}
    for event in sorted(int(e) for e in years[event_col].unique()):
        members = sorted(set(years.index[years[event_col] == event]) & wanted)
        if not members:
            continue
        treated = _treated_rows(panel[panel["anomaly"].isin(members)], kind, event, k)
        before = treated[treated["treated_post"] == 0].groupby("anomaly").size()
        after = treated[treated["treated_post"] == 1].groupby("anomaly").size()
        eligible = []
        for name in members:
            y = years.loc[name]
            dated = y["end"] <= event - k if kind == "publication" else y["start"] <= event - k + 1
            strict = kind == "publication" and full_before
            if strict and not dated:
                status[name] = "lost: too few post-sample years before publication"
            elif before.get(name, 0) == 0:
                status[name] = "lost: no returns before the event"
            elif after.get(name, 0) == 0:
                status[name] = "lost: no returns after the event"
            elif strict and before.get(name, 0) < months:
                status[name] = "lost: returns missing in the months before"
            else:
                eligible.append(name)
        at_event, whole = _control_masks(years, kind, event, k)
        others = ~years.index.isin(members)
        ctrl_names = years.index[others & whole]
        lo, hi = dec_ordinal(event - k), dec_ordinal(event + k)
        ctrl = panel[panel["anomaly"].isin(ctrl_names) & (panel["mo"] > lo) & (panel["mo"] <= hi)]
        both = pd.concat(
            [
                treated[treated["anomaly"].isin(eligible)],
                ctrl.assign(treated=False, treated_post=0.0),
            ],
            ignore_index=True,
        )
        cell = both.groupby("mo")["treated"].transform("nunique") == 2
        both = both[cell]
        kept_t = sorted(both.loc[both["treated"], "anomaly"].unique())
        kept_c = sorted(both.loc[~both["treated"], "anomaly"].unique())
        for name in eligible:
            status[name] = "kept" if name in kept_t else "lost: cohort has no eligible control"
        cohorts.append(
            {
                "cohort": event,
                "kept": bool(kept_t),
                "n_signals_at_event": len(members),
                "n_treated_eligible": len(eligible),
                "n_treated_kept": len(kept_t),
                "n_controls_right_status_at_event": int((others & at_event).sum()),
                "n_controls_keeping_status": int((others & whole).sum()),
                "n_controls_lost_status": int((others & at_event).sum() - (others & whole).sum()),
                "n_controls_used": len(kept_c),
                "n_cohort_months": int(both["mo"].nunique()),
                "treated": ";".join(kept_t),
                "controls": ";".join(kept_c),
            }
        )
        if kept_t:
            parts.append(both.assign(cohort=event))
            used.append(pd.DataFrame({"cohort": event, "anomaly": kept_c}))
    if not parts:
        raise StatsInputError(f"the {kind} stack with {months} months is empty")
    cols = ["cohort", "anomaly", "mo", "ret", "treated", "treated_post"]
    signals = pd.DataFrame({"anomaly": sorted(status)})
    signals["status"] = signals["anomaly"].map(status)
    signals["cohort"] = signals["anomaly"].map(years[event_col])
    return Stack(
        pd.concat(parts, ignore_index=True)[cols],
        pd.DataFrame(cohorts),
        signals,
        pd.concat(used, ignore_index=True),
    )


@dataclass(frozen=True)
class Effect:
    """One estimate in the units of y, two-sided p and 95% interval.

    fallback is True when the two-way variance was not positive and the larger one-way
    variance was used (Amendment 1).
    """

    estimate: float
    se: float
    t: float
    p: float
    ci_low: float
    ci_high: float
    df: float
    fallback: bool


def _effect(estimate: float, var: float, df: float, fallback: bool) -> Effect:
    se = float(np.sqrt(var)) if var > 0 else float("nan")
    half = float(sps.t.ppf(0.5 + LEVEL / 2, df)) * se
    t = estimate / se
    p = float(2 * sps.t.sf(abs(t), df))
    return Effect(estimate, se, t, p, estimate - half, estimate + half, df, fallback)


def effects_from_fits(
    fit: ContrastFit, one_way: Sequence[ContrastFit], names: Sequence[str]
) -> dict[str, Effect]:
    """Effects from a clustered fit, falling back to the larger one-way variance if needed."""
    out = {}
    for name in names:
        j = fit.names.index(name)
        var = float(fit.cov[j, j])
        fallback = not var > 0
        if fallback:
            var = max(float(f.cov[j, j]) for f in one_way)
        out[name] = _effect(float(fit.params[j]), var, fit.df, fallback)
    return out


def _clustered(
    y: FloatArray,
    x: FloatArray,
    names: Sequence[str],
    month: IntArray,
    unit: IntArray,
    clustering: str,
    fe: Sequence[IntArray],
) -> dict[str, Effect]:
    if clustering not in CLUSTERINGS:
        raise StatsInputError(f"unknown clustering {clustering!r}")
    absorber = Absorber(fe, y.size)
    groups = [month] if clustering == "month" else [month, unit]
    fit = fit_ols(y, x, names, groups, absorber=absorber)
    one_way: list[ContrastFit] = []
    if any(not v > 0 for v in np.diag(fit.cov)):
        one_way = [fit_ols(y, x, names, [g], absorber=absorber) for g in (month, unit)]
    return effects_from_fits(fit, one_way, names)


def fit_stack(rows: pd.DataFrame, clustering: str) -> tuple[Effect, int, int]:
    """(effect on treated_post, predictor clusters, month clusters) for stacked rows.

    Fixed effects are cohort by month and cohort by predictor. Clusters are the calendar month
    and, two-way, the original predictor, never specific to a cohort.
    """
    cell = rows.groupby(["cohort", "mo"]).ngroup().to_numpy()
    member = rows.groupby(["cohort", "anomaly"]).ngroup().to_numpy()
    unit = pd.factorize(rows["anomaly"], sort=True)[0]
    out = _clustered(
        rows["ret"].to_numpy(dtype=float),
        rows[["treated_post"]].to_numpy(dtype=float),
        ("treated_post",),
        rows["mo"].to_numpy(),
        unit,
        clustering,
        [cell.astype(np.int64), member.astype(np.int64)],
    )
    return out["treated_post"], int(unit.max()) + 1, int(rows["mo"].nunique())


# ---------------------------------------------------------------------------------------------
# Event-time paths
# ---------------------------------------------------------------------------------------------

EVENT_LOW = -5
EVENT_HIGH = 10
REFERENCE_YEARS: Final = (EVENT_LOW, 0)


def relative_years(mo: IntArray, event_year: IntArray) -> IntArray:
    """Calendar year minus event year, with the end points grouped. Year 0 is the event year."""
    rel = 1970 + np.asarray(mo) // 12 - np.asarray(event_year)
    return np.asarray(np.clip(rel, EVENT_LOW, EVENT_HIGH), dtype=np.int64)


def event_path(panel: pd.DataFrame, kind: Kind) -> pd.DataFrame:
    """Mean return by year relative to the event, with predictor and month effects.

    Inputs: panel with columns anomaly, mo, ret, end, pub, pre-start months dropped. Years at
    or below -5 and at or above +10 are grouped. The reference years, fixed at zero, are year 0
    (the event year, the last before the event) and the group "-5 or earlier". Intervals are
    two-way clustered (month and predictor). Output is one row per relative year, with the
    coefficient in the units of ret and the raw mean and counts of the bin.
    """
    if kind not in KINDS:
        raise StatsInputError(f"unknown event kind {kind!r}")
    col = "pub" if kind == "publication" else "end"
    rel = relative_years(panel["mo"].to_numpy(), panel[col].to_numpy())
    bins = [b for b in range(EVENT_LOW, EVENT_HIGH + 1) if np.any(rel == b)]
    free = [b for b in bins if b not in REFERENCE_YEARS]
    names = tuple(f"y{b}" for b in free)
    x = np.column_stack([(rel == b).astype(float) for b in free])
    unit = pd.factorize(panel["anomaly"], sort=True)[0]
    month = pd.factorize(panel["mo"], sort=True)[0]
    y = panel["ret"].to_numpy(dtype=float)
    fits = _clustered(y, x, names, month, unit, "two-way", [unit, month])
    rows = []
    for b in bins:
        hit = rel == b
        e = fits.get(f"y{b}")
        rows.append(
            {
                "event": kind,
                "relative_year": b,
                "grouped": b in (EVENT_LOW, EVENT_HIGH),
                "reference": b in REFERENCE_YEARS,
                "coef": 0.0 if e is None else e.estimate,
                "se": np.nan if e is None else e.se,
                "ci_low": np.nan if e is None else e.ci_low,
                "ci_high": np.nan if e is None else e.ci_high,
                "one_way_fallback": False if e is None else e.fallback,
                "raw_mean": float(y[hit].mean()),
                "n_obs": int(hit.sum()),
                "n_predictors": int(np.unique(unit[hit]).size),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Staggered-timing estimators, as weights
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Design:
    """Rows that any candidate may use: post-sample months and publication months 1 to 24.

    Columns are aligned arrays. unit and period codes identify predictors and calendar months;
    treated marks publication months 1 to 24 (the rest are untreated: post-sample and
    unpublished). end and pub are years.
    """

    unit: IntArray
    mo: IntArray
    end: IntArray
    pub: IntArray
    treated: NDArray[np.bool_]

    @property
    def n(self) -> int:
        """Number of rows."""
        return int(self.unit.size)


def design_rows(panel: pd.DataFrame) -> NDArray[np.bool_]:
    """Which rows of a (mo, end, pub) panel a publication estimator may use, in panel order."""
    mo = panel["mo"].to_numpy(dtype=np.int64)
    after_end = mo > dec_ordinal(panel["end"])
    return np.asarray(after_end & (mo - dec_ordinal(panel["pub"]) <= PUB_WINDOW_MONTHS))


def make_design(panel: pd.DataFrame) -> Design:
    """The rows of a (anomaly, mo, end, pub) panel that the publication estimators can use."""
    mo = panel["mo"].to_numpy(dtype=np.int64)
    end = panel["end"].to_numpy(dtype=np.int64)
    pub = panel["pub"].to_numpy(dtype=np.int64)
    if (pub <= end).any():
        raise StatsInputError("every publication year must be after the sample end year")
    since = mo - dec_ordinal(pub)
    keep = design_rows(panel)
    unit = pd.factorize(panel["anomaly"], sort=True)[0][keep]
    return Design(unit.astype(np.int64), mo[keep], end[keep], pub[keep], since[keep] > 0)


class Imputer:
    """Unit and month effects fitted on the untreated rows (Borusyak et al., Theorem 2)."""

    def __init__(self, design: Design):
        self.design = design
        self.untreated = np.flatnonzero(~design.treated)
        self.treated = np.flatnonzero(design.treated)
        months, month = np.unique(design.mo, return_inverse=True)
        n_units, n_months = int(design.unit.max()) + 1, months.size
        rows = np.arange(design.n)
        ones = np.ones(design.n)
        z = sparse.hstack(
            [
                sparse.csr_matrix((ones, (rows, design.unit)), shape=(design.n, n_units)),
                sparse.csr_matrix((ones, (rows, month)), shape=(design.n, n_months)),
            ],
            format="csr",
        )
        z0 = z[self.untreated]
        adjacency = z0.T @ z0
        _, block = connected_components(adjacency, directed=False)
        seen = np.asarray(z0.sum(axis=0)).ravel() > 0
        # An effect is identified for a row only if its unit and month share a linked block.
        u_t, m_t = design.unit[self.treated], n_units + month[self.treated]
        self.supported = self.treated[seen[u_t] & seen[m_t] & (block[u_t] == block[m_t])]
        # One month level per block is redundant with the unit effects.
        grounded = []
        for b in np.unique(block[n_units:][seen[n_units:]]):
            grounded.append(n_units + int(np.flatnonzero(block[n_units:] == b)[0]))
        cols = np.setdiff1d(np.flatnonzero(seen), grounded)
        self._z0 = z0[:, cols].tocsr()
        self._z1 = z[self.treated][:, cols].tocsr()
        self._chol = linalg.cho_factor(np.asarray((self._z0.T @ self._z0).todense()))

    def weights(self) -> FloatArray:
        """v (n,): equal weight on each supported treated row, imputation weights elsewhere."""
        if not self.supported.size:
            raise StatsInputError("no treated row can be imputed")
        v = np.zeros(self.design.n)
        v[self.supported] = 1.0 / self.supported.size
        target = self._z1.T @ v[self.treated]
        v[self.untreated] = -(self._z0 @ linalg.cho_solve(self._chol, target))
        return v

    def residuals(self, y: FloatArray) -> FloatArray:
        """For y (n, r): fit residuals on untreated rows, imputed effects on treated rows.

        Treated rows that cannot be imputed are zero.
        """
        coef = linalg.cho_solve(self._chol, self._z0.T @ y[self.untreated])
        out = np.zeros_like(y)
        out[self.untreated] = y[self.untreated] - self._z0 @ coef
        fitted = self._z1 @ coef
        out[self.treated] = y[self.treated] - fitted
        out[np.setdiff1d(self.treated, self.supported)] = 0.0
        return out


def _cells(design: Design, period: IntArray) -> pd.DataFrame:
    """One row per (unit, period) with its months, row numbers and treatment status."""
    frame = pd.DataFrame(
        {
            "unit": design.unit,
            "period": period,
            "treated": design.treated,
            "end": design.end,
            "pub": design.pub,
            "row": np.arange(design.n),
        }
    )
    cells = frame.groupby(["unit", "period"], as_index=False).agg(
        treated=("treated", "first"),
        mixed=("treated", "nunique"),
        end=("end", "first"),
        pub=("pub", "first"),
        rows=("row", list),
        n=("row", "size"),
    )
    if (cells["mixed"] > 1).any():
        raise StatsInputError("treatment changes inside a period")
    return cells


def did_weights(
    design: Design, *, annual: bool, same_sample_end: bool
) -> tuple[FloatArray, pd.DataFrame]:
    """Weights of a long-difference estimator of the mean publication effect in months 1-24.

    Inputs: annual, use (predictor, year) cells with the publication year as the baseline,
    otherwise calendar months with December of the publication year as the baseline (the
    single last period before publication, as both papers define it); same_sample_end, take
    controls only from the treated cohort's sample-end year (de Chaisemartin and
    D'Haultfoeuille), otherwise any not-yet-published predictor (Callaway and Sant'Anna).

    Each comparison is weighted by its treated months, so every supported treated
    predictor-month counts equally. Output: v (n,) and one row per comparison with its
    cohort (publication year), sample end, horizon period, counts and, in control_shares, the
    part of the control mean that each control predictor (by unit code) carries.
    """
    period = 1970 + design.mo // 12 if annual else design.mo
    cells = _cells(design, period)
    base_of = cells["pub"] if annual else pd.Series(dec_ordinal(cells["pub"].to_numpy()))
    horizons = [1, 2] if annual else list(range(1, PUB_WINDOW_MONTHS + 1))
    by_period = {int(cast(int, p)): g.set_index("unit") for p, g in cells.groupby("period")}
    v = np.zeros(design.n)
    found: list[dict[str, object]] = []
    total = 0
    treated_cells = cells.assign(base=base_of.to_numpy())
    treated_cells = treated_cells[treated_cells["treated"]]
    keys = ["end", "pub", "base", "period"] if same_sample_end else ["pub", "base", "period"]
    for key, group in treated_cells.groupby(keys):
        parts = dict(zip(keys, key, strict=True))
        base, t = int(cast(int, parts["base"])), int(cast(int, parts["period"]))
        if t - base not in horizons or base not in by_period:
            continue
        now, then = by_period[t], by_period[base]
        units = group["unit"].to_numpy()
        units = units[np.isin(units, then.index[~then["treated"]])]
        pool = now.index[~now["treated"]].intersection(then.index[~then["treated"]])
        if same_sample_end:
            pool = pool[now.loc[pool, "end"].to_numpy() == parts["end"]]
        if not units.size or not pool.size:
            continue
        n_treated = int(now.loc[units, "n"].sum())
        total += n_treated
        weight = now.loc[pool, "n"]
        shares_by_unit = dict(zip(weight.index, weight / weight.sum(), strict=True))
        for members, sign in ((units, 1.0), (pool.to_numpy(), -1.0)):
            months = now.loc[members, "n"].to_numpy()
            shares = months / months.sum()
            for u, share in zip(members, shares, strict=True):
                for cell, direction in ((now.loc[u], 1.0), (then.loc[u], -1.0)):
                    rows = cell["rows"]
                    v[rows] += sign * direction * n_treated * share / len(rows)
        found.append(
            {
                "cohort": int(cast(int, parts["pub"])),
                "sample_end": int(cast(int, parts.get("end", -1))),
                "period": t,
                "n_treated_predictors": int(units.size),
                "n_treated_months": n_treated,
                "n_controls": int(pool.size),
                "control_shares": shares_by_unit,
            }
        )
    if not total:
        raise StatsInputError("no treated cell has a control")
    return v / total, pd.DataFrame(found)


# ---------------------------------------------------------------------------------------------
# Inference for a weighted estimator
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scores:
    """Cluster sums of v x residual for many samples (columns).

    year has one row per calendar year of the design, weighted or not.
    """

    unit: FloatArray
    month: FloatArray
    row_squares: FloatArray
    year: FloatArray


def _group_matrix(codes: IntArray, data: FloatArray) -> sparse.csr_matrix:
    return sparse.csr_matrix(
        (data, (codes, np.arange(data.size))), shape=(int(codes.max()) + 1, data.size)
    )


def scores(design: Design, v: FloatArray, resid: FloatArray, *, leave_out: bool = False) -> Scores:
    """Cluster sums for weights v and ``Imputer.residuals`` output resid (n, r).

    Treated rows get their imputed effect less the weighted mean of equation 8 (one group).
    leave_out rescales those residuals as in the paper's leave-one-out option.
    """
    used = np.flatnonzero(v)
    unit = pd.factorize(design.unit[used], sort=True)[0]
    month = pd.factorize(design.mo[used], sort=True)[0]
    years, year = np.unique(design.mo // 12, return_inverse=True)
    w = v[used]
    by_year = sparse.csr_matrix((w, (year[used], np.arange(used.size))), (years.size, used.size))
    e = _adjusted(design, v, used, resid, leave_out)
    return Scores(
        np.asarray(_group_matrix(unit, w) @ e),
        np.asarray(_group_matrix(month, w) @ e),
        (w**2) @ (e**2),
        np.asarray(by_year @ e),
    )


def two_way_variance(s: Scores) -> tuple[FloatArray, NDArray[np.bool_], int]:
    """(variance per sample, where the one-way fallback was used, degrees of freedom).

    The clusters are predictors and months with a nonzero weight; each dimension carries
    G/(G-1). A variance that is not positive is replaced by the larger one-way variance.
    """
    g_u, g_m = s.unit.shape[0], s.month.shape[0]
    if min(g_u, g_m) < 2:
        raise StatsInputError("need at least two clusters in each dimension")
    v_u = (s.unit**2).sum(axis=0) * g_u / (g_u - 1)
    v_m = (s.month**2).sum(axis=0) * g_m / (g_m - 1)
    var = v_u + v_m - s.row_squares
    bad = ~(var > 0)
    var = np.where(bad, np.maximum(v_u, v_m), var)
    return np.asarray(var), np.asarray(bad), min(g_u, g_m) - 1


def sign_flip_p(estimate: FloatArray, blocks: FloatArray, signs: FloatArray) -> FloatArray:
    """Two-sided p per sample when the 12-month block scores get random signs.

    estimate (r,), blocks (b, r), signs (draws, b) of +1 or -1.
    """
    null = np.abs(signs @ blocks)
    return np.asarray(((null >= np.abs(estimate)).sum(axis=0) + 1.0) / (len(signs) + 1.0))


def control_weights(found: pd.DataFrame) -> pd.Series:
    """Share of all control weight carried by each control unit of ``did_weights`` (sums to 1)."""
    total = found["n_treated_months"].sum()
    out: dict[int, float] = {}
    for n, shares in zip(found["n_treated_months"], found["control_shares"], strict=True):
        for unit, share in shares.items():
            out[int(unit)] = out.get(int(unit), 0.0) + n / total * share
    return pd.Series(out).sort_values(ascending=False)


def estimate_weighted(
    design: Design,
    v: FloatArray,
    imputer: Imputer,
    y: FloatArray,
    *,
    flips: int,
    rng: np.random.Generator,
) -> tuple[Effect, float, int, int]:
    """One weighted estimator on one return series.

    Inputs: y (n,) aligned with the design rows; flips, number of sign draws. Output: the
    effect in the units of y (two-way clustered, variance as in the simulations), the
    two-sided p of the 12-month sign-flip check, and the predictor and month cluster counts.
    """
    if y.shape != (design.n,) or not np.isfinite(y).all():
        raise StatsInputError("y must be finite with one value per design row")
    estimate = float(v @ y)
    total = scores(design, v, imputer.residuals(y[:, None]))
    var, fallback, df = two_way_variance(total)
    signs = rng.choice((-1.0, 1.0), size=(flips, total.year.shape[0]))
    flip = sign_flip_p(np.array([estimate]), total.year, signs)
    effect = _effect(estimate, float(var[0]), df, bool(fallback[0]))
    return effect, float(flip[0]), total.unit.shape[0], total.month.shape[0]


# ---------------------------------------------------------------------------------------------
# Simulation and choice (Amendment 1). No returns enter any of this.
# ---------------------------------------------------------------------------------------------

SIM_SD = 300.0
SIM_CORR = 0.1
PUB_EFFECT = -16.0
END_EFFECT = -20.0
PUB_PATHS: Final = ("zero", "constant", "growing")
RAMPS: Final = (1, 24, 48, 96)
HETERO: Final = ("equal", "varying")


@dataclass(frozen=True)
class Case:
    """One simulated case. ramp is the months to reach the sample-end fall (1 = at once)."""

    publication: str
    ramp: int
    hetero: str

    @property
    def name(self) -> str:
        """Short id."""
        return f"pub_{self.publication}|ramp_{self.ramp}|{self.hetero}"


def all_cases(hetero: Sequence[str] = HETERO) -> list[Case]:
    """Every publication path x sample-end ramp x heterogeneity."""
    return [Case(p, r, h) for h in hetero for r in RAMPS for p in PUB_PATHS]


def case_means(design: Design, case: Case) -> tuple[FloatArray, FloatArray]:
    """(mean return per row, publication effect per row), both in bps.

    "varying" scales the sample-end fall linearly with the rank of the sample-end year, from
    0.5 (earliest cohort) to 1.5 (latest); "varying_reversed" runs the other way and is a
    sensitivity check that does not enter the choice.
    """
    since_end = design.mo - dec_ordinal(design.end)
    since_pub = design.mo - dec_ordinal(design.pub)
    ends, rank = np.unique(design.end, return_inverse=True)
    scale = 0.5 + rank / max(ends.size - 1, 1)
    if case.hetero == "equal":
        mult = np.ones(design.n)
    elif case.hetero == "varying":
        mult = scale
    elif case.hetero == "varying_reversed":
        mult = 2.0 - scale
    else:
        raise StatsInputError(f"unknown heterogeneity {case.hetero!r}")
    fall = END_EFFECT * mult * np.minimum(since_end / case.ramp, 1.0)
    if case.publication == "zero":
        pub = np.zeros(design.n)
    elif case.publication == "constant":
        pub = np.full(design.n, PUB_EFFECT)
    elif case.publication == "growing":
        pub = PUB_EFFECT * np.minimum(since_pub / PUB_WINDOW_MONTHS, 1.0)
    else:
        raise StatsInputError(f"unknown publication path {case.publication!r}")
    pub = np.where(design.treated, pub, 0.0)
    return np.asarray(fall + pub), np.asarray(pub)


def simulate_noise(
    design: Design, reps: int, rng: np.random.Generator, sd: float, corr: float
) -> FloatArray:
    """(n, reps) returns noise: one common shock per month, the rest independent."""
    months = np.unique(design.mo, return_inverse=True)[1]
    common = rng.standard_normal((int(months.max()) + 1, reps))
    own = rng.standard_normal((design.n, reps))
    return np.asarray(sd * (np.sqrt(corr) * common[months] + np.sqrt(1 - corr) * own))


def simulate(
    design: Design,
    weights: dict[str, FloatArray],
    imputer: Imputer,
    cases: Sequence[Case],
    *,
    reps: int,
    flips: int,
    seed: int,
    sd: float = SIM_SD,
    corr: float = SIM_CORR,
) -> pd.DataFrame:
    """Bias, spread and rejection rate of each estimator in each case, in bps.

    Bias and sd are exact (the estimators are linear in returns). Rejection rates of the 5%
    test of a zero effect come from `reps` draws shared by all cases and estimators.
    """
    rng = np.random.default_rng(seed)
    noise = simulate_noise(design, reps, rng, sd, corr)
    noise_resid = imputer.residuals(noise)
    means = [case_means(design, c) for c in cases]
    mu = np.column_stack([m for m, _ in means])
    mu_resid = imputer.residuals(mu)
    months = np.unique(design.mo, return_inverse=True)[1]
    n_years = np.unique(design.mo // 12).size
    signs = rng.choice((-1.0, 1.0), size=(flips, n_years))
    rows = []
    for name, v in weights.items():
        base = {lo: scores(design, v, noise_resid, leave_out=lo) for lo in (False, True)}
        fixed = {lo: scores(design, v, mu_resid, leave_out=lo) for lo in (False, True)}
        month_sum = np.bincount(months, weights=v)
        exact_sd = sd * np.sqrt((1 - corr) * (v**2).sum() + corr * (month_sum**2).sum())
        draws = v @ noise
        used = np.flatnonzero(v)
        cross = {lo: _row_cross(design, v, used, noise_resid, mu_resid, lo) for lo in (False, True)}
        for j, (case, (mean, pub)) in enumerate(zip(cases, means, strict=True)):
            expected = float(v @ mean)
            truth = float(v[design.treated] @ pub[design.treated])
            est = expected + draws
            out: dict[str, object] = {
                "estimator": name,
                "case": case.name,
                "publication_path": case.publication,
                "sample_end_ramp_months": case.ramp,
                "heterogeneity": case.hetero,
                "truth_bps": truth,
                "bias_bps": expected - truth,
                "sd_bps": float(exact_sd),
                "rmse_bps": float(np.hypot(expected - truth, exact_sd)),
                "mc_mean_bias_bps": float(est.mean() - truth),
                "mc_sd_bps": float(est.std(ddof=1)),
                "reps": reps,
            }
            for lo, tag in ((False, ""), (True, "_leave_out")):
                total = _shifted(base[lo], fixed[lo], cross[lo], j)
                var, bad, df = two_way_variance(total)
                crit = float(sps.t.ppf(0.5 + LEVEL / 2, df))
                reject = np.abs(est) > crit * np.sqrt(var)
                out[f"rejects_zero{tag}"] = float(reject.mean())
                out[f"mean_se_bps{tag}"] = float(np.sqrt(var).mean())
                out[f"fallback_share{tag}"] = float(bad.mean())
                if not lo:
                    flip = sign_flip_p(est, total.year, signs)
                    out["rejects_zero_sign_flip"] = float((flip <= 1 - LEVEL).mean())
                    out["df"] = df
            rows.append(out)
    return pd.DataFrame(rows)


def _row_cross(
    design: Design,
    v: FloatArray,
    used: IntArray,
    noise_resid: FloatArray,
    mu_resid: FloatArray,
    leave_out: bool,
) -> FloatArray:
    """(cases, reps) cross term of the row squares of noise and mean residuals."""
    a = _adjusted(design, v, used, noise_resid, leave_out)
    b = _adjusted(design, v, used, mu_resid, leave_out)
    return np.asarray((b * (v[used] ** 2)[:, None]).T @ a)


def _adjusted(
    design: Design, v: FloatArray, used: IntArray, resid: FloatArray, leave_out: bool
) -> FloatArray:
    """Residuals on the weighted rows after the treated-row adjustment used in ``scores``."""
    unit = pd.factorize(design.unit[used], sort=True)[0]
    w = v[used]
    e = resid[used].copy()
    hit = design.treated[used]
    by_unit = _group_matrix(unit[hit], w[hit])
    v_i = np.asarray(by_unit.sum(axis=1)).ravel()
    tau_bar = (v_i[:, None] * np.asarray(by_unit @ e[hit])).sum(axis=0) / (v_i**2).sum()
    e[hit] -= tau_bar
    if leave_out:
        share = v_i**2 / (v_i**2).sum()
        if np.any(share[unit[hit]] >= 1):
            raise StatsInputError("leave-out needs more than one treated predictor")
        e[hit] /= (1.0 - share[unit[hit]])[:, None]
    return e


def _shifted(noise: Scores, mean: Scores, cross: FloatArray, j: int) -> Scores:
    """Scores of noise plus case j's mean, without recomputing the noise part."""
    return Scores(
        noise.unit + mean.unit[:, [j]],
        noise.month + mean.month[:, [j]],
        noise.row_squares + 2 * cross[j] + mean.row_squares[j],
        noise.year + mean.year[:, [j]],
    )


# The criteria of Amendment 1, in order.
MIN_SUPPORT_SHARE = 0.5
MAX_ABS_BIAS = 1.6
SIZE_RANGE = (0.03, 0.07)


def choose(
    results: pd.DataFrame, support: dict[str, int], stack_treated: int, candidates: Sequence[str]
) -> pd.DataFrame:
    """Apply the four criteria in order to the candidates.

    Inputs: results from ``simulate`` (cases of the plan only); support, treated predictors
    each estimator supports among the stack's; stack_treated, the stack's treated predictors.
    Criterion 2 is the largest absolute bias over all cases; 3 must hold in every zero-effect
    case; 4 is the root of the mean squared RMSE over all cases. If none passes, the candidate
    with the smallest largest bias is selected and labelled failed.
    """
    rows = []
    for name, part in results.groupby("estimator", sort=False):
        size = part.loc[part["publication_path"] == "zero", "rejects_zero"]
        row: dict[str, object] = {
            "estimator": name,
            "candidate": name in candidates,
            "supported_predictors": support[str(name)],
            "stack_treated_predictors": stack_treated,
            "max_abs_bias_bps": float(part["bias_bps"].abs().max()),
            "min_rejection_at_zero": float(size.min()),
            "max_rejection_at_zero": float(size.max()),
            "n_zero_cases_outside_3_to_7pct": int((~size.between(*SIZE_RANGE)).sum()),
            "pooled_rmse_bps": float(np.sqrt((part["rmse_bps"] ** 2).mean())),
        }
        row["pass_1_support"] = support[str(name)] >= MIN_SUPPORT_SHARE * stack_treated
        row["pass_2_bias"] = float(part["bias_bps"].abs().max()) <= MAX_ABS_BIAS
        row["pass_3_size"] = bool(size.between(*SIZE_RANGE).all())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["passes_all"] = out[["pass_1_support", "pass_2_bias", "pass_3_size"]].all(axis=1)
    passing = out["candidate"].astype(bool) & out["passes_all"].astype(bool)
    pool = out[passing] if passing.any() else out[out["candidate"]]
    key = "pooled_rmse_bps" if passing.any() else "max_abs_bias_bps"
    best = pool.sort_values(key).iloc[0]["estimator"]
    out["selected"] = out["estimator"] == best
    out["selection_failed_label"] = out["selected"] & (not passing.any())
    return out
