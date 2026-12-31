"""Calendar time (task A5) and imprecise dates (task A7), post-registration.

Thin layer over ``csa.revision.windows2`` and ``csa.revision.contrast``: no new estimator for
the regressions themselves. What is new here is an exact split of the gap between a
single-break-year model and the model with month effects.

The two models are nested (a break dummy is a sum of month dummies), so with z_Q the post-sample
indicator partialled on the break model's other regressors and z_P the same on the month-effects
model's, z_P is a projection of z_Q and

    b_Q = s * b_P + (1 - s) * b_cross,   s = |z_P|^2 / |z_Q|^2

where b_cross uses only z_Q - z_P, the comparison across calendar months that month effects
remove. All returns are monthly decimals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from csa.errors import StatsInputError
from csa.revision.contrast import Absorber, ContrastFit, fit_contrast
from csa.revision.decay_models import month_ordinal
from csa.revision.windows2 import apply_version, label_four_windows

FloatArray = NDArray[np.float64]
Term = Literal["b1", "b2_minus_b1"]
FE: Final = ("none", "anomaly", "month", "both")
CLUSTERINGS: Final = ("month", "two-way")
TERMS: Final[tuple[Term, ...]] = ("b1", "b2_minus_b1")
DATE_FIELDS: Final = ("year", "sample_end_year")
MIN_MONTHS: Final = 12


def dropped_panel(long: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """The main-version panel (pre-start months dropped) with a ``window`` label.

    Inputs: long with columns anomaly, date, ret (monthly decimals); meta as in
    ``label_four_windows``. Output: ``apply_version(..., "dropped")`` plus window, one of
    in_sample, post_sample, post_publication.
    """
    panel = apply_version(label_four_windows(long[["anomaly", "date", "ret"]], meta), "dropped")
    panel["window"] = np.select(
        [panel["post_publication"], panel["post_sample"]],
        ["post_publication", "post_sample"],
        default="in_sample",
    )
    return panel


def recode(panel: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the integer codes a and m after rows were removed, so they have no gaps."""
    out = panel.reset_index(drop=True)
    out["a"] = pd.factorize(out["anomaly"], sort=True)[0]
    out["m"] = pd.factorize(out["mo"], sort=True)[0]
    return out


def on_signals(panel: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """The panel restricted to the named predictors."""
    return recode(panel.loc[panel["anomaly"].isin(list(names))])


def on_signal_months(panel: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Rows of panel whose (anomaly, month) also appears in other."""
    keys = pd.MultiIndex.from_frame(panel[["anomaly", "mo"]])
    keep = keys.isin(pd.MultiIndex.from_frame(other[["anomaly", "mo"]]))
    return recode(panel.loc[keep])


def after_break(panel: pd.DataFrame, year: int) -> FloatArray:
    """1.0 for months after December of ``year``."""
    return np.asarray(panel["mo"].to_numpy() > month_ordinal(year), dtype=float)


def fit_spec(
    panel: pd.DataFrame, fe: str, clustering: str, break_year: int | None = None
) -> ContrastFit:
    """One decay regression, optionally with a single calendar break dummy.

    fe is "none", "anomaly", "month" or "both"; clustering is "month" or "two-way". A break
    dummy with month effects is not identified and raises StatsInputError.
    """
    if fe not in FE or clustering not in CLUSTERINGS:
        raise StatsInputError(f"unknown fixed effects {fe!r} or clustering {clustering!r}")
    effects = {
        "none": [],
        "anomaly": [panel["a"]],
        "month": [panel["m"]],
        "both": [panel["a"], panel["m"]],
    }[fe]
    clusters = [panel["m"]] if clustering == "month" else [panel["m"], panel["a"]]
    extra = None if break_year is None else {"break_after": after_break(panel, break_year)}
    return fit_contrast(
        panel["ret"].to_numpy(),
        panel["post_sample"],
        panel["post_publication"],
        clusters,
        fe=effects,
        extra=extra,
    )


# ---------------------------------------------------------------------------------------------
# Imprecise dates (A7)
# ---------------------------------------------------------------------------------------------


def shift_dates(meta: pd.DataFrame, field: str, shift: int) -> tuple[pd.DataFrame, list[str]]:
    """Move one date by ``shift`` years for every predictor.

    field is "year" (publication) or "sample_end_year". Predictors whose publication year would
    fall before their sample end year are removed. Returns (meta, skipped names).
    """
    if field not in DATE_FIELDS:
        raise StatsInputError(f"field must be one of {DATE_FIELDS}, got {field!r}")
    out = meta.copy()
    out[field] = out[field].astype(int) + shift
    bad = out["year"].astype(int) < out["sample_end_year"].astype(int)
    return out.loc[~bad].reset_index(drop=True), sorted(out.loc[bad, "signalname"])


def short_windows(panel: pd.DataFrame) -> pd.DataFrame:
    """Months per predictor in each window, with the flags A7 asks to be counted."""
    months = panel.groupby("anomaly")[["in_sample", "post_sample", "post_publication"]].sum()
    months = months.astype(int).add_prefix("n_")
    months["no_post_sample"] = months["n_post_sample"] == 0
    months["under_12_in_sample"] = months["n_in_sample"] < MIN_MONTHS
    months["under_12_post_publication"] = months["n_post_publication"] < MIN_MONTHS
    return months.reset_index()


# ---------------------------------------------------------------------------------------------
# Break dummy against month effects (A5)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BreakGap:
    """Exact split of (break-year estimate - month-effects estimate) for one term.

    b_break, b_month and b_cross are decimals a month; within_share is s in the module
    docstring. gap_se maps clustering to the standard error of the gap. rows has one line per
    panel row: z_break and z_month (partialled regressors) and gap_part, which sums to
    b_break - b_month.
    """

    term: Term
    b_break: float
    b_month: float
    b_cross: float
    within_share: float
    gap_se: dict[str, float]
    rows: pd.DataFrame


def _partial(
    panel: pd.DataFrame, absorber: Absorber, term: Term
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """(window dummies, y) residualised on the fixed effects, and the FWL regressor for term."""
    ps = panel["post_sample"].to_numpy(dtype=float)
    pp = panel["post_publication"].to_numpy(dtype=float)
    # With post-any and post-publication as regressors, the second coefficient is b2 - b1.
    cols = [ps, pp] if term == "b1" else [ps + pp, pp]
    x = absorber.transform(np.column_stack(cols))
    y = absorber.transform(panel["ret"].to_numpy())
    pos = 0 if term == "b1" else 1
    other = x[:, 1 - pos]
    z = x[:, pos] - other * (other @ x[:, pos]) / (other @ other)
    return x, y, z


def _influence(x: FloatArray, y: FloatArray, z: FloatArray) -> FloatArray:
    """Each row's contribution to the sampling error of the coefficient that z identifies."""
    resid = y - x @ np.linalg.solve(x.T @ x, x.T @ y)
    return np.asarray(z * resid / (z @ z))


def _clustered_variance(part: FloatArray, groups: NDArray[np.int64], n: int) -> float:
    codes = np.unique(groups, return_inverse=True)[1]
    sums = np.bincount(codes, weights=part)
    g = sums.size
    # CR1 with the two window slopes charged, as in csa.revision.contrast.
    return float(sums @ sums * g / (g - 1) * (n - 1) / (n - 2))


def break_gap(panel: pd.DataFrame, break_year: int, *, anomaly_fe: bool, term: Term) -> BreakGap:
    """Compare the break-year model with the month-effects model for b1 or b2 - b1.

    anomaly_fe False compares "pooled plus break" with "month effects"; True compares "anomaly
    effects plus break" with "anomaly and month effects".
    """
    if term not in TERMS:
        raise StatsInputError(f"unknown term {term!r}")
    after = after_break(panel, break_year)
    units = [panel["a"]] if anomaly_fe else []
    q = Absorber([*units, after], len(panel))
    p = Absorber([*units, panel["m"]], len(panel))
    xq, yq, zq = _partial(panel, q, term)
    xp, yp, zp = _partial(panel, p, term)
    b_q, b_p = float(zq @ yq / (zq @ zq)), float(zp @ yp / (zp @ zp))
    cross = zq - zp
    b_cross = float(cross @ panel["ret"].to_numpy() / (cross @ cross))
    share = float((zp @ zp) / (zq @ zq))
    # What month effects would absorb: the return net of the month-model slopes, seen through
    # the break model's own fixed effects.
    pos = 0 if term == "b1" else 1
    slopes_p = np.linalg.solve(xp.T @ xp, xp.T @ yp)
    ps = panel["post_sample"].to_numpy(dtype=float)
    pp = panel["post_publication"].to_numpy(dtype=float)
    raw = np.column_stack([ps, pp] if term == "b1" else [ps + pp, pp])
    r = q.transform(panel["ret"].to_numpy() - raw @ slopes_p)
    weight = np.linalg.solve(xq.T @ xq, (xq - xp).T)[pos]
    gap_part = weight * r
    diff = _influence(xq, yq, zq) - _influence(xp, yp, zp)
    month, unit = panel["m"].to_numpy(), panel["a"].to_numpy()
    n = len(panel)
    by_month = _clustered_variance(diff, month, n)
    pair = month * (int(unit.max()) + 1) + unit
    two_way = by_month + _clustered_variance(diff, unit, n) - _clustered_variance(diff, pair, n)
    se = {
        "month": float(np.sqrt(by_month)),
        "two-way": float(np.sqrt(two_way)) if two_way > 0 else float("nan"),
    }
    rows = panel[["anomaly", "mo", "window"]].assign(z_break=zq, z_month=zp, gap_part=gap_part)
    return BreakGap(term, b_q, b_p, b_cross, share, se, rows)


def gap_by_year(gap: BreakGap) -> pd.DataFrame:
    """Per calendar year: share of identifying variation in each model and share of the gap.

    share_z2_break and share_z2_month sum to one; gap_part sums to b_break - b_month.
    """
    rows = gap.rows.assign(
        year=1970 + gap.rows["mo"] // 12,
        z2_break=gap.rows["z_break"] ** 2,
        z2_month=gap.rows["z_month"] ** 2,
    )
    out = rows.groupby("year")[["z2_break", "z2_month", "gap_part"]].sum()
    out["share_z2_break"] = out.pop("z2_break") / rows["z2_break"].sum()
    out["share_z2_month"] = out.pop("z2_month") / rows["z2_month"].sum()
    return out.reset_index()


def calendar_means(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows, predictors and mean return (decimals) per calendar year and window."""
    year = (1970 + panel["mo"] // 12).rename("year")
    grouped = panel.groupby([year, panel["window"]])
    out = grouped.agg(n_obs=("ret", "size"), n_signals=("anomaly", "nunique"), mean=("ret", "mean"))
    return out.reset_index()


def overlap(panel: pd.DataFrame, break_year: int) -> pd.DataFrame:
    """Predictor-months and mean return by window on each side of a break, with correlations."""
    after = after_break(panel, break_year)
    rows = []
    for window in ("in_sample", "post_sample", "post_publication"):
        flag = panel[window].to_numpy(dtype=float)
        corr = float(np.corrcoef(flag, after)[0, 1])
        for side, value in (("up_to_break", 0.0), ("after_break", 1.0)):
            ret = panel.loc[(flag == 1) & (after == value), "ret"]
            rows.append(
                {
                    "break_year": break_year,
                    "window": window,
                    "side": side,
                    "n_obs": len(ret),
                    "share_of_window": len(ret) / flag.sum(),
                    "mean": float(ret.mean()) if len(ret) else float("nan"),
                    "corr_window_with_after": corr,
                }
            )
    return pd.DataFrame(rows)
