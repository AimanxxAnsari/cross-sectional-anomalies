"""Post-registration decay models: is the post-publication drop publication or the calendar era?

All models run on the registered H1 sample (the 208 H2-family anomalies, months up to 2023-12,
filtered as in scripts/run_registered.py). Model 1 is the registered pooled regression
``ret = a + b_s PostSample + b_p PostPublication + e`` with one common intercept, clustered by
month, and must reproduce results/h1_decay_pooled.csv. Every other model changes one thing
about it. Returns are monthly decimals; coefficients are reported in bps a month.

Conventions kept from ``csa.stats.decay``: in-sample up to December of the sample end year,
post-sample up to December of the publication year, post-publication from the next January.
Standard errors come from statsmodels cluster-robust covariance (CR1 small-sample factor,
G/(G-1) * (N-1)/(N-k)); with absorbed fixed effects k counts only the slope terms, so the
fixed-effect degrees of freedom are not charged. P-values use a t reference with
(smallest cluster count - 1) degrees of freedom, as the registered code does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.revision.panel import labelled
from csa.stats import newey_west_mean

BPS = 1e4
ERAS: tuple[tuple[str, int, int], ...] = (
    ("before_1995", 0, 1994),
    ("1995_2004", 1995, 2004),
    ("2005_2014", 2005, 2014),
    ("2015_2023", 2015, 2023),
)
TREND_ORIGIN_YEAR = 2000.0


def month_ordinal(year: int, month: int = 12) -> int:
    """Period ordinal (months since 1970-01) of a calendar month."""
    return (year - 1970) * 12 + (month - 1)


# ---------------------------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------------------------


def filter_h1_sample(lab: pd.DataFrame, min_obs: int = REGISTERED.decay_min_obs) -> pd.DataFrame:
    """Keep anomalies with at least min_obs in-sample and post-publication months.

    Same rule as scripts/run_registered.py::filter_h1_sample, applied to a labelled panel.
    """
    grp = lab.groupby("anomaly")
    n_post = grp["post_publication"].sum()
    n_in = grp.size() - n_post - grp["post_sample"].sum()
    keep = n_post.index[(n_post >= min_obs) & (n_in >= min_obs)]
    return lab[lab["anomaly"].isin(keep)].reset_index(drop=True)


def build_panel(long: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """The registered H1 panel with calendar helpers.

    Columns: anomaly, date, ret, month, post_sample, post_publication, plus mo (month
    ordinal), year, a (anomaly code), m (month code), window ('in_sample', 'post_sample' or
    'post_publication'), and the anomaly's sample-end and publication month ordinals
    (end_ord, pub_ord).
    """
    lab = filter_h1_sample(labelled(long, windows))
    bounds = windows.set_index("anomaly")
    end = pd.to_datetime(bounds["sample_end"]).dt.to_period("M").map(lambda p: p.ordinal)
    pub = pd.to_datetime(bounds["publication_date"]).dt.to_period("M").map(lambda p: p.ordinal)
    lab["mo"] = lab["month"].map(lambda p: p.ordinal).astype(int)
    lab["year"] = 1970 + lab["mo"] // 12
    lab["end_ord"] = lab["anomaly"].map(end).astype(int)
    lab["pub_ord"] = lab["anomaly"].map(pub).astype(int)
    lab["a"] = pd.factorize(lab["anomaly"])[0]
    lab["m"] = pd.factorize(lab["mo"])[0]
    lab["window"] = np.where(
        lab["post_publication"],
        "post_publication",
        np.where(lab["post_sample"], "post_sample", "in_sample"),
    )
    return lab.sort_values(["anomaly", "mo"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Regression helpers
# ---------------------------------------------------------------------------------------------


def demean(values: np.ndarray, groups: Sequence[np.ndarray], tol: float = 1e-12) -> np.ndarray:
    """Remove group means for one or two sets of groups (alternating projections).

    values: (n,) or (n, k) float array. groups: integer codes per row, one array per set of
    fixed effects. With two sets the loop repeats until the largest change is below tol, which
    is the exact within transformation for an unbalanced panel.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        return demean(x[:, None], groups, tol)[:, 0]
    out = x.copy()
    for _ in range(1000):
        change = 0.0
        for g in groups:
            counts = np.bincount(g).astype(float)
            for j in range(out.shape[1]):
                means = np.bincount(g, weights=out[:, j]) / counts
                out[:, j] -= means[g]
                change = max(change, float(np.abs(means).max()))
        if len(groups) == 1 or change < tol:
            return out
    raise StatsInputError("two-way demeaning did not converge")


@dataclass(frozen=True)
class Fit:
    """Coefficients, standard errors and t of one cluster-robust OLS, plus counts."""

    params: dict[str, float]
    bse: dict[str, float]
    tvalues: dict[str, float]
    df: float
    n_obs: int
    n_clusters: int


def cluster_fit(
    y: np.ndarray,
    x: pd.DataFrame,
    clusters: Sequence[np.ndarray],
    *,
    constant: bool,
) -> Fit:
    """OLS of y on x with cluster-robust errors (one set of clusters, or two for two-way)."""
    design = sm.add_constant(x.astype(float), has_constant="add") if constant else x.astype(float)
    groups = clusters[0] if len(clusters) == 1 else np.column_stack(list(clusters))
    fit = sm.OLS(np.asarray(y, dtype=float), design).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    names = list(design.columns)
    n_clusters = min(int(np.unique(c).size) for c in clusters)
    return Fit(
        params=dict(zip(names, map(float, fit.params), strict=True)),
        bse=dict(zip(names, map(float, fit.bse), strict=True)),
        tvalues=dict(zip(names, map(float, fit.tvalues), strict=True)),
        df=float(n_clusters - 1),
        n_obs=len(design),
        n_clusters=n_clusters,
    )


def p_less(t: float, df: float) -> float:
    """One-sided p for coefficient below zero, t reference."""
    return float(sps.t.cdf(t, df))


def p_two(t: float, df: float) -> float:
    """Two-sided p, t reference."""
    return float(2.0 * sps.t.sf(abs(t), df))


def model_row(
    model_id: str,
    description: str,
    lab: pd.DataFrame,
    fit: Fit,
    *,
    fixed_effects: str,
    clustering: str,
    break_year: float = math.nan,
    trend: bool = False,
    extra_term: str = "",
    note: str = "",
) -> dict[str, object]:
    """One tidy row for results/revision_decay_models.csv (coefficients in bps a month)."""
    t = fit.tvalues["post_publication"]
    row: dict[str, object] = {
        "model_id": model_id,
        "description": description,
        "fixed_effects": fixed_effects,
        "clustering": clustering,
        "break_year": break_year,
        "linear_trend": trend,
        "coef_bps": fit.params["post_publication"] * BPS,
        "se_bps": fit.bse["post_publication"] * BPS,
        "t": t,
        "p_less": p_less(t, fit.df),
        "p_two_sided": p_two(t, fit.df),
        "df": fit.df,
        "post_sample_coef_bps": fit.params["post_sample"] * BPS,
        "post_sample_t": fit.tvalues["post_sample"],
        "extra_term": extra_term,
        "extra_coef_bps": math.nan,
        "extra_se_bps": math.nan,
        "extra_t": math.nan,
        "extra_p_two_sided": math.nan,
        "n_obs": fit.n_obs,
        "n_anomalies": int(lab["anomaly"].nunique()),
        "n_months": int(lab["mo"].nunique()),
        "n_clusters": fit.n_clusters,
        "note": note,
        "label": "post-registration",
    }
    if extra_term:
        row["extra_coef_bps"] = fit.params[extra_term] * BPS
        row["extra_se_bps"] = fit.bse[extra_term] * BPS
        row["extra_t"] = fit.tvalues[extra_term]
        row["extra_p_two_sided"] = p_two(fit.tvalues[extra_term], fit.df)
    return row


def _clusters(lab: pd.DataFrame, kind: str) -> list[np.ndarray]:
    if kind == "month":
        return [lab["m"].to_numpy()]
    if kind == "two-way":
        return [lab["m"].to_numpy(), lab["a"].to_numpy()]
    raise StatsInputError(f"unknown clustering {kind!r}")


_CLUSTER_LABEL = {"month": "month", "two-way": "month and anomaly"}


def fit_pooled(
    lab: pd.DataFrame,
    *,
    cluster: str = "month",
    fe: str = "none",
    extra: pd.DataFrame | None = None,
) -> Fit:
    """Pooled decay regression with optional anomaly / month / both fixed effects.

    fe: 'none' (common constant, the registered model), 'anomaly', 'month' or 'both'. With any
    fixed effect the constant is absorbed. extra: additional regressors, one column each.
    """
    x = lab[["post_sample", "post_publication"]].astype(float)
    if extra is not None:
        x = pd.concat([x, extra.astype(float)], axis=1)
    y = lab["ret"].to_numpy(dtype=float)
    if fe == "none":
        return cluster_fit(y, x, _clusters(lab, cluster), constant=True)
    codes = {"anomaly": [lab["a"].to_numpy()], "month": [lab["m"].to_numpy()]}
    codes["both"] = codes["anomaly"] + codes["month"]
    if fe not in codes:
        raise StatsInputError(f"unknown fixed effects {fe!r}")
    dm = demean(np.column_stack([y, x.to_numpy()]), codes[fe])
    xd = pd.DataFrame(dm[:, 1:], columns=x.columns, index=lab.index)
    return cluster_fit(dm[:, 0], xd, _clusters(lab, cluster), constant=False)


def run_models(lab: pd.DataFrame) -> pd.DataFrame:
    """Models 1 to 5: registered, clustering, fixed effects, calendar breaks, linear trend."""
    rows: list[dict[str, object]] = []
    for model_id, desc, cluster, fe in (
        ("1", "Registered pooled regression (common intercept)", "month", "none"),
        ("2a", "Clustering: month", "month", "none"),
        ("2b", "Clustering: month and anomaly", "two-way", "none"),
        ("3a1", "Anomaly fixed effects", "month", "anomaly"),
        ("3a2", "Anomaly fixed effects", "two-way", "anomaly"),
        ("3b1", "Month fixed effects", "month", "month"),
        ("3b2", "Month fixed effects", "two-way", "month"),
        ("3c1", "Anomaly and month fixed effects", "month", "both"),
        ("3c2", "Anomaly and month fixed effects", "two-way", "both"),
    ):
        fit = fit_pooled(lab, cluster=cluster, fe=fe)
        rows.append(
            model_row(
                model_id,
                desc,
                lab,
                fit,
                fixed_effects=fe,
                clustering=_CLUSTER_LABEL[cluster],
            )
        )
    for year in range(1995, 2011):
        brk = pd.DataFrame({"break_after": (lab["mo"] > month_ordinal(year)).astype(float)})
        fit = fit_pooled(lab, extra=brk)
        rows.append(
            model_row(
                f"4_{year}",
                f"Model 1 plus a dummy for months after December {year}",
                lab,
                fit,
                fixed_effects="none",
                clustering="month",
                break_year=float(year),
                extra_term="break_after",
            )
        )
    trend = pd.DataFrame({"trend_per_year": lab["mo"] / 12.0 + 1970.0 - TREND_ORIGIN_YEAR})
    fit = fit_pooled(lab, extra=trend)
    rows.append(
        model_row(
            "5",
            "Model 1 plus a linear calendar-time trend (per year, origin 2000)",
            lab,
            fit,
            fixed_effects="none",
            clustering="month",
            trend=True,
            extra_term="trend_per_year",
            note="extra coefficient is bps a month per year",
        )
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 6. Means by window and era
# ---------------------------------------------------------------------------------------------


def era_of(year: pd.Series) -> pd.Series:
    """Era label for calendar years."""
    out = pd.Series("", index=year.index, dtype=object)
    for name, lo, hi in ERAS:
        out[(year >= lo) & (year <= hi)] = name
    return out


def _mean_cluster(sub: pd.DataFrame) -> tuple[float, float]:
    ones = pd.DataFrame(index=sub.index)
    fit = cluster_fit(sub["ret"].to_numpy(), ones, [sub["m"].to_numpy()], constant=True)
    return fit.params["const"] * BPS, fit.bse["const"] * BPS


def era_means(lab: pd.DataFrame) -> pd.DataFrame:
    """Pooled mean return by window, crossed with era (and an 'all' era), month-clustered se.

    Also reports, per era, the post-publication minus in-sample difference (the regression of
    return on a post-publication dummy among those two windows), which is the within-era
    decay.
    """
    lab = lab.assign(era=era_of(lab["year"]))
    rows: list[dict[str, object]] = []
    eras = [("all", None), *[(e[0], e[0]) for e in ERAS]]
    for era_name, era_key in eras:
        sub_era = lab if era_key is None else lab[lab["era"] == era_key]
        for window in ("in_sample", "post_sample", "post_publication"):
            sub = sub_era[sub_era["window"] == window]
            if len(sub) < 2:
                rows.append(_era_row(era_name, window, math.nan, math.nan, sub))
                continue
            mean, se = _mean_cluster(sub)
            rows.append(_era_row(era_name, window, mean, se, sub))
        both = sub_era[sub_era["window"].isin(["in_sample", "post_publication"])]
        if both["window"].nunique() == 2:
            dummy = pd.DataFrame(
                {"post_publication": (both["window"] == "post_publication").astype(float)}
            )
            fit = cluster_fit(both["ret"].to_numpy(), dummy, [both["m"].to_numpy()], constant=True)
            t = fit.tvalues["post_publication"]
            row = _era_row(
                era_name,
                "post_publication_minus_in_sample",
                fit.params["post_publication"] * BPS,
                fit.bse["post_publication"] * BPS,
                both,
            )
            row["t"] = t
            rows.append(row)
        else:
            rows.append(
                _era_row(era_name, "post_publication_minus_in_sample", math.nan, math.nan, both)
            )
    out = pd.DataFrame(rows)
    out["label"] = "post-registration"
    return out


def _era_row(era: str, window: str, mean: float, se: float, sub: pd.DataFrame) -> dict[str, object]:
    return {
        "era": era,
        "window": window,
        "mean_bps": mean,
        "se_bps": se,
        "t": mean / se if se and not math.isnan(se) else math.nan,
        "n_obs": len(sub),
        "n_anomalies": int(sub["anomaly"].nunique()) if len(sub) else 0,
        "n_months": int(sub["mo"].nunique()) if len(sub) else 0,
    }


# ---------------------------------------------------------------------------------------------
# 7. Same-month comparison
# ---------------------------------------------------------------------------------------------


def same_month_series(lab: pd.DataFrame, control: str) -> pd.DataFrame:
    """Monthly mean of published anomalies minus the mean of a not-yet-published group.

    control 'post_sample': past their sample end, not yet published (the registered contrast).
    control 'unpublished': in-sample or post-sample, that is everything not yet published.
    Months with either group empty are dropped. Returns month ordinal, difference (decimal),
    and group sizes.
    """
    if control == "post_sample":
        ctl = lab["window"] == "post_sample"
    elif control == "unpublished":
        ctl = lab["window"] != "post_publication"
    else:
        raise StatsInputError(f"unknown control {control!r}")
    pub = lab["window"] == "post_publication"
    g_pub = lab[pub].groupby("mo")["ret"].agg(["mean", "size"]).add_suffix("_pub")
    g_ctl = lab[ctl].groupby("mo")["ret"].agg(["mean", "size"]).add_suffix("_ctl")
    both = g_pub.join(g_ctl, how="inner")
    return pd.DataFrame(
        {
            "mo": both.index.to_numpy(),
            "diff": (both["mean_pub"] - both["mean_ctl"]).to_numpy(),
            "n_pub": both["size_pub"].to_numpy(),
            "n_ctl": both["size_ctl"].to_numpy(),
        }
    )


def same_month_table(lab: pd.DataFrame) -> pd.DataFrame:
    """Same-month comparison, whole sample and by era, with a Newey-West t on the series."""
    rows: list[dict[str, object]] = []
    for control, desc in (
        ("post_sample", "published minus not yet published and past sample end"),
        ("unpublished", "published minus all not yet published (in-sample or post-sample)"),
    ):
        series = same_month_series(lab, control)
        years = 1970 + series["mo"] // 12
        for era_name, lo, hi in (("all", 0, 9999), *ERAS):
            s = series[(years >= lo) & (years <= hi)]
            rows.append(_same_month_row(control, desc, era_name, s))
    out = pd.DataFrame(rows)
    out["label"] = "post-registration"
    return out


def _same_month_row(control: str, desc: str, era: str, s: pd.DataFrame) -> dict[str, object]:
    row: dict[str, object] = {
        "contrast": control,
        "description": desc,
        "era": era,
        "mean_diff_bps": math.nan,
        "se_bps": math.nan,
        "t": math.nan,
        "p_less": math.nan,
        "p_two_sided": math.nan,
        "lags": math.nan,
        "n_months": len(s),
        "mean_n_published": float(s["n_pub"].mean()) if len(s) else math.nan,
        "mean_n_control": float(s["n_ctl"].mean()) if len(s) else math.nan,
        "first_month": str(pd.Period(ordinal=int(s["mo"].min()), freq="M")) if len(s) else "",
        "last_month": str(pd.Period(ordinal=int(s["mo"].max()), freq="M")) if len(s) else "",
        "note": "",
    }
    if len(s) < 24:
        row["note"] = "fewer than 24 months, not estimated"
        return row
    res = newey_west_mean(
        s["diff"].to_numpy(),
        periods_per_year=REGISTERED.periods_per_year,
        alternative="less",
        distribution="t",
    )
    df = res.n - 1.0
    row.update(
        mean_diff_bps=res.mean * BPS,
        se_bps=res.se * BPS,
        t=res.t,
        p_less=res.p_value,
        p_two_sided=p_two(res.t, df),
        lags=res.lags,
    )
    return row


# ---------------------------------------------------------------------------------------------
# 8. Permutation of publication dates
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FastDecay:
    """Pooled registered regression on cached arrays, for the permutation loop."""

    ret: np.ndarray
    mo: np.ndarray
    a: np.ndarray
    m: np.ndarray
    end_ord: np.ndarray
    n_anomalies: int
    n_clusters: int

    @staticmethod
    def from_panel(lab: pd.DataFrame) -> FastDecay:
        """Cache arrays from the registered panel."""
        end_by_a = lab.groupby("a")["end_ord"].first().to_numpy()
        return FastDecay(
            ret=lab["ret"].to_numpy(dtype=float),
            mo=lab["mo"].to_numpy(),
            a=lab["a"].to_numpy(),
            m=lab["m"].to_numpy(),
            end_ord=end_by_a,
            n_anomalies=int(lab["a"].nunique()),
            n_clusters=int(lab["m"].nunique()),
        )

    def estimate(self, pub_ord: np.ndarray) -> tuple[float, float]:
        """Post-publication coefficient (decimal) and month-clustered t for given pub months.

        pub_ord: publication month ordinal per anomaly code. Same CR1 factor as statsmodels.
        """
        p = pub_ord[self.a]
        e = self.end_ord[self.a]
        ps = ((self.mo > e) & (self.mo <= p)).astype(float)
        pp = (self.mo > p).astype(float)
        x = np.column_stack([np.ones_like(ps), ps, pp])
        xtx_inv = np.linalg.inv(x.T @ x)
        beta = xtx_inv @ (x.T @ self.ret)
        resid = self.ret - x @ beta
        scores = np.column_stack(
            [
                np.bincount(self.m, weights=x[:, j] * resid, minlength=self.n_clusters)
                for j in range(3)
            ]
        )
        meat = scores.T @ scores
        n, k, g = len(self.ret), 3, self.n_clusters
        scale = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
        cov = scale * (xtx_inv @ meat @ xtx_inv)
        return float(beta[2]), float(beta[2] / math.sqrt(cov[2, 2]))


def draw_publication_years(
    end_years: np.ndarray, pub_years: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Reassign the observed publication years across anomalies, never before a sample end.

    Anomalies are handled from the latest sample end to the earliest (ties in random order).
    Each takes a random remaining publication year that is at or after its sample end. The
    eligible sets are nested, so this never gets stuck when the actual assignment is valid.
    Returns the new publication year per anomaly (same order as end_years); the multiset of
    years is unchanged.
    """
    n = len(end_years)
    order = np.lexsort((rng.random(n), -end_years))
    remaining = sorted(int(y) for y in pub_years)
    out = np.empty(n, dtype=int)
    for idx in order:
        lo = int(np.searchsorted(remaining, end_years[idx], side="left"))
        if lo >= len(remaining):
            raise StatsInputError("no publication year left at or after a sample end")
        pick = lo + int(rng.integers(0, len(remaining) - lo))
        out[idx] = remaining.pop(pick)
    return out


def permutation_test(
    lab: pd.DataFrame, n_perm: int = 1000, seed: int = 20261227
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Permute publication years across anomalies and rerun model 1 each time.

    Returns (draws, summary). draws has one row per permutation with the post-publication
    coefficient (bps) and t. summary holds the actual coefficient and the share of permuted
    coefficients at or below it, with and without the +1 finite-sample correction.
    """
    fast = FastDecay.from_panel(lab)
    first = lab.groupby("a").first()
    end_year = (1970 + first["end_ord"] // 12).to_numpy()
    pub_year = (1970 + first["pub_ord"] // 12).to_numpy()
    actual_b, actual_t = fast.estimate(first["pub_ord"].to_numpy())
    rng = np.random.default_rng(seed)
    coefs = np.empty(n_perm)
    ts = np.empty(n_perm)
    for i in range(n_perm):
        new_years = draw_publication_years(end_year, pub_year, rng)
        pub_ord = np.array([month_ordinal(int(y)) for y in new_years])
        b, t = fast.estimate(pub_ord)
        coefs[i], ts[i] = b, t
    draws = pd.DataFrame({"draw": np.arange(n_perm), "coef_bps": coefs * BPS, "t": ts})
    share = float((coefs <= actual_b).mean())
    summary = {
        "actual_coef_bps": actual_b * BPS,
        "actual_t": actual_t,
        "n_perm": float(n_perm),
        "share_at_or_below": share,
        "share_at_or_below_plus1": float((1 + (coefs <= actual_b).sum()) / (n_perm + 1)),
        "perm_mean_bps": float(coefs.mean() * BPS),
        "perm_sd_bps": float(coefs.std(ddof=1) * BPS),
        "perm_p05_bps": float(np.quantile(coefs, 0.05) * BPS),
        "perm_p50_bps": float(np.quantile(coefs, 0.5) * BPS),
        "perm_p95_bps": float(np.quantile(coefs, 0.95) * BPS),
        "perm_min_bps": float(coefs.min() * BPS),
        "perm_max_bps": float(coefs.max() * BPS),
        "seed": float(seed),
    }
    return draws, summary


# ---------------------------------------------------------------------------------------------
# 9. Stacked design
# ---------------------------------------------------------------------------------------------

STACK_MONTHS = 60


def build_stack(lab: pd.DataFrame, control: str, months: int = STACK_MONTHS) -> pd.DataFrame:
    """Stack one sub-experiment per publication year.

    Treated: anomalies published that year, in the `months` months up to and including the
    publication month (pre) and the `months` months after it (post). Controls: other anomalies
    not yet published in the same calendar months, either past their sample end
    ('post_sample') or any not-yet-published anomaly ('unpublished'). Cells (cohort x month)
    without both a treated and a control row are dropped. Columns: cohort, cell, treated,
    treated_post, ret, anomaly, a, m.
    """
    if control not in ("post_sample", "unpublished"):
        raise StatsInputError(f"unknown control {control!r}")
    unpub = lab["mo"] <= lab["pub_ord"]
    ctl_ok = unpub & (lab["mo"] > lab["end_ord"]) if control == "post_sample" else unpub
    pub_year = 1970 + lab["pub_ord"] // 12
    parts = []
    for cohort in sorted(pub_year.unique()):
        p = month_ordinal(int(cohort))
        win = (lab["mo"] >= p - months + 1) & (lab["mo"] <= p + months)
        treated = lab[win & (pub_year == cohort)]
        ctrl = lab[win & (pub_year != cohort) & ctl_ok]
        if treated.empty or ctrl.empty:
            continue
        t_rows = treated.assign(treated=1.0, treated_post=(treated["mo"] > p).astype(float))
        c_rows = ctrl.assign(treated=0.0, treated_post=0.0)
        both = pd.concat([t_rows, c_rows], ignore_index=True)
        both["cohort"] = int(cohort)
        cell_has_both = both.groupby("mo")["treated"].transform(lambda s: s.nunique() == 2)
        parts.append(both[cell_has_both])
    if not parts:
        raise StatsInputError("stacked design is empty")
    stack = pd.concat(parts, ignore_index=True)
    stack["cell"] = pd.factorize(
        stack["cohort"].astype(np.int64) * 100_000 + stack["mo"].astype(np.int64)
    )[0]
    keep = ["cohort", "cell", "treated", "treated_post", "ret", "anomaly", "a", "m", "mo"]
    out: pd.DataFrame = stack[keep]
    return out


def stacked_rows(lab: pd.DataFrame) -> pd.DataFrame:
    """Stacked design rows for both control definitions and both clusterings."""
    rows: list[dict[str, object]] = []
    for control, desc in (
        ("post_sample", "controls: not yet published and past sample end"),
        ("unpublished", "controls: any not yet published (in-sample or post-sample)"),
    ):
        stack = build_stack(lab, control)
        x = stack[["treated", "treated_post"]]
        dm = demean(
            np.column_stack([stack["ret"].to_numpy(), x.to_numpy()]), [stack["cell"].to_numpy()]
        )
        xd = pd.DataFrame(dm[:, 1:], columns=x.columns)
        for cluster in ("month", "two-way"):
            groups = (
                [stack["m"].to_numpy()]
                if cluster == "month"
                else [stack["m"].to_numpy(), stack["a"].to_numpy()]
            )
            fit = cluster_fit(dm[:, 0], xd, groups, constant=False)
            t = fit.tvalues["treated_post"]
            rows.append(
                {
                    "model_id": f"9_{control}_{'month' if cluster == 'month' else 'twoway'}",
                    "description": f"Stacked: {STACK_MONTHS} months before and after, {desc}",
                    "fixed_effects": "cohort x month",
                    "clustering": _CLUSTER_LABEL[cluster],
                    "coef_bps": fit.params["treated_post"] * BPS,
                    "se_bps": fit.bse["treated_post"] * BPS,
                    "t": t,
                    "p_less": p_less(t, fit.df),
                    "p_two_sided": p_two(t, fit.df),
                    "df": fit.df,
                    "treated_level_bps": fit.params["treated"] * BPS,
                    "treated_level_t": fit.tvalues["treated"],
                    "n_obs": fit.n_obs,
                    "n_treated_obs": int(stack["treated"].sum()),
                    "n_treated_anomalies": int(
                        stack.loc[stack["treated"] == 1, "anomaly"].nunique()
                    ),
                    "n_control_anomalies": int(
                        stack.loc[stack["treated"] == 0, "anomaly"].nunique()
                    ),
                    "n_cohorts": int(stack["cohort"].nunique()),
                    "n_cells": int(stack["cell"].nunique()),
                    "n_months": int(stack["mo"].nunique()),
                    "n_clusters": fit.n_clusters,
                    "label": "post-registration",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Amendment 1 additions (R1): break years with anomaly fixed effects, relative same-month
# comparison, permutation of (sample end, publication) pairs, means split at 2003
# ---------------------------------------------------------------------------------------------

SPLIT_YEAR = 2003


def break_fe_rows(lab: pd.DataFrame) -> pd.DataFrame:
    """Anomaly fixed effects plus a dummy for months after December Y, Y = 1995..2010.

    Same break dummy as models 4_Y, but the common intercept is replaced by anomaly fixed
    effects. Clustered by month. Coefficients in bps a month. Model ids 4fe_Y.
    """
    rows: list[dict[str, object]] = []
    for year in range(1995, 2011):
        brk = pd.DataFrame({"break_after": (lab["mo"] > month_ordinal(year)).astype(float)})
        fit = fit_pooled(lab, fe="anomaly", extra=brk)
        rows.append(
            model_row(
                f"4fe_{year}",
                f"Anomaly fixed effects plus a dummy for months after December {year}",
                lab,
                fit,
                fixed_effects="anomaly",
                clustering="month",
                break_year=float(year),
                extra_term="break_after",
            )
        )
    return pd.DataFrame(rows)


def relative_to_own_in_sample(lab: pd.DataFrame) -> pd.DataFrame:
    """Copy of the panel with each anomaly's in-sample mean return subtracted from its returns.

    The mean uses only that anomaly's in-sample months (window 'in_sample'), so nothing from
    the post-sample or post-publication window leaks into the benchmark. Anomalies without an
    in-sample month cannot be centred and raise an error.
    """
    in_sample_mean = lab[lab["window"] == "in_sample"].groupby("anomaly")["ret"].mean()
    missing = set(lab["anomaly"].unique()) - set(in_sample_mean.index)
    if missing:
        raise StatsInputError(f"anomalies with no in-sample month: {sorted(missing)[:5]}")
    out = lab.copy()
    out["ret"] = lab["ret"] - lab["anomaly"].map(in_sample_mean)
    return out


def same_month_relative_table(lab: pd.DataFrame) -> pd.DataFrame:
    """Same-month comparison on returns relative to each anomaly's own in-sample mean."""
    out = same_month_table(relative_to_own_in_sample(lab))
    out["description"] = out["description"] + ", returns relative to own in-sample mean"
    return out


def split_means(lab: pd.DataFrame, cut_year: int = SPLIT_YEAR) -> pd.DataFrame:
    """Mean return by window, split at the end of cut_year, month-clustered se and t.

    Periods: 'up_to_<cut_year>' (months up to December of cut_year) and 'after_<cut_year>'.
    Also the post-publication minus in-sample difference within each period. bps a month.
    """
    parts = {
        f"up_to_{cut_year}": lab[lab["year"] <= cut_year],
        f"after_{cut_year}": lab[lab["year"] > cut_year],
    }
    rows: list[dict[str, object]] = []
    for period, sub_p in parts.items():
        for window in ("in_sample", "post_sample", "post_publication"):
            sub = sub_p[sub_p["window"] == window]
            if len(sub) < 2:
                rows.append(_era_row(period, window, math.nan, math.nan, sub))
                continue
            mean, se = _mean_cluster(sub)
            rows.append(_era_row(period, window, mean, se, sub))
        both = sub_p[sub_p["window"].isin(["in_sample", "post_publication"])]
        if both["window"].nunique() == 2:
            dummy = pd.DataFrame(
                {"post_publication": (both["window"] == "post_publication").astype(float)}
            )
            fit = cluster_fit(both["ret"].to_numpy(), dummy, [both["m"].to_numpy()], constant=True)
            row = _era_row(
                period,
                "post_publication_minus_in_sample",
                fit.params["post_publication"] * BPS,
                fit.bse["post_publication"] * BPS,
                both,
            )
            row["t"] = fit.tvalues["post_publication"]
            rows.append(row)
    out = pd.DataFrame(rows).rename(columns={"era": "period"})
    out["label"] = "post-registration"
    return out


@dataclass(frozen=True)
class FastTwoWay:
    """Pooled decay regression with anomaly and month fixed effects, for permutation loops.

    The panel (which anomaly is observed in which month) is fixed across draws, so the month
    block of the two-way projection is inverted once. Per draw only the window dummies change.
    Exact, not iterative: it equals fit_pooled(fe='both') on the same dates.
    """

    ret_tilde: np.ndarray
    mo: np.ndarray
    a: np.ndarray
    m: np.ndarray
    n_anom: np.ndarray
    schur_pinv: np.ndarray
    first_mo: np.ndarray
    last_mo: np.ndarray
    n_clusters: int

    @staticmethod
    def from_panel(lab: pd.DataFrame) -> FastTwoWay:
        """Cache arrays and the pseudo-inverse of the month block after removing anomaly means."""
        a = lab["a"].to_numpy()
        m = lab["m"].to_numpy()
        n_a, n_m = int(a.max()) + 1, int(m.max()) + 1
        if len(set(zip(a.tolist(), m.tolist(), strict=True))) != len(a):
            raise StatsInputError("panel has repeated anomaly-month rows")
        counts = np.zeros((n_a, n_m))
        counts[a, m] = 1.0
        n_anom = counts.sum(axis=1)
        schur = np.diag(counts.sum(axis=0)) - counts.T @ (counts / n_anom[:, None])
        first = lab.groupby("a")["mo"].min().to_numpy()
        last = lab.groupby("a")["mo"].max().to_numpy()
        obj = FastTwoWay(
            ret_tilde=np.empty(0),
            mo=lab["mo"].to_numpy(),
            a=a,
            m=m,
            n_anom=n_anom,
            schur_pinv=np.linalg.pinv(schur, rcond=1e-10, hermitian=True),
            first_mo=first,
            last_mo=last,
            n_clusters=n_m,
        )
        y_tilde = obj._project(lab["ret"].to_numpy(dtype=float)[:, None])[:, 0]
        return FastTwoWay(**{**obj.__dict__, "ret_tilde": y_tilde})

    def _project(self, v: np.ndarray) -> np.ndarray:
        """Residual of each column of v after regressing on anomaly and month dummies."""
        a, m = self.a, self.m
        out = np.empty_like(v, dtype=float)
        for j in range(v.shape[1]):
            col = v[:, j]
            v1 = col - (np.bincount(a, weights=col) / self.n_anom)[a]
            gamma = self.schur_pinv @ np.bincount(m, weights=v1, minlength=self.n_clusters)
            fitted = gamma[m]
            fitted = fitted - (np.bincount(a, weights=fitted) / self.n_anom)[a]
            out[:, j] = v1 - fitted
        return out

    def estimate(self, end_ord: np.ndarray, pub_ord: np.ndarray) -> tuple[float, float]:
        """Post-publication coefficient (decimal) and month-clustered t, per-anomaly dates.

        end_ord, pub_ord: sample-end and publication month ordinals per anomaly code. Same CR1
        factor as statsmodels with the two slope terms as the only counted regressors.
        """
        e = end_ord[self.a]
        p = pub_ord[self.a]
        x = np.column_stack(
            [((self.mo > e) & (self.mo <= p)).astype(float), (self.mo > p).astype(float)]
        )
        xt = self._project(x)
        gram = xt.T @ xt
        try:
            gram_inv = np.linalg.inv(gram)
        except np.linalg.LinAlgError as exc:
            raise StatsInputError("window dummies are collinear after fixed effects") from exc
        beta = gram_inv @ (xt.T @ self.ret_tilde)
        resid = self.ret_tilde - xt @ beta
        scores = np.column_stack(
            [
                np.bincount(self.m, weights=xt[:, j] * resid, minlength=self.n_clusters)
                for j in range(2)
            ]
        )
        n, k, g = len(resid), 2, self.n_clusters
        scale = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
        cov = scale * (gram_inv @ (scores.T @ scores) @ gram_inv)
        return float(beta[1]), float(beta[1] / math.sqrt(cov[1, 1]))

    def missing_windows(self, end_ord: np.ndarray, pub_ord: np.ndarray) -> tuple[int, int]:
        """Anomalies with no in-sample month and with no post-publication month for these dates."""
        no_in = int((self.first_mo > end_ord).sum())
        no_post = int((self.last_mo <= pub_ord).sum())
        return no_in, no_post


def permutation_pairs_test(
    lab: pd.DataFrame, n_perm: int = 1000, seed: int = 20261227
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Shuffle (sample end, publication) pairs across anomalies, refit with both fixed effects.

    Each draw reassigns the observed pairs, kept together, to anomalies at random. The pairs
    keep end <= publication, so no pair is invalid, but an anomaly can land with no in-sample
    or no post-publication month. Such draws are kept and counted. Returns (draws, summary).
    Summary also holds two diagnostics that explain the gap to the older permutation: the same
    pair draws fitted in the pooled model, and publication-year-only draws (the older scheme)
    fitted with both fixed effects.
    """
    fast = FastTwoWay.from_panel(lab)
    pooled = FastDecay.from_panel(lab)
    first = lab.groupby("a").first()
    end_ord = first["end_ord"].to_numpy()
    pub_ord = first["pub_ord"].to_numpy()
    actual_b, actual_t = fast.estimate(end_ord, pub_ord)
    ref = fit_pooled(lab, fe="both")
    check_bps = abs(actual_b - ref.params["post_publication"]) * BPS
    actual_pooled_b, _ = pooled.estimate(pub_ord)
    n = len(end_ord)
    rng = np.random.default_rng(seed)
    coefs, ts = np.empty(n_perm), np.empty(n_perm)
    pooled_coefs = np.empty(n_perm)
    no_in = np.empty(n_perm, dtype=int)
    no_post = np.empty(n_perm, dtype=int)
    for i in range(n_perm):
        perm = rng.permutation(n)
        e_new, p_new = end_ord[perm], pub_ord[perm]
        coefs[i], ts[i] = fast.estimate(e_new, p_new)
        pooled_coefs[i], _ = replace(pooled, end_ord=e_new).estimate(p_new)
        no_in[i], no_post[i] = fast.missing_windows(e_new, p_new)
    end_year = (1970 + end_ord // 12).astype(int)
    pub_year = (1970 + pub_ord // 12).astype(int)
    rng_y = np.random.default_rng(seed)
    years_fe = np.empty(n_perm)
    for i in range(n_perm):
        new_pub = np.array(
            [month_ordinal(int(y)) for y in draw_publication_years(end_year, pub_year, rng_y)]
        )
        years_fe[i], _ = fast.estimate(end_ord, new_pub)
    draws = pd.DataFrame(
        {
            "draw": np.arange(n_perm),
            "coef_bps": coefs * BPS,
            "t": ts,
            "n_no_in_sample": no_in,
            "n_no_post_publication": no_post,
            "years_only_fe_coef_bps": years_fe * BPS,
        }
    )
    below = coefs <= actual_b
    any_missing = (no_in > 0) | (no_post > 0)
    summary = {
        "actual_coef_bps": actual_b * BPS,
        "actual_t": actual_t,
        "fast_vs_model_3c1_abs_diff_bps": check_bps,
        "n_perm": float(n_perm),
        "share_at_or_below": float(below.mean()),
        "share_at_or_below_plus1": float((1 + below.sum()) / (n_perm + 1)),
        "perm_mean_bps": float(coefs.mean() * BPS),
        "perm_sd_bps": float(coefs.std(ddof=1) * BPS),
        "perm_p05_bps": float(np.quantile(coefs, 0.05) * BPS),
        "perm_p50_bps": float(np.quantile(coefs, 0.5) * BPS),
        "perm_p95_bps": float(np.quantile(coefs, 0.95) * BPS),
        "perm_min_bps": float(coefs.min() * BPS),
        "perm_max_bps": float(coefs.max() * BPS),
        "seed": float(seed),
        "n_draws_with_no_in_sample": float((no_in > 0).sum()),
        "n_draws_with_no_post_publication": float((no_post > 0).sum()),
        "n_draws_with_any_missing_window": float(any_missing.sum()),
        "max_anomalies_missing_in_sample": float(no_in.max()),
        "max_anomalies_missing_post_publication": float(no_post.max()),
        "share_at_or_below_excluding_missing_draws": float(
            (coefs[~any_missing] <= actual_b).mean() if (~any_missing).any() else math.nan
        ),
        "diag_pooled_actual_coef_bps": actual_pooled_b * BPS,
        "diag_pairs_pooled_perm_mean_bps": float(pooled_coefs.mean() * BPS),
        "diag_pairs_pooled_share_at_or_below": float((pooled_coefs <= actual_pooled_b).mean()),
        "diag_years_only_fe_perm_mean_bps": float(years_fe.mean() * BPS),
        "diag_years_only_fe_share_at_or_below": float((years_fe <= actual_b).mean()),
    }
    return draws, summary
