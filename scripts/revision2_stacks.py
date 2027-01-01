"""Revision round 2, tasks A3 and A4 (post-registration).

Run: uv run python scripts/revision2_stacks.py --stage sim|stacks|event|apply|all
Plan: docs/revision2_plan.md sections 5.1 and 5.3 and Amendments 1 and 2. Writes
results/revision2_stacks_*.csv and docs/img/revision2-event-*.png.

"sim" chooses the staggered-timing estimator and never sees a return: the return column is
zeroed as soon as the dates are read. "apply" runs the estimator named in Amendment 2 (and
its monthly version) on returns; nothing it writes enters the decision rule, except that the
full stack is repeated beside it for comparison.

Choices made here. Amendment 2 records that yearly cells were chosen on the simulations; the
rest were not in either amendment:
* an estimator supports a predictor if it can use any of its months 1 to 24 (the count with
  all 24 is reported too);
* candidates are the imputation estimator and the several-treatments estimator on
  predictor-year cells, since publication is dated only by year. The same estimator on
  monthly periods, and Callaway and Sant'Anna on both, are shown for information;
* the size criterion uses the clustered test without the leave-out option, and must hold in
  every zero-effect case;
* the "varying" sample-end fall grows with the sample-end year. The reverse order is a
  sensitivity check outside the choice.
"""

from __future__ import annotations

import argparse
import logging
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from csa import plotting
from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.revision import load_family, load_long
from csa.revision import stacks2 as s2
from csa.revision.windows2 import apply_version, label_four_windows

log = logging.getLogger("revision2_stacks")
OUT = REPO_ROOT / "results"
IMG = REPO_ROOT / "docs" / "img"
BPS = 1e4
LABEL = "post-registration"
WINDOW_MONTHS = (24, 36, 60)
HEADLINE_MONTHS = 24
POWER_MULTIPLE = 2.80
THIN_NOTE = "Thin: the plan reports windows longer than 24 months in full but not as main results."
SIM_REPS = 4000
SIM_FLIPS = 999
SEED = 20261230
CANDIDATES = ("imputation", "dcdh_annual")
ALTERNATIVE_CANDIDATES = ("imputation", "dcdh_monthly")
# Plan section 5.3, counted from dates alone: cohorts and treated predictors, median controls.
PLAN_TABLE = {
    ("publication", 24): (29, 193, 11.0),
    ("publication", 36): (19, 142, 5.0),
    ("publication", 60): (4, 16, 1.0),
    ("sample_end", 24): (33, 205, None),
    ("sample_end", 36): (32, 201, None),
    ("sample_end", 60): (30, 189, None),
}
SELECTED_NOTE = (
    "Publication-stack controls must be past sample end and unpublished for the whole window, "
    "so their gap from sample end to publication is at least twice the window in years. They "
    "are a selected group."
)


def load_panel(meta: pd.DataFrame, *, with_returns: bool) -> pd.DataFrame:
    """The main window version (pre-start months dropped) with sample and publication years."""
    raw = load_long(meta["signalname"].tolist())[["anomaly", "date", "ret"]]
    if not with_returns:
        raw = raw.assign(ret=0.0)
    labelled = label_four_windows(raw, meta)
    return s2.attach_years(apply_version(labelled, "dropped"), meta)


def _write(frame: pd.DataFrame, stem: str) -> None:
    OUT.mkdir(exist_ok=True)
    path = OUT / f"revision2_stacks_{stem}.csv"
    frame.assign(label=LABEL).to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path.name, len(frame))


# ---------------------------------------------------------------------------------------------
# Simulation and choice (no returns)
# ---------------------------------------------------------------------------------------------


def estimator_weights(
    design: s2.Design, imputer: s2.Imputer
) -> tuple[dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    """Weights of every estimator, and the comparison table of the long-difference ones."""
    weights = {"imputation": imputer.weights()}
    found = {}
    for name, annual, same in (
        ("dcdh_annual", True, True),
        ("dcdh_monthly", False, True),
        ("cs_annual", True, False),
        ("cs_monthly", False, False),
    ):
        weights[name], found[name] = s2.did_weights(design, annual=annual, same_sample_end=same)
    return weights, found


def support_table(
    panel: pd.DataFrame,
    design: s2.Design,
    weights: dict[str, np.ndarray],
    found: dict[str, pd.DataFrame],
    stack_names: set[str],
) -> pd.DataFrame:
    """What each estimator can use, counted over treated predictors and months."""
    names = np.sort(panel["anomaly"].unique())
    observed = np.bincount(design.unit[design.treated], minlength=names.size)
    rows = []
    for estimator, v in weights.items():
        used = design.treated & (v != 0)
        count = np.bincount(design.unit[used], minlength=names.size)
        any_month = set(names[count > 0])
        every = set(names[count == s2.PUB_WINDOW_MONTHS])
        comparisons = found.get(estimator)
        rows.append(
            {
                "estimator": estimator,
                "candidate": estimator in CANDIDATES,
                "supported_any_month": len(any_month),
                "supported_all_24_months": len(every),
                "stack_treated_predictors": len(stack_names),
                "stack_treated_supported_any": len(any_month & stack_names),
                "stack_treated_supported_all_24": len(every & stack_names),
                "treated_predictor_months": int(used.sum()),
                "treated_predictor_months_available": int(observed.sum()),
                "publication_cohorts": int(np.unique(design.pub[used]).size),
                "first_treated_month": str(pd.Period(ordinal=design.mo[used].min(), freq="M")),
                "last_treated_month": str(pd.Period(ordinal=design.mo[used].max(), freq="M")),
                "comparisons": np.nan if comparisons is None else len(comparisons),
                "median_controls_per_comparison": np.nan
                if comparisons is None
                else float(comparisons["n_controls"].median()),
                "unsupported_predictors": ";".join(sorted(set(names) - any_month)),
            }
        )
    return pd.DataFrame(rows)


def run_sim(meta: pd.DataFrame) -> None:
    """Simulate every estimator and apply Amendment 1's criteria. No returns are used."""
    panel = load_panel(meta, with_returns=False)
    design = s2.make_design(panel)
    imputer = s2.Imputer(design)
    weights, found = estimator_weights(design, imputer)
    for name, v in weights.items():
        share = v[design.treated & (v != 0)]
        if not np.allclose(share, share[0]) or not np.isclose(share.sum(), 1.0):
            raise StatsInputError(f"{name} does not weight treated predictor-months equally")
    stack = s2.build_stack(panel, "publication", HEADLINE_MONTHS)
    stack_names = set(stack.signals.loc[stack.signals["status"] == "kept", "anomaly"])
    support = support_table(panel, design, weights, found, stack_names)

    main = s2.all_cases()
    cases = main + s2.all_cases(("varying_reversed",))
    results = s2.simulate(
        design, weights, imputer, cases, reps=SIM_REPS, flips=SIM_FLIPS, seed=SEED
    )
    results["in_choice"] = results["heterogeneity"].isin(s2.HETERO)
    results["candidate"] = results["estimator"].isin(CANDIDATES)
    used = results[results["in_choice"]]
    count = dict(zip(support["estimator"], support["stack_treated_supported_any"], strict=True))
    picks = []
    for rule, candidates, data in (
        ("main: annual-cell several-treatments estimator", CANDIDATES, used),
        ("alternative: monthly several-treatments estimator", ALTERNATIVE_CANDIDATES, used),
        ("sensitivity: reversed heterogeneity cases added", CANDIDATES, results),
    ):
        table = s2.choose(data, count, len(stack_names), candidates)
        table.insert(0, "rule", rule)
        picks.append(table)
    _write(results.assign(seed=SEED, sign_flip_draws=SIM_FLIPS), "sim_cases")
    _write(pd.concat(picks, ignore_index=True), "sim_selection")
    _write(support, "sim_counts")
    _write(
        pd.concat(
            [f.drop(columns="control_shares").assign(estimator=n) for n, f in found.items()],
            ignore_index=True,
        ),
        "sim_comparisons",
    )
    chosen = picks[0].loc[picks[0]["selected"]].iloc[0]
    log.info(
        "selected %s (failed label: %s)", chosen["estimator"], chosen["selection_failed_label"]
    )


# ---------------------------------------------------------------------------------------------
# Stacks
# ---------------------------------------------------------------------------------------------


def benchmarks() -> dict[str, float]:
    """In-sample mean and benchmark falls in bps, from the core task's results."""
    table = pd.read_csv(OUT / "revision2_core_benchmarks.csv")
    out = {}
    for name in ("main_23.7pct", "larger_32pct"):
        row = table.loc[table["benchmark"] == name].iloc[0]
        out[name] = float(row["benchmark_fall_bps"])
        out["in_sample_mean"] = float(row["in_sample_mean_bps"])
    return out


def window_checks(stack: s2.Stack, panel: pd.DataFrame, kind: s2.Kind) -> pd.DataFrame:
    """Every stacked row against the four-window flags of windows2."""
    flags = panel[["anomaly", "mo", "in_sample", "post_sample", "post_publication"]]
    rows = stack.rows.merge(flags, on=["anomaly", "mo"], how="left", validate="many_to_one")
    treated, after = rows["treated"], rows["treated_post"] == 1
    if kind == "publication":
        tests = {
            "treated_before_is_post_sample": rows.loc[treated & ~after, "post_sample"],
            "treated_after_is_post_publication": rows.loc[after, "post_publication"],
            "controls_are_post_sample": rows.loc[~treated, "post_sample"],
        }
    else:
        tests = {
            "treated_before_is_in_sample": rows.loc[treated & ~after, "in_sample"],
            "treated_after_is_post_sample": rows.loc[after, "post_sample"],
            "controls_are_in_sample": rows.loc[~treated, "in_sample"],
        }
    out = pd.DataFrame(
        [{"check": k, "rows": len(v), "rows_failing": int((~v).sum())} for k, v in tests.items()]
    )
    if out["rows_failing"].any():
        raise StatsInputError(f"stack rows in the wrong window:\n{out}")
    return out


def _design_row(
    stack: s2.Stack, gaps: pd.Series, kind: str, months: int, variant: str
) -> dict[str, object]:
    cohorts = stack.cohorts
    kept = cohorts[cohorts["kept"]]
    status = stack.signals["status"].value_counts()
    ctrl = stack.controls
    plan = PLAN_TABLE[(kind, months)] if variant == "main" else None
    controls = kept["n_controls_used"]
    # Cohorts that had a control on the event date but none that stayed eligible all window.
    by_rule = cohorts[
        ~cohorts["kept"]
        & (cohorts["n_treated_eligible"] > 0)
        & (cohorts["n_controls_right_status_at_event"] > 0)
    ]
    return {
        "stack": kind,
        "months": months,
        "variant": variant,
        "event_years": len(cohorts),
        "cohorts_kept": len(kept),
        "cohorts_lost": len(cohorts) - len(kept),
        "lost_cohort_years": ";".join(str(c) for c in cohorts.loc[~cohorts["kept"], "cohort"]),
        "treated_kept": int(status.get("kept", 0)),
        "treated_lost": int(len(stack.signals) - status.get("kept", 0)),
        "cohorts_lost_to_status_rule": len(by_rule),
        "treated_lost_to_status_rule": int(by_rule["n_treated_eligible"].sum()),
        "lost_reasons": "; ".join(f"{k} = {v}" for k, v in status.items() if k != "kept"),
        "controls_per_cohort_min": int(controls.min()),
        "controls_per_cohort_median": float(controls.median()),
        "controls_per_cohort_max": int(controls.max()),
        "distinct_control_predictors": int(ctrl["anomaly"].nunique()),
        "control_cohort_pairs_lost_to_status_rule": int(kept["n_controls_lost_status"].sum()),
        "control_cohort_pairs_with_status_at_event": int(
            kept["n_controls_right_status_at_event"].sum()
        ),
        "median_gap_years_controls": float(ctrl["anomaly"].map(gaps).median()),
        "median_gap_years_all": float(gaps.median()),
        "plan_cohorts": None if plan is None else plan[0],
        "plan_treated": None if plan is None else plan[1],
        "plan_median_controls": None if plan is None else plan[2],
        "cohorts_match_plan": None if plan is None else len(kept) == plan[0],
        "treated_match_plan": None if plan is None else int(status.get("kept", 0)) == plan[1],
        "note": SELECTED_NOTE if kind == "publication" else "",
    }


def run_stacks(meta: pd.DataFrame) -> None:
    """Both stacks at every window, both clusterings, with counts of what was lost."""
    panel = load_panel(meta, with_returns=True)
    gaps = (meta["year"] - meta["sample_end_year"]).set_axis(meta["signalname"])
    bench = benchmarks()
    estimates, designs, cohorts, signals, checks = [], [], [], [], []
    for kind in s2.KINDS:
        variants = {"main": True} if kind == "sample_end" else {"main": True, "fewer_before": False}
        for months in WINDOW_MONTHS:
            for variant, full in variants.items():
                stack = s2.build_stack(panel, kind, months, full_before=full)
                head = {"stack": kind, "months": months, "variant": variant}
                checks.append(window_checks(stack, panel, kind).assign(**head))
                designs.append(_design_row(stack, gaps, kind, months, variant))
                cohorts.append(stack.cohorts.assign(**head))
                signals.append(stack.signals.assign(**head))
                rows = stack.rows
                n_cm = rows.drop_duplicates(["cohort", "mo"]).shape[0]
                for clustering in s2.CLUSTERINGS:
                    effect, n_units, n_months = s2.fit_stack(rows, clustering)
                    estimates.append(
                        head
                        | _estimate_row(effect, kind, months, variant, clustering, bench)
                        | {
                            "n_rows": len(rows),
                            "n_cohort_months": n_cm,
                            "n_predictor_clusters": n_units,
                            "n_month_clusters": n_months,
                        }
                    )
    _write(pd.DataFrame(estimates), "estimates")
    _write(pd.DataFrame(designs), "design")
    _write(pd.concat(cohorts, ignore_index=True), "cohorts")
    _write(pd.concat(signals, ignore_index=True), "signals")
    _write(pd.concat(checks, ignore_index=True), "window_checks")


def _estimate_row(
    effect: s2.Effect,
    kind: str,
    months: int,
    variant: str,
    clustering: str,
    bench: dict[str, float],
) -> dict[str, object]:
    publication = kind == "publication"
    headline = months == HEADLINE_MONTHS and variant == "main" and clustering == "two-way"
    row: dict[str, object] = {
        "clustering": clustering,
        "term": "b2_minus_b1" if publication else "b1",
        "headline": headline,
        "estimate_bps": effect.estimate * BPS,
        "se_bps": effect.se * BPS,
        "t": effect.t,
        "p_two_sided": effect.p,
        "ci_low_bps": effect.ci_low * BPS,
        "ci_high_bps": effect.ci_high * BPS,
        "df": effect.df,
        "one_way_fallback": effect.fallback,
        "includes_zero": effect.ci_low <= 0 <= effect.ci_high,
    }
    if publication:
        mde = POWER_MULTIPLE * effect.se * BPS
        row |= {
            "in_sample_mean_bps": bench["in_sample_mean"],
            "benchmark_23_7_bps": bench["main_23.7pct"],
            "benchmark_32_bps": bench["larger_32pct"],
            "excludes_fall_23_7pct": effect.ci_low * BPS > -bench["main_23.7pct"],
            "excludes_fall_32pct": effect.ci_low * BPS > -bench["larger_32pct"],
            "mde_2_80_se_bps": mde,
            "mde_below_main_benchmark": mde < bench["main_23.7pct"],
            "informative_by_plan_3_5": mde < bench["main_23.7pct"] if headline else None,
            "note": SELECTED_NOTE,
        }
    if months > HEADLINE_MONTHS:
        row["note"] = f"{THIN_NOTE} {row.get('note', '')}".strip()
    return row


# ---------------------------------------------------------------------------------------------
# Event-time paths
# ---------------------------------------------------------------------------------------------

EVENT_NAMES = {"sample_end": "sample end", "publication": "publication"}


def caption(kind: s2.Kind) -> str:
    """Caption of one event-time figure."""
    name = EVENT_NAMES[kind]
    text = (
        f"Descriptive. Long-short return by calendar year relative to {name}, from a regression "
        "with predictor and month effects, pre-start months dropped, with 95% intervals "
        "clustered by month and predictor. With those effects and no never-published group "
        "the path is identified only up to a linear trend, so two reference years are fixed "
        f"at zero: year 0 (the {name} year, the last before the event) and the group of years "
        "-5 and earlier. Years +10 and later are grouped."
    )
    if kind == "publication":
        text += (
            " Years -1 and 0 are post-sample for every predictor; years -2 and earlier mix "
            "in-sample and post-sample months."
        )
    return text + " Post-registration."


def draw_path(path: pd.DataFrame, kind: s2.Kind, theme: plotting.Theme) -> Figure:
    """One event-time chart in bps a month."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = path["relative_year"].to_numpy()
    y = path["coef"].to_numpy() * BPS
    free = ~path["reference"].to_numpy()
    colour = theme.series[0]
    ax.plot(x, y, color=colour, lw=1.6, zorder=2)
    ax.errorbar(
        x[free],
        y[free],
        yerr=[
            y[free] - path["ci_low"].to_numpy()[free] * BPS,
            path["ci_high"].to_numpy()[free] * BPS - y[free],
        ],
        fmt="o",
        ms=5,
        color=colour,
        elinewidth=1.2,
        capsize=2.5,
        label="Estimate, 95% interval",
        zorder=3,
    )
    ax.plot(
        x[~free],
        y[~free],
        "o",
        ms=6,
        mfc=theme.surface,
        mec=colour,
        mew=1.6,
        label="Reference year (set to zero)",
        zorder=4,
    )
    ax.axhline(0, color=theme.baseline, lw=1.0, zorder=1)
    plotting.ref_line(ax, x=0.5, label=f"{EVENT_NAMES[kind]}", t=theme, color=theme.muted)
    labels = [str(v) if v <= 0 else f"+{v}" for v in x]
    labels[0] = f"{x[0]} or\nearlier"
    labels[-1] = f"+{x[-1]} or\nlater"
    ax.set_xticks(x, labels)
    ax.set_xlabel(f"Years from {EVENT_NAMES[kind]} (year 0 is the {EVENT_NAMES[kind]} year)")
    ax.set_ylabel("bps a month against reference years")
    plotting.title(
        ax,
        f"Returns around {EVENT_NAMES[kind]}",
        "Descriptive; identified only up to a linear trend. Post-registration.",
        t=theme,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return fig


def run_event(meta: pd.DataFrame) -> None:
    """Both event-time paths: data with captions, and the charts."""
    panel = load_panel(meta, with_returns=True)
    frames = []
    for kind in s2.KINDS:
        path = s2.event_path(panel, kind)
        stem = f"revision2-event-{kind.replace('_', '-')}"
        plotting.save_light_dark(partial(draw_path, path, kind), IMG / f"{stem}.png")
        out = path.assign(
            **{f"{c}_bps": path[c] * BPS for c in ("coef", "se", "ci_low", "ci_high", "raw_mean")}
        ).drop(columns=["coef", "se", "ci_low", "ci_high", "raw_mean"])
        frames.append(out.assign(reference_years="0;-5 or earlier", caption=caption(kind)))
    _write(pd.concat(frames, ignore_index=True), "event_paths")


# ---------------------------------------------------------------------------------------------
# The chosen estimator on returns (Amendment 2)
# ---------------------------------------------------------------------------------------------

APPLIED = {"dcdh_annual": True, "dcdh_monthly": False}
LIMITS = (
    "Limits of the chosen yearly-cell estimator (Amendment 2): its zero bias follows from the "
    "simulation design, where the fall at sample end differs only between sample-end years, "
    "and real falls may also differ within them; it is imprecise (a 16 bps fall was found "
    "about 20% of the time in simulations); the sign-flip check rejected a true zero 7.5% of "
    "the time, so it is slightly too lenient; the choice between yearly and monthly cells was "
    "not in Amendment 1 and was made on the simulations."
)
NOT_IN_RULE = "Does not enter the decision rule. " + LIMITS
FULL_STACK_NOTE = (
    "Full 24-month publication stack, repeated for comparison. This is the stack of the "
    "decision rule (two-way); the rows beside it do not enter the rule. " + LIMITS
)


def _inference_row(effect: s2.Effect, bench: dict[str, float]) -> dict[str, object]:
    """Estimate columns in bps. Inputs are already in bps."""
    mde = POWER_MULTIPLE * effect.se
    return {
        "estimate_bps": effect.estimate,
        "se_bps": effect.se,
        "t": effect.t,
        "p_two_sided": effect.p,
        "ci_low_bps": effect.ci_low,
        "ci_high_bps": effect.ci_high,
        "df": effect.df,
        "one_way_fallback": effect.fallback,
        "benchmark_23_7_bps": bench["main_23.7pct"],
        "benchmark_32_bps": bench["larger_32pct"],
        "excludes_fall_23_7pct": effect.ci_low > -bench["main_23.7pct"],
        "excludes_fall_32pct": effect.ci_low > -bench["larger_32pct"],
        "mde_2_80_se_bps": mde,
        "mde_below_main_benchmark": mde < bench["main_23.7pct"],
    }


def _coverage(
    design: s2.Design,
    v: np.ndarray,
    found: pd.DataFrame,
    names: np.ndarray,
    years: pd.DataFrame,
    stack_names: set[str],
) -> pd.DataFrame:
    """One row per predictor: whether it is used as treated and its weight as a control."""
    used = design.treated & (v != 0)
    months = np.bincount(design.unit[used], minlength=names.size)
    control = s2.control_weights(found).reindex(range(names.size), fill_value=0.0)
    out = years.loc[names, ["end", "pub"]].reset_index()
    out.columns = pd.Index(["anomaly", "sample_end_year", "publication_year"])
    out["supported"] = months > 0
    out["treated_months_used"] = months
    out["treated_weight_share"] = months / months.sum()
    out["control_weight_share"] = control.to_numpy()
    out["in_full_stack"] = out["anomaly"].isin(stack_names)
    # A predictor needs another one with the same sample end that is published later.
    latest = out.groupby("sample_end_year")["publication_year"].transform("max")
    out["why_dropped"] = np.where(
        months > 0,
        "",
        np.where(
            out["publication_year"] == latest,
            "no predictor with the same sample end is published later",
            "no usable returns for a comparison",
        ),
    )
    return out


def apply_tables(panel: pd.DataFrame, bench: dict[str, float]) -> dict[str, pd.DataFrame]:
    """The estimator of Amendment 2 on a panel with decimal returns, and the matching stacks.

    Inputs: panel as from ``load_panel``; bench, benchmark falls in bps. Output: frames for
    the estimates, predictor coverage, sample-end years and control concentration.
    """
    design = s2.make_design(panel)
    y = panel["ret"].to_numpy(dtype=float)[s2.design_rows(panel)] * BPS
    imputer = s2.Imputer(design)
    names = np.sort(panel["anomaly"].unique())
    years = panel.groupby("anomaly")[["end", "pub"]].first()
    full = s2.build_stack(panel, "publication", HEADLINE_MONTHS)
    stack_names = set(full.signals.loc[full.signals["status"] == "kept", "anomaly"])
    rows: list[dict[str, object]] = []
    coverage, by_year, summary = [], [], []
    supported: dict[str, set[str]] = {}
    for name, annual in APPLIED.items():
        v, found = s2.did_weights(design, annual=annual, same_sample_end=True)
        # Each estimator gets the same seed, so its check does not depend on run order.
        effect, flip, n_units, n_months = s2.estimate_weighted(
            design, v, imputer, y, flips=SIM_FLIPS, rng=np.random.default_rng(SEED)
        )
        cov = _coverage(design, v, found, names, years, stack_names)
        supported[name] = set(cov.loc[cov["supported"], "anomaly"])
        rows.append(
            {"method": name, "predictors": "supported", "clustering": "two-way"}
            | _inference_row(effect, bench)
            | {
                "sign_flip_p_two_sided": flip,
                "sign_flip_draws": SIM_FLIPS,
                "seed": SEED,
                "n_treated_predictors": len(supported[name]),
                "n_predictor_clusters": n_units,
                "n_month_clusters": n_months,
                "note": NOT_IN_RULE,
            }
        )
        coverage.append(cov.assign(estimator=name, note=NOT_IN_RULE))
        part = cov[cov["supported"]].groupby("sample_end_year")
        by_year.append(
            part.agg(
                treated_predictors=("anomaly", "size"),
                treated_months=("treated_months_used", "sum"),
                treated_weight_share=("treated_weight_share", "sum"),
            )
            .reset_index()
            .assign(estimator=name, note=NOT_IN_RULE)
        )
        summary.append(_concentration(name, cov, found) | {"note": NOT_IN_RULE})
    if len(set(map(frozenset, supported.values()))) != 1:
        raise StatsInputError("the two estimators support different predictors")
    chosen = supported["dcdh_annual"]
    restricted = s2.build_stack(panel, "publication", HEADLINE_MONTHS, treated_only=sorted(chosen))
    for label, stack, note in (
        ("supported", restricted, NOT_IN_RULE),
        ("full_stack", full, FULL_STACK_NOTE),
    ):
        kept = int((stack.signals["status"] == "kept").sum())
        for clustering in s2.CLUSTERINGS:
            effect, n_units, n_months = s2.fit_stack(
                stack.rows.assign(ret=stack.rows["ret"] * BPS), clustering
            )
            rows.append(
                {"method": "stack_24m", "predictors": label, "clustering": clustering}
                | _inference_row(effect, bench)
                | {
                    "n_treated_predictors": kept,
                    "n_predictor_clusters": n_units,
                    "n_month_clusters": n_months,
                    "note": note,
                }
            )
    return {
        "staggered": pd.DataFrame(rows),
        "staggered_coverage": pd.concat(coverage, ignore_index=True),
        "staggered_years": pd.concat(by_year, ignore_index=True),
        "staggered_controls": pd.DataFrame(summary),
    }


def _concentration(name: str, cov: pd.DataFrame, found: pd.DataFrame) -> dict[str, object]:
    """How much of the control weight rests on the most-used controls."""
    share = cov.set_index("anomaly")["control_weight_share"]
    share = share[share > 0].sort_values(ascending=False)
    single = found["n_controls"] == 1
    return {
        "estimator": name,
        "predictors_total": len(cov),
        "predictors_supported": int(cov["supported"].sum()),
        "predictors_dropped": int((~cov["supported"]).sum()),
        "stack_predictors_supported": int((cov["supported"] & cov["in_full_stack"]).sum()),
        "supported_outside_full_stack": ";".join(
            cov.loc[cov["supported"] & ~cov["in_full_stack"], "anomaly"]
        ),
        "sample_end_years_used": ";".join(
            str(y) for y in sorted(cov.loc[cov["supported"], "sample_end_year"].unique())
        ),
        "control_predictors": len(share),
        "effective_control_predictors": float(1.0 / (share**2).sum()),
        "top1_control_share": float(share.iloc[:1].sum()),
        "top5_control_share": float(share.iloc[:5].sum()),
        "top10_control_share": float(share.iloc[:10].sum()),
        "top10_controls": "; ".join(f"{k} {v:.3f}" for k, v in share.iloc[:10].items()),
        "treated_weight_with_one_control": float(
            found.loc[single, "n_treated_months"].sum() / found["n_treated_months"].sum()
        ),
    }


def run_apply(meta: pd.DataFrame) -> None:
    """The estimator of Amendment 2 on real returns."""
    for stem, frame in apply_tables(load_panel(meta, with_returns=True), benchmarks()).items():
        _write(frame, stem)


STAGES = {"sim": run_sim, "stacks": run_stacks, "event": run_event, "apply": run_apply}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = load_family()
    for name, run in STAGES.items():
        if stage in (name, "all"):
            run(meta)


if __name__ == "__main__":
    main()
