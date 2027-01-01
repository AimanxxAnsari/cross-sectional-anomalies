"""Revision round 2, tasks A8 and A10 (post-registration; A10 is exploratory).

Run: uv run --no-sync python scripts/revision2_dependence.py
Plan: docs/revision2_plan.md sections 5.6 (A8) and 5.8 (A10). A8 re-runs the core models with
predictors that come from the same paper sharing a cluster, one predictor per paper draws, and
the 162 predictors classed 1_clear. A10 relates each predictor's fall at sample end to its
in-sample t, and compares that with a null simulation. Returns are read through the locked loader
(no month after 2023-12). Results go to results/revision2_dependence_*.csv. Nothing is written
unless the anomaly-month models first reproduce results/revision2_core_models.csv.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.revision import load_family, load_long, windows_for
from csa.revision.decay_models import build_panel
from csa.revision.dependence2 import (
    PAPER_RULE,
    SEED,
    derived_stats,
    fill_missing_from_own,
    fit_two_way,
    hc3_slope,
    journal_conflicts,
    null_moments,
    observed_moments,
    one_per_paper,
    paper_table,
    pooled_mean_bps,
    shrink_means,
    source_months,
    spearman_rows,
    standardise_by_window,
)
from csa.revision.windows2 import apply_version, label_four_windows

log = logging.getLogger("revision2_dependence")

OUT = REPO_ROOT / "results"
RAW = REPO_ROOT / "data" / "raw"
LABEL = "post-registration"
BPS = 1e4
SHARES = {"main_23.7pct": 0.237, "larger_32pct": 0.32}
N_DRAWS = 1000
BLOCK = 12
COVERAGE = 0.9
MIN_IN_MONTHS = 12
MIN_POST_MONTHS = 24
CORE_MODELS = OUT / "revision2_core_models.csv"
H1_PER_ANOMALY = OUT / "revision2_core_h1_per_anomaly.csv"
SIGNAL_DOC = RAW / "SignalDoc.csv"
FE_ORDER = ("pooled", "anomaly", "month", "both")
PAPER_LABEL = "month + paper"
# The plan's primary model clusters by month and predictor. Paper clusters are a check on it.
PRIMARY_LABEL = "month + predictor"
SLOPE_MEASURES = ("slope_unweighted", "slope_weighted")
A10_NOTE = (
    "Exploratory. A positive slope (a steeper fall for weaker t) would fit selection but not prove "
    "it; a negative slope is the other way round. The in-sample mean sits in "
    "both quantities, so noise alone gives a negative slope. Falling outside the null range "
    "rejects a constant true mean for every predictor. It does not show selection, and a common "
    "proportional fall would also give a negative slope in bps. The simulated spread of t is wider "
    "than the actual one (see in_sample_t_mean_and_sd), so a position near the edge is fragile."
)
DRAW_NOTE = (
    "Sensitivity to the one-per-paper draw, not a confidence interval. Each draw uses one "
    "predictor per paper, so the range is narrow when most papers have one predictor."
)


# ---------------------------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------------------------


def add_codes(
    panel: pd.DataFrame, sig_order: Sequence[str], paper_of: dict[str, str], raw_of: dict[str, str]
) -> pd.DataFrame:
    """Adds integer sig, paper and raw-key codes, one set per predictor.

    sig follows sig_order (the sorted names, so draws are reproducible). paper is the paper id
    after the rule in dependence2.paper_table. raw is the Authors/Year string before the rule.
    """
    out = panel.copy()
    sig_code = {n: i for i, n in enumerate(sig_order)}
    out["sig"] = out["anomaly"].map(sig_code).astype(np.int64)
    paper_code = {p: i for i, p in enumerate(sorted(set(paper_of.values())))}
    out["paper"] = out["anomaly"].map(lambda n: paper_code[paper_of[n]]).astype(np.int64)
    raw_code = {k: i for i, k in enumerate(sorted(set(raw_of.values())))}
    out["raw"] = out["anomaly"].map(lambda n: raw_code[raw_of[n]]).astype(np.int64)
    return out


def model_rows(
    panel: pd.DataFrame,
    sample: str,
    second: str,
    clustering: str,
    n_second: int,
    full_mean_bps: float,
    own_mean_bps: float,
    ref: dict[str, float],
) -> list[dict[str, Any]]:
    """Long rows (one per term) for the four core models with one clustering choice.

    Benchmarks are attached to the b2 - b1 rows only. The fixed benchmark uses the full-sample
    pooled mean (the headline). The own-mean benchmark uses this sample's pooled mean.
    """
    rows: list[dict[str, Any]] = []
    for fe in FE_ORDER:
        fit = fit_two_way(panel, fe, second)
        terms = [("b1", fit.b1), ("b2", fit.b2), ("b2_minus_b1", fit.b2_minus_b1)]
        others = [n for n in fit.names if n not in ("post_sample", "post_publication")]
        terms += [("in_sample_mean" if n == "const" else n, fit.combo({n: 1.0})) for n in others]
        for term, e in terms:
            row: dict[str, Any] = {
                "sample": sample,
                "model_id": fe,
                "clustering": clustering,
                "term": term,
                "estimate_bps": e.estimate * BPS,
                "se_bps": e.se * BPS,
                "t": e.t,
                "p_two_sided": e.p,
                "ci_low_bps": e.ci_low * BPS,
                "ci_high_bps": e.ci_high * BPS,
                "df": e.df,
                "n_clusters_month": int(fit.n_clusters[0]),
                "n_clusters_second": n_second,
                "cov_psd": fit.psd,
                "n_obs": fit.n_obs,
            }
            row["primary"] = sample == "all_208" and fe == "both" and clustering == PRIMARY_LABEL
            row |= _benchmark_cells(term, e, full_mean_bps, own_mean_bps)
            row |= _ref_cells(term, ref)
            rows.append(row)
    return rows


def _benchmark_cells(term: str, e: Any, full_mean: float, own_mean: float) -> dict[str, Any]:
    """Benchmark columns for the b2 - b1 row, blank otherwise."""
    cells: dict[str, Any] = {}
    for name, share in SHARES.items():
        cells[f"bench_fixed_{name}_bps"] = share * full_mean if term == "b2_minus_b1" else np.nan
        cells[f"excl_fixed_{name}"] = (
            bool(e.ci_low * BPS > -share * full_mean) if term == "b2_minus_b1" else None
        )
        cells[f"bench_own_{name}_bps"] = share * own_mean if term == "b2_minus_b1" else np.nan
        cells[f"excl_own_{name}"] = (
            bool(e.ci_low * BPS > -share * own_mean) if term == "b2_minus_b1" else None
        )
    return cells


def _ref_cells(term: str, ref: dict[str, float]) -> dict[str, Any]:
    """The month-and-anomaly b2 - b1 beside every model row, from the same sample."""
    if term != "b2_minus_b1":
        return {}
    return {f"ref_both_anomaly_month_{k}": v for k, v in ref.items()}


# ---------------------------------------------------------------------------------------------
# Checks against the earlier study's CSV (before anything is written)
# ---------------------------------------------------------------------------------------------


def core_reference() -> pd.DataFrame:
    """The anomaly-month rows of revision2_core_models.csv on the corrected window."""
    core = pd.read_csv(CORE_MODELS)
    return core.loc[
        (core["window_version"] == "dropped")
        & (core["variant"] == "base")
        & (core["clustering"] == "two-way")
    ].copy()


def reproduction_check(panel: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Anomaly-month two-way models against the core CSV; returns a row per term."""
    core = core_reference()
    out = []
    for fe in FE_ORDER:
        fit = fit_two_way(panel, fe, "a")
        ref = core.loc[core["model_id"] == fe]
        for term in ("b1", "b2", "b2_minus_b1"):
            e = getattr(fit, term)
            want = float(ref.loc[ref["term"] == term, "estimate_bps"].iloc[0])
            out.append(_check_row(f"anomaly_month {fe} {term}", e.estimate * BPS, want))
        out.append(
            _check_row(
                f"anomaly_month {fe} b2_minus_b1 se",
                fit.b2_minus_b1.se * BPS,
                float(ref.loc[ref["term"] == "b2_minus_b1", "se_bps"].iloc[0]),
                rtol=1e-7,
            )
        )
    out.append(
        _check_row("predictors in the panel", float(len(names)), float(core["n_anomalies"].iloc[0]))
    )
    return pd.DataFrame(out)


def _check_row(name: str, got: float, want: float, rtol: float = 1e-8) -> dict[str, Any]:
    ok = bool(np.isclose(got, want, rtol=rtol, atol=1e-9))
    return {"check": name, "got": got, "want": want, "pass": ok}


def require(checks: pd.DataFrame) -> None:
    """Stops if any check failed."""
    bad = checks.loc[~checks["pass"].astype(bool)]
    if not bad.empty:
        raise StatsInputError(f"checks failed: {bad['check'].tolist()}")


# ---------------------------------------------------------------------------------------------
# A8: paper counts, models, draws
# ---------------------------------------------------------------------------------------------


def paper_outputs(
    signals: pd.DataFrame, pairs: pd.DataFrame, clear: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(count table, pairs table) for the paper rule, with the subset counted too."""
    merged = pairs.loc[pairs["decision"] == "merged"]
    count = [
        {"metric": "rule", "value": PAPER_RULE},
        {"metric": "predictors", "value": len(signals)},
        {"metric": "distinct Authors/Year strings (before)", "value": signals["raw_key"].nunique()},
        {"metric": "papers after the rule (after)", "value": signals["paper_id"].nunique()},
        {"metric": "pairs merged", "value": len(merged)},
        {
            "metric": "pairs listed as doubtful and kept apart",
            "value": int((pairs["decision"] == "kept apart").sum()),
        },
        {
            "metric": "Authors/Year strings spanning more than one journal",
            "value": len(journal_conflicts(signals)),
        },
        {
            "metric": "papers within the 162 clear predictors",
            "value": signals.loc[signals["signalname"].isin(clear), "paper_id"].nunique(),
        },
    ]
    sizes = signals.groupby("paper_id").size().value_counts().sort_index()
    for size, n_papers in sizes.items():
        count.append({"metric": f"papers with {size} predictor(s)", "value": int(n_papers)})
    count_df = pd.DataFrame(count)
    count_df["label"] = LABEL
    count_df["task"] = "A8"
    return count_df, pairs.assign(task="A8", label=LABEL)


def draws_stage(
    panel: pd.DataFrame, sig_order: Sequence[str], paper_of_sig: np.ndarray, full_mean: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One predictor per paper in each draw. Returns (draw summaries, draw-to-predictor list)."""
    rng = np.random.default_rng(SEED)
    picks = one_per_paper(paper_of_sig, N_DRAWS, rng)
    n_papers = np.unique(paper_of_sig).size
    if picks.shape != (N_DRAWS, n_papers):
        raise StatsInputError("draw matrix has the wrong shape")
    sig_codes = panel["sig"].to_numpy()
    rows: list[dict[str, Any]] = []
    picked: list[dict[str, Any]] = []
    for d in range(N_DRAWS):
        chosen = picks[d]
        if np.unique(paper_of_sig[chosen]).size != n_papers:
            raise StatsInputError("a draw does not hold one predictor per paper")
        sub = panel.loc[np.isin(sig_codes, chosen)]
        fit = fit_two_way(sub, "both", "paper")
        own = pooled_mean_bps(sub)
        b2m1 = fit.b2_minus_b1
        row: dict[str, Any] = {
            "draw": d,
            "n_predictors": len(chosen),
            "b1_bps": fit.b1.estimate * BPS,
            "b2_minus_b1_bps": b2m1.estimate * BPS,
            "b2_minus_b1_se_bps": b2m1.se * BPS,
            "b2_minus_b1_ci_low_bps": b2m1.ci_low * BPS,
            "b2_minus_b1_ci_high_bps": b2m1.ci_high * BPS,
            "own_in_sample_mean_bps": own,
            "bench_fixed_main_bps": SHARES["main_23.7pct"] * full_mean,
            "bench_fixed_larger_bps": SHARES["larger_32pct"] * full_mean,
        }
        for name, share in SHARES.items():
            row[f"excl_fixed_{name}"] = bool(b2m1.ci_low * BPS > -share * full_mean)
            row[f"excl_own_{name}"] = bool(b2m1.ci_low * BPS > -share * own)
        row["zero_excluded"] = bool(b2m1.ci_low > 0 or b2m1.ci_high < 0)
        rows.append(row)
        for code in chosen:
            picked.append(
                {"draw": d, "signalname": sig_order[code], "paper_code": int(paper_of_sig[code])}
            )
    return pd.DataFrame(rows).assign(task="A8", label=LABEL, note=DRAW_NOTE), pd.DataFrame(
        picked
    ).assign(task="A8", label=LABEL)


def draw_summary(draws: pd.DataFrame) -> pd.DataFrame:
    """Median and 2.5 to 97.5 percentile range of the draws, and the exclusion shares.

    Quantity rows are in bps a month (median, p2_5, p97_5). Share rows fill only the share
    column, the fraction of draws in which each draw's own two-way interval excludes the
    benchmark or zero.
    """
    out: list[dict[str, Any]] = []
    for col, name in (("b1_bps", "b1"), ("b2_minus_b1_bps", "b2_minus_b1")):
        lo, med, hi = np.percentile(draws[col], [2.5, 50, 97.5])
        out.append(
            {"quantity": name, "unit": "bps a month", "median": med, "p2_5": lo, "p97_5": hi}
        )
    for name in SHARES:
        out.append(
            {
                "quantity": f"each draw's interval excludes the {name} fall (fixed benchmark)",
                "unit": "share of draws",
                "share": float(draws[f"excl_fixed_{name}"].mean()),
            }
        )
        out.append(
            {
                "quantity": f"each draw's interval excludes the {name} fall (own pooled mean)",
                "unit": "share of draws",
                "share": float(draws[f"excl_own_{name}"].mean()),
            }
        )
    out.append(
        {
            "quantity": "each draw's interval excludes zero",
            "unit": "share of draws",
            "share": float(draws["zero_excluded"].mean()),
        }
    )
    summary = pd.DataFrame(out)
    summary["note"] = DRAW_NOTE
    summary["label"] = LABEL
    summary["task"] = "A8"
    return summary


# ---------------------------------------------------------------------------------------------
# A10: fall at sample end against the in-sample t, with a null simulation
# ---------------------------------------------------------------------------------------------


def pivot_returns(panel: pd.DataFrame, n_sig: int) -> tuple[np.ndarray, np.ndarray]:
    """(values, window) arrays of shape (T, N): decimal returns, and window codes.

    Window codes: 1 in-sample, 2 post-sample, 3 post-publication, 0 not in the panel. Rows are
    calendar months (the m codes) and columns are predictors (the sig codes).
    """
    t_len = int(panel["m"].max()) + 1
    values = np.full((t_len, n_sig), np.nan)
    window = np.zeros((t_len, n_sig), dtype=np.int64)
    codes = np.select(
        [
            panel["in_sample"].to_numpy(dtype=bool),
            panel["post_sample"].to_numpy(dtype=bool),
            panel["post_publication"].to_numpy(dtype=bool),
        ],
        [1, 2, 3],
        0,
    )
    m = panel["m"].to_numpy()
    s = panel["sig"].to_numpy()
    values[m, s] = panel["ret"].to_numpy()
    window[m, s] = codes
    return values, window


def a10_span(values: np.ndarray) -> slice:
    """Source months: from the last month below the coverage threshold to the end.

    Coverage counts the predictors with an observed return in each month. The span starts after
    the last month that falls short, so the resampled months are seen for nearly every predictor.
    """
    n_sig = values.shape[1]
    cover = np.isfinite(values).sum(axis=1)
    short = np.flatnonzero(cover < COVERAGE * n_sig)
    start = int(short[-1]) + 1 if short.size else 0
    if start >= values.shape[0] - 2 * BLOCK:
        raise StatsInputError("too few months with coverage for the source span")
    return slice(start, values.shape[0])


def a10_signal_table(
    values: np.ndarray, window: np.ndarray, sig_order: Sequence[str], meta: pd.DataFrame, obs: Any
) -> pd.DataFrame:
    """Per-predictor window statistics on the real data (in bps a month)."""
    cls = meta.set_index("signalname")["predictability"]
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(sig_order):
        ins = np.flatnonzero((window[:, i] == 1) & np.isfinite(values[:, i]))
        post = np.flatnonzero((window[:, i] == 2) & np.isfinite(values[:, i]))
        pooled = values[np.r_[ins, post], i]
        gaps = int((np.diff(ins) != 1).sum() + (np.diff(post) != 1).sum())
        rows.append(
            {
                "signalname": name,
                "predictability": cls.get(name, ""),
                "n_in_sample": ins.size,
                "n_post_sample": post.size,
                "in_mean_bps": obs.mean_in[0, i] * BPS,
                "in_nw_se_bps": obs.se_in[0, i] * BPS,
                "in_nw_t": obs.t_in[0, i],
                "post_mean_bps": obs.mean_post[0, i] * BPS,
                "post_nw_se_bps": obs.se_post[0, i] * BPS,
                "change_bps": obs.change[0, i] * BPS,
                "change_se_bps": obs.se_change[0, i] * BPS,
                "pooled_mean_bps": float(pooled.mean()) * BPS,
                "in_window_gaps": gaps,
                "in_months_ok": ins.size >= MIN_IN_MONTHS,
                "post_months_ok": post.size >= MIN_POST_MONTHS,
            }
        )
    return pd.DataFrame(rows)


def a10_observed(obs: Any, positive: np.ndarray) -> dict[str, Any]:
    """Real-data slopes with HC3 errors (unweighted, weighted, share) and the Spearman rho."""
    change = obs.change[0]
    t_in = obs.t_in[0]
    w = 1.0 / obs.se_change[0] ** 2
    share = change[positive] / obs.mean_in[0, positive]
    res: dict[str, Any] = {}
    for key, args in (
        ("slope", (change, t_in, None)),
        ("slope_w", (change, t_in, w)),
        ("slope_share", (share, t_in[positive], None)),
    ):
        slope, se, p = hc3_slope(*args)
        res[key] = (slope, se, p)
    res["rho"] = float(spearman_rows(change, t_in)[0])
    return res


def a10_null(
    values: np.ndarray,
    window: np.ndarray,
    obs: Any,
    positive: np.ndarray,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Simulated statistics for three true-mean versions, paired on the same resampled months.

    main: each predictor's constant true mean is its pooled in-sample and post-sample mean.
    shrunk: the same means shrunk toward the precision-weighted mean, with the Newey-West
    standard error of the pooled mean, the same kind of standard error that defines the t.
    shrunk_iid: the same shrinkage with an i.i.d. standard error (first attempt, kept for the
    record; it leaves the simulated t too dispersed).
    Returns (per-version statistics per draw, extra numbers for the checks).
    """
    n_sig = values.shape[1]
    z, _, sds = standardise_by_window(values, window)
    span = a10_span(values)
    rng = np.random.default_rng(SEED)
    z_span, fill_share = fill_missing_from_own(z, span, rng)
    span_len = z_span.shape[0]
    source = source_months(span_len, values.shape[0], BLOCK, N_DRAWS, rng)
    mu = np.empty(n_sig)
    se_iid = np.empty(n_sig)
    se_nw = np.empty(n_sig)
    for i in range(n_sig):
        pooled = values[(window[:, i] == 1) | (window[:, i] == 2), i]
        pooled = pooled[np.isfinite(pooled)]
        mu[i] = pooled.mean()
        se_iid[i] = pooled.std(ddof=1) / np.sqrt(pooled.size)
        # The two windows are disjoint, so the pooled mean is a weighted mean of two window
        # means with no covariance between them.
        n_in = int(np.isfinite(values[window[:, i] == 1, i]).sum())
        n_post = int(np.isfinite(values[window[:, i] == 2, i]).sum())
        se_nw[i] = np.sqrt((n_in * obs.se_in[0, i]) ** 2 + (n_post * obs.se_post[0, i]) ** 2) / (
            n_in + n_post
        )
    versions = {
        "main": mu,
        "shrunk": shrink_means(mu, se_nw),
        "shrunk_iid": shrink_means(mu, se_iid),
    }
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, mean_vec in versions.items():
        sim = null_moments(z_span, sds, window, values, source, mean_vec)
        out[name] = derived_stats(sim, positive)
    extra = {"fill_share": fill_share, "span_start": float(span.start), "span_len": float(span_len)}
    return out, extra


def a10_rows(
    obs_stats: dict[str, Any], sims: dict[str, dict[str, np.ndarray]], obs_t: tuple[float, float]
) -> pd.DataFrame:
    """One row per (version, measure) with the real estimate beside the null range.

    obs_t is the mean and sd across predictors of the real in-sample t, shown above the
    simulated values so the spread of t can be compared.
    """
    rows: list[dict[str, Any]] = [
        {
            "version": "actual",
            "measure": "in_sample_t_mean_and_sd",
            "estimate": obs_t[0],
            "reading": f"actual mean of in-sample t {obs_t[0]:.3f}, "
            f"sd across predictors {obs_t[1]:.3f}",
        }
    ]
    measures = {
        "slope_unweighted": ("slope", obs_stats["slope"]),
        "slope_weighted": ("slope_w", obs_stats["slope_w"]),
        "slope_share": ("slope_share", obs_stats["slope_share"]),
    }
    for version, sim in sims.items():
        for label, (key, (est, se, p)) in measures.items():
            rows.append(_a10_line(version, label, est, se, p, sim[key]))
        rows.append(
            _a10_line(version, "spearman_unweighted", obs_stats["rho"], np.nan, np.nan, sim["rho"])
        )
        rows.append(
            {
                "version": version,
                "measure": "in_sample_t_mean_and_sd",
                "estimate": np.nan,
                "sim_p2_5": float(np.percentile(sim["t_in_mean"], 2.5)),
                "sim_p50": float(np.median(sim["t_in_mean"])),
                "sim_p97_5": float(np.percentile(sim["t_in_mean"], 97.5)),
                "position": "",
                "reading": (
                    f"sim mean of in-sample t {sim['t_in_mean'].mean():.3f}, "
                    f"sd across predictors {sim['t_in_sd'].mean():.3f}"
                ),
            }
        )
    return pd.DataFrame(rows).assign(task="A10", label=LABEL, status="exploratory", note=A10_NOTE)


def _a10_line(
    version: str, label: str, est: float, se: float, p: float, sim: np.ndarray
) -> dict[str, Any]:
    """One row. Slope measures are scaled to bps a month per unit of t; shares and rho are not."""
    if label in SLOPE_MEASURES:
        est, se, sim = est * BPS, se * BPS, sim * BPS
    lo, med, hi = np.percentile(sim, [2.5, 50, 97.5])
    if est < lo:
        pos = "below"
        reading = "more negative than noise alone gives: strong-t predictors fall more"
    elif est > hi:
        pos = "above"
        reading = "above the null range: weaker-t predictors fall more, the selection direction"
    else:
        pos = "inside"
        reading = "inside the null range: no sign of a link beyond noise"
    return {
        "version": version,
        "measure": label,
        "estimate": est,
        "hc3_se": se,
        "hc3_p_two_sided": p,
        "sim_p2_5": lo,
        "sim_p50": med,
        "sim_p97_5": hi,
        "sim_share_at_or_above_estimate": float(np.mean(sim >= est)),
        "position": pos,
        "reading": reading,
    }


def a10_draw_table(sims: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Every simulated draw, long format, for every true-mean version (slopes in bps per t)."""
    frames = []
    for version, sim in sims.items():
        frame = pd.DataFrame({k: v for k, v in sim.items()})
        for key in ("slope", "slope_w"):
            frame[key] = frame[key] * BPS
        frame = frame.rename(columns={"slope": "slope_bps_per_t", "slope_w": "slope_w_bps_per_t"})
        frame.insert(0, "draw", np.arange(frame.shape[0]))
        frame.insert(0, "version", version)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).assign(
        task="A10", label=LABEL, status="exploratory"
    )


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def run() -> dict[str, pd.DataFrame]:
    """Runs A8 and A10 and returns every output table, keyed by file stem."""
    meta = load_family()
    names = meta["signalname"].tolist()
    sig_order = sorted(names)
    base = build_panel(load_long(names), windows_for(names, meta))
    labelled = label_four_windows(base[["anomaly", "date", "ret"]], meta)
    dropped = apply_version(labelled, "dropped")
    if dropped["month"].max() > pd.Period("2023-12", freq="M"):
        raise StatsInputError("a month after 2023-12 reached the panel")
    doc = pd.read_csv(SIGNAL_DOC)
    signals, pairs = paper_table(doc, sig_order)
    paper_of = dict(zip(signals["signalname"], signals["paper_id"], strict=True))
    raw_of = dict(zip(signals["signalname"], signals["raw_key"], strict=True))
    panel = add_codes(dropped, sig_order, paper_of, raw_of)
    clear = set(meta.loc[meta["predictability"] == "1_clear", "signalname"])
    clear_panel = panel.loc[panel["anomaly"].isin(clear)].copy()

    full_mean = pooled_mean_bps(panel)
    checks = reproduction_check(panel, names)
    require(checks)
    h1 = pd.read_csv(H1_PER_ANOMALY)
    h1 = h1.loc[h1["window_version"] == "dropped"].drop_duplicates("signalname")
    h1_map = h1.set_index("signalname")["in_sample_mean_bps"]
    log.info("anomaly-month models reproduce the core CSV (%d checks)", len(checks))

    count_df, pairs_df = paper_outputs(signals, pairs, clear)

    models_frames = []
    for sample, frame, n_pap, n_raw in (
        ("all_208", panel, signals["paper_id"].nunique(), signals["raw_key"].nunique()),
        (
            "clear_162",
            clear_panel,
            signals.loc[signals["signalname"].isin(clear), "paper_id"].nunique(),
            signals.loc[signals["signalname"].isin(clear), "raw_key"].nunique(),
        ),
    ):
        ref_fit = fit_two_way(frame, "both", "a")
        ref = {
            "b2_minus_b1_estimate_bps": ref_fit.b2_minus_b1.estimate * BPS,
            "b2_minus_b1_ci_low_bps": ref_fit.b2_minus_b1.ci_low * BPS,
            "b2_minus_b1_ci_high_bps": ref_fit.b2_minus_b1.ci_high * BPS,
        }
        own = pooled_mean_bps(frame)
        models_frames += model_rows(frame, sample, "paper", PAPER_LABEL, n_pap, full_mean, own, ref)
        models_frames += model_rows(
            frame, sample, "a", PRIMARY_LABEL, frame["a"].nunique(), full_mean, own, ref
        )
        if sample == "all_208":
            # The Authors/Year string before the paper rule, as a cross-check on the merge.
            models_frames += model_rows(
                frame, sample, "raw", "month + Authors/Year", n_raw, full_mean, own, ref
            )
    models = pd.DataFrame(models_frames).assign(task="A8", label=LABEL)

    paper_of_sig = panel.groupby("sig")["paper"].first().reindex(range(len(sig_order))).to_numpy()
    paper_of_sig = paper_of_sig.astype(np.int64)
    draws, draw_signals = draws_stage(panel, sig_order, paper_of_sig, full_mean)
    summary = draw_summary(draws)

    values, window = pivot_returns(panel, len(sig_order))
    obs = observed_moments(values, window)
    positive = obs.mean_in[0] > 0
    obs_stats = a10_observed(obs, positive)
    per_signal = a10_signal_table(values, window, sig_order, meta, obs)
    h1_check = _check_row(
        "in-sample mean vs H1 per-predictor file (max abs bps)",
        float(np.max(np.abs(per_signal["in_mean_bps"] - per_signal["signalname"].map(h1_map)))),
        0.0,
        rtol=0.0,
    )
    h1_check["pass"] = bool(h1_check["got"] < 1e-6)
    checks = pd.concat([checks, pd.DataFrame([h1_check])], ignore_index=True)
    require(checks)
    sims, extra = a10_null(values, window, obs, positive)
    obs_t = (float(per_signal["in_nw_t"].mean()), float(per_signal["in_nw_t"].std(ddof=1)))
    a10 = a10_rows(obs_stats, sims, obs_t)
    a10_draws = a10_draw_table(sims)
    per_signal["share_defined"] = positive
    per_signal = per_signal.assign(task="A10", label=LABEL, status="exploratory", note=A10_NOTE)

    counts_a10 = {
        "predictors": len(sig_order),
        "share_defined": int(positive.sum()),
        "share_mean_nonpositive": int((~positive).sum()),
        "share_t_below_1_96": int((np.abs(per_signal.loc[positive, "in_nw_t"]) < 1.96).sum()),
        "in_months_below_12": int((~per_signal["in_months_ok"]).sum()),
        "post_months_below_24": int((~per_signal["post_months_ok"]).sum()),
        "min_post_months": int(per_signal["n_post_sample"].min()),
        "min_in_months": int(per_signal["n_in_sample"].min()),
        "predictors_with_window_gaps": int((per_signal["in_window_gaps"] > 0).sum()),
        "fill_share": extra["fill_share"],
        "span_start_slot": extra["span_start"],
        "span_months": extra["span_len"],
    }
    log.info("A10 counts: %s", counts_a10)
    extra_checks = pd.DataFrame(
        [{"check": k, "got": float(v), "want": np.nan, "pass": True} for k, v in counts_a10.items()]
    )
    checks = pd.concat([checks, extra_checks], ignore_index=True)
    checks["task"] = np.where(checks["check"].isin(list(counts_a10)), "A10", "A8")
    checks["status"] = np.where(checks["task"] == "A10", "exploratory", "confirmatory check")
    checks["label"] = LABEL
    return {
        "papers": signals.assign(task="A8", label=LABEL),
        "paper_count": count_df,
        "paper_pairs": pairs_df,
        "models": models,
        "draws": draws,
        "draw_summary": summary,
        "draw_signals": draw_signals,
        "a10_signals": per_signal,
        "a10_slopes": a10,
        "a10_sim": a10_draws,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frames = run()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        path = args.out_dir / f"revision2_dependence_{stem}.csv"
        frame.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", path.name, len(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
