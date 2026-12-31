"""Revision round 2, tasks A6 (date swaps) and A9 (power) (post-registration).

Run with BLAS threads capped, since the script starts its own worker processes:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run python scripts/revision2_inference.py --work-dir <scratch dir>
Plan: docs/revision2_plan.md sections 5.4, 5.7 and Amendment 1. Returns come through the locked
loader (no month after 2023-12). Outputs go to results/revision2_inference_*.csv. Finished chains
and power draws are saved in the work directory and reused when the settings match.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as sps

from csa.data.config import REPO_ROOT
from csa.revision import load_family, load_long, power2, shuffle2, windows_for
from csa.revision.contrast import circular_block_indices, fit_contrast
from csa.revision.decay_models import build_panel
from csa.revision.windows2 import apply_version, label_four_windows

log = logging.getLogger("revision2_inference")
OUT = REPO_ROOT / "results"
BPS = 1e4
LABEL = "post-registration"
SEED = 20261230
# Amendment 1.
BURN, THIN, KEPT, CHAINS = 100_000, 10_000, 1000, 4
RHAT_MAX, ESS_MIN = 1.01, 1000.0
# Task A9.
FALLS = np.arange(0.0, 41.0, 5.0)
POWER_DRAWS, BLOCK, TARGET = 1000, 12, 0.8
NW_LAGS = {"hetero_nw12": 12, "hetero_plain": 0}
VERSIONS = ("constant", *NW_LAGS)
RESAMPLERS = ("fixed_design", "rows_design")
EXACT_DRAWS = CHAINS * KEPT
RESAMPLER_NOTES = {
    "fixed_design": (
        "plan version: windows and fixed effects stay put, residuals move; {share:.0%} of cells "
        "on average take the residual from a backup block, which breaks some same-month "
        "correlation and block continuity, so the detectable fall may be optimistic"
    ),
    "rows_design": (
        "sensitivity: whole months resampled with their rows; repeated months can inflate "
        "the two-way se"
    ),
}

KINDS: tuple[shuffle2.Kind, ...] = ("lag", "dates")
EFFECTS = ("b1", "b2_minus_b1")
SWAPPED = {
    "lag": "publication lags swapped; sample starts and ends fixed",
    "dates": "(sample start, sample end, publication) swapped as one set",
}
MAIN = {("lag", "b2_minus_b1"), ("dates", "b1")}
NOTES = {
    ("lag", "b2_minus_b1"): "main test for b2 - b1",
    ("dates", "b1"): "main test for b1",
    ("lag", "b1"): "not a test of b1: sample ends stay fixed, only the post-sample length moves",
    ("dates", "b2_minus_b1"): "not the main test: all three dates move, a joint reassignment",
}
SAME_PAPER = (
    "predictors from the same paper share dates and single predictors are swapped, "
    "so p may be too small"
)
FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(all months, pre-start dropped, predictor metadata) for the 208 predictors."""
    meta = load_family()
    names = meta["signalname"].tolist()
    base = build_panel(load_long(names), windows_for(names, meta))
    labelled = label_four_windows(base[["anomaly", "date", "ret"]], meta)
    return apply_version(labelled, "registered"), apply_version(labelled, "dropped"), meta


def core_estimate(term: str) -> pd.Series:
    """The primary model's row for one term in results/revision2_core_models.csv."""
    models = pd.read_csv(OUT / "revision2_core_models.csv")
    hit = models.loc[
        (models["model_id"] == "both")
        & (models["window_version"] == "dropped")
        & (models["variant"] == "base")
        & (models["clustering"] == "two-way")
        & (models["term"] == term)
    ]
    return hit.iloc[0]


def _check(name: str, got: float, want: float, tol: float) -> dict[str, object]:
    ok = bool(abs(got - want) <= tol)
    row = {"check": name, "value": got, "reference": want, "tolerance": tol, "ok": ok}
    return row | {"label": LABEL}


def _info(name: str, value: float) -> dict[str, object]:
    """A recorded number that has nothing to be checked against."""
    row = {"check": f"info_{name}", "value": value, "reference": np.nan, "tolerance": np.nan}
    return row | {"ok": True, "label": LABEL}


def _require(rows: list[dict[str, object]]) -> None:
    bad = [r for r in rows if not r["ok"]]
    if bad:
        raise SystemExit(f"check failed, stopping: {bad}")


# ---------------------------------------------------------------------------------------------
# A6 date swaps
# ---------------------------------------------------------------------------------------------


def run_chain(
    panel: shuffle2.DatePanel, kind: shuffle2.Kind, chain: int, work: Path
) -> dict[str, Any]:
    """One chain and its statistics, loaded from the work directory if already done."""
    path = work / f"swap_{kind}_{chain}.npz"
    settings = np.array([SEED, KINDS.index(kind), chain, BURN, THIN, KEPT, shuffle2.MIN_MONTHS])
    if path.exists():
        saved = dict(np.load(path))
        if np.array_equal(saved["settings"], settings):
            return saved
    t0 = time.time()
    valid = shuffle2.valid_tokens(panel, kind)
    rng = np.random.default_rng([SEED, KINDS.index(kind), chain])
    # Chain 0 starts from the real dates, the others from assignments built without them.
    start = np.arange(panel.n) if chain == 0 else shuffle2.random_start(valid, rng)
    res = shuffle2.swap_chain(
        valid, shuffle2.token_classes(panel, kind), start, BURN, THIN, KEPT, rng
    )
    out = {
        "settings": settings,
        "start": start,
        "kept": res.kept,
        "stats": shuffle2.chain_statistics(panel, kind, res.kept),
        "counts": np.array([res.attempted, res.accepted, res.changed]),
    }
    np.savez_compressed(path, **out)  # type: ignore[arg-type]
    print(f"chain {kind} {chain}: {time.time() - t0:.0f} s", flush=True)
    return out


def swap_checks(
    panel: shuffle2.DatePanel, chains: dict[shuffle2.Kind, list[dict[str, Any]]]
) -> list[dict[str, object]]:
    """Real dates against the core CSV, and the dense estimator against the row regression."""
    rows: list[dict[str, object]] = []
    real = shuffle2.chain_statistics(panel, "lag", np.arange(panel.n)[None, :])[0] * BPS
    for k, effect in enumerate(EFFECTS):
        want = float(core_estimate(effect)["estimate_bps"])
        rows.append(_check(f"real_dates_{effect}_bps", float(real[k]), want, 1e-8))
    for kind in KINDS:
        for c, chain in enumerate(chains[kind]):
            for d in (0, KEPT // 2, KEPT - 1):
                dates = shuffle2.assigned_dates(panel, kind, chain["kept"][d])
                keep, ps, pp = shuffle2.window_masks(panel, *dates)
                a, m = np.nonzero(keep)
                fit = fit_contrast(panel.y[keep], ps[keep], pp[keep], [m, a], fe=[a, m])
                slow = (fit.b1.estimate, fit.b2_minus_b1.estimate)
                for k, effect in enumerate(EFFECTS):
                    name = f"fast_vs_fit_contrast_{kind}_chain{c}_draw{d}_{effect}_bps"
                    got = float(chain["stats"][d, k]) * BPS
                    rows.append(_check(name, got, slow[k] * BPS, 1e-7))
                short = min(int((keep & ~ps & ~pp).sum(1).min()), int(pp.sum(1).min()))
                name = f"min_window_months_ok_{kind}_chain{c}_draw{d}"
                rows.append(_check(name, float(short >= shuffle2.MIN_MONTHS), 1.0, 0.0))
    return rows


def _diagnostics(x: FloatArray) -> tuple[float, float, str]:
    """(split R-hat, total effective size, status) under the agreement rule of Amendment 1."""
    rhat, ess = shuffle2.split_rhat(x), shuffle2.effective_size(x)
    if np.isnan(rhat):
        return rhat, ess, "undefined, constant"
    return rhat, ess, "pass" if rhat <= RHAT_MAX and ess >= ESS_MIN else "fail"


def swap_summary(
    chains: dict[shuffle2.Kind, list[dict[str, Any]]], real: FloatArray
) -> pd.DataFrame:
    """One row per swap type and effect: mixing first, then the shuffled distribution and p."""
    rows = []
    for kind in KINDS:
        stats = np.stack([c["stats"] for c in chains[kind]]) * BPS
        for k, effect in enumerate(EFFECTS):
            x, est = stats[:, :, k], float(real[k])
            p, low, high = shuffle2.shuffle_p(x, est)
            extreme = (x <= est) if low <= high else (x >= est)
            rhat, ess, coef_status = _diagnostics(x)
            i_rhat, i_ess, ind_status = _diagnostics(extreme.astype(float))
            # Amendment 1 asks for both to pass and calls anything else a failed test.
            if "fail" in (coef_status, ind_status):
                status = "failed: chains disagree"
            elif ind_status.startswith("undefined"):
                status = (
                    "failed under Amendment 1: no draw differs in the tail indicator, so its "
                    f"agreement cannot be computed; coefficient status is {coef_status}"
                )
            else:
                status = "agree"
            q = np.percentile(x, [1, 2.5, 5, 50, 95, 97.5, 99])
            rows.append(
                {
                    "swap": kind,
                    "swapped": SWAPPED[kind],
                    "effect": effect,
                    "main_test_for_this_effect": (kind, effect) in MAIN,
                    "role": NOTES[(kind, effect)],
                    "rhat_coefficient": rhat,
                    "ess_coefficient": ess,
                    "rhat_extreme_indicator": i_rhat,
                    "ess_extreme_indicator": i_ess,
                    "coefficient_status": coef_status,
                    "indicator_status": ind_status,
                    "agreement": status,
                    "estimate_bps": est,
                    "shuffled_mean_bps": x.mean(),
                    "shuffled_sd_bps": x.std(ddof=1),
                    **{
                        f"pct_{name}_bps": value
                        for name, value in zip(
                            ("1", "2_5", "5", "50", "95", "97_5", "99"), q, strict=True
                        )
                    },
                    "min_bps": x.min(),
                    "max_bps": x.max(),
                    "n_draws": x.size,
                    "n_at_or_below_estimate": low,
                    "n_at_or_above_estimate": high,
                    "p_two_sided": np.nan if status.startswith("failed") else p,
                    "p_two_sided_descriptive": p,
                    "caveat": SAME_PAPER,
                    "label": LABEL,
                }
            )
    return pd.DataFrame(rows)


def swap_chain_table(
    panel: shuffle2.DatePanel, chains: dict[shuffle2.Kind, list[dict[str, Any]]]
) -> pd.DataFrame:
    """One row per chain: acceptance, distance from the real dates and autocorrelation."""
    rows = []
    for kind in KINDS:
        classes = shuffle2.token_classes(panel, kind)
        for c, chain in enumerate(chains[kind]):
            attempted, accepted, changed = (int(v) for v in chain["counts"])
            row: dict[str, object] = {
                "swap": kind,
                "chain": c,
                "start": "real dates" if c == 0 else "random valid assignment",
                "seed": f"[{SEED}, {KINDS.index(kind)}, {c}]",
                "burn_in_attempts": BURN,
                "attempts_between_draws": THIN,
                "kept_draws": KEPT,
                "attempted_swaps": attempted,
                "accepted_swaps": accepted,
                "acceptance_rate": accepted / attempted,
                "share_of_attempts_changing_dates": changed / attempted,
                "start_share_dates_differ_from_real": np.mean(classes[chain["start"]] != classes),
                "kept_share_dates_differ_from_real": np.mean(classes[chain["kept"]] != classes),
            }
            for k, effect in enumerate(EFFECTS):
                x = chain["stats"][:, k] * BPS
                row[f"{effect}_mean_bps"] = x.mean()
                row[f"{effect}_sd_bps"] = x.std(ddof=1)
                for lag in (1, 5, 10):
                    row[f"{effect}_autocorr_lag{lag}"] = shuffle2.autocorrelation(x, lag)
            rows.append(row | {"label": LABEL})
    return pd.DataFrame(rows)


def swap_exact(
    panel: shuffle2.DatePanel, chains: list[dict[str, Any]], real: FloatArray
) -> pd.DataFrame:
    """Lag chain against independent exact uniform draws from the nested-set sampler."""
    valid = shuffle2.valid_tokens(panel, "lag")
    rng = np.random.default_rng([SEED, 0, 99])
    perms = np.array([shuffle2.nested_draw(valid, rng) for _ in range(EXACT_DRAWS)])
    exact = shuffle2.chain_statistics(panel, "lag", perms) * BPS
    chain = np.concatenate([c["stats"] for c in chains]) * BPS
    rows = []
    for k, effect in enumerate(EFFECTS):
        for source, x in (("swap_chain", chain[:, k]), ("exact_uniform", exact[:, k])):
            p, low, high = shuffle2.shuffle_p(x, float(real[k]))
            ks = sps.ks_2samp(chain[:, k], exact[:, k])
            q = np.percentile(x, [2.5, 50, 97.5])
            rows.append(
                {
                    "swap": "lag",
                    "effect": effect,
                    "source": source,
                    "n_draws": x.size,
                    "mean_bps": x.mean(),
                    "sd_bps": x.std(ddof=1),
                    "pct_2_5_bps": q[0],
                    "pct_50_bps": q[1],
                    "pct_97_5_bps": q[2],
                    "n_at_or_below_estimate": low,
                    "n_at_or_above_estimate": high,
                    "p_two_sided": p,
                    "ks_statistic_chain_vs_exact": ks.statistic,
                    "ks_p_chain_vs_exact": ks.pvalue,
                    "seed": f"[{SEED}, 0, 99]" if source == "exact_uniform" else "chain seeds",
                    "label": LABEL,
                }
            )
    return pd.DataFrame(rows)


def swap_signals(panel: shuffle2.DatePanel) -> pd.DataFrame:
    """Per predictor: data span, real window months and how many tokens it may hold."""
    keep, ps, pp = shuffle2.window_masks(panel, panel.start, panel.end, panel.pub)
    month = [panel.month[row] for row in panel.present]
    text = [f"{1970 + v // 12}-{v % 12 + 1:02d}" for mo in month for v in (mo[0], mo[-1])]
    lag_valid = shuffle2.valid_tokens(panel, "lag")
    return pd.DataFrame(
        {
            "anomaly": panel.names,
            "first_data_month": text[::2],
            "last_data_month": text[1::2],
            "gap_months": [int(mo[-1] - mo[0] + 1 - mo.size) for mo in month],
            "sample_start_year": panel.start,
            "sample_end_year": panel.end,
            "publication_year": panel.pub,
            "publication_lag_years": panel.pub - panel.end,
            "real_in_sample_months": (keep & ~ps & ~pp).sum(axis=1),
            "real_post_publication_months": pp.sum(axis=1),
            "n_lag_tokens_allowed": lag_valid.sum(axis=1),
            "largest_lag_allowed": np.where(lag_valid, panel.pub - panel.end, -1).max(axis=1),
            "n_date_tokens_allowed": shuffle2.valid_tokens(panel, "dates").sum(axis=1),
            "label": LABEL,
        }
    )


def swap_earlier() -> pd.DataFrame:
    """The round 1 shuffles, copied from their files and labelled with how they differ."""
    specs = (
        (
            "revision_decay_permutation_pairs.csv",
            "(sample end, publication) pairs shuffled, anomaly and month effects",
            "earlier, compromised version",
        ),
        (
            "revision_decay_permutation.csv",
            "publication years only reassigned, pooled model",
            "earlier version, superseded",
        ),
    )
    keys = (
        "actual_coef_bps",
        "n_perm",
        "perm_mean_bps",
        "perm_sd_bps",
        "perm_p05_bps",
        "perm_p95_bps",
        "share_at_or_below",
        "share_at_or_below_plus1",
        "n_draws_with_no_in_sample",
        "n_draws_with_no_post_publication",
        "diag_years_only_fe_share_at_or_below",
    )
    rows = []
    for name, what, status in specs:
        frame = pd.read_csv(OUT / name)
        values = frame.loc[frame["row_type"] == "summary"].set_index("item")["value"].astype(float)
        row: dict[str, object] = {"source_file": name, "status": status, "shuffle": what}
        row |= {key: values.get(key, np.nan) for key in keys}
        row["differences_from_current"] = (
            "coefficient is b2, not b2 - b1; old window (pre-start months counted as in-sample); "
            "one-sided share; no 12-month limits"
        )
        rows.append(row | {"label": LABEL})
    return pd.DataFrame(rows)


def swap_stage(
    panel: shuffle2.DatePanel, chains: dict[shuffle2.Kind, list[dict[str, Any]]]
) -> dict[str, pd.DataFrame]:
    """All A6 tables. Stops if the fast estimator or the real dates do not check out."""
    checks = swap_checks(panel, chains)
    _require(checks)
    real = np.array([float(core_estimate(e)["estimate_bps"]) for e in EFFECTS])
    lag_valid = shuffle2.valid_tokens(panel, "lag")
    checks.append(_check("lag_eligible_sets_nested", float(shuffle2.is_nested(lag_valid)), 1, 0))
    sets = len(np.unique(shuffle2.token_classes(panel, "dates")))
    checks.append(_info("distinct_date_sets", sets))
    draws = pd.concat(
        [
            pd.DataFrame(
                {
                    "swap": kind,
                    "chain": c,
                    "draw": np.arange(KEPT),
                    "b1_bps": chain["stats"][:, 0] * BPS,
                    "b2_minus_b1_bps": chain["stats"][:, 1] * BPS,
                    "label": LABEL,
                }
            )
            for kind in KINDS
            for c, chain in enumerate(chains[kind])
        ],
        ignore_index=True,
    )
    return {
        "swap_chains": swap_chain_table(panel, chains),
        "swap_summary": swap_summary(chains, real),
        "swap_exact": swap_exact(panel, chains["lag"], real),
        "swap_signals": swap_signals(panel),
        "swap_earlier": swap_earlier(),
        "swap_draws": draws,
        "swap_checks": pd.DataFrame(checks),
    }


# ---------------------------------------------------------------------------------------------
# A9 power
# ---------------------------------------------------------------------------------------------


def make_design(dropped: pd.DataFrame) -> power2.Design:
    """The primary model's rows."""
    return power2.Design(
        dropped["a"].to_numpy(dtype=np.int64),
        dropped["m"].to_numpy(dtype=np.int64),
        dropped["post_sample"].to_numpy(dtype=float),
        dropped["post_publication"].to_numpy(dtype=float),
    )


def block_draws(n_months: int) -> NDArray[np.int64]:
    """The same first POWER_DRAWS block draws as task A2's bootstrap."""
    return circular_block_indices(n_months, BLOCK, POWER_DRAWS, np.random.default_rng(SEED))


def run_power(
    design: power2.Design,
    residual: FloatArray,
    taus: dict[str, float],
    resampler: str,
    work: Path,
) -> dict[str, Any]:
    """(draws, versions) estimates and ses at zero common effect for one way of resampling."""
    path = work / f"power_{resampler}.npz"
    n, t = design.shape
    settings = np.array([SEED, POWER_DRAWS, BLOCK, n, t, *(taus[v] for v in NW_LAGS)])
    if path.exists():
        saved = dict(np.load(path))
        if np.array_equal(saved["settings"], settings):
            return saved
    t0 = time.time()
    first = block_draws(t)
    normals = np.random.default_rng([SEED, 2]).standard_normal((POWER_DRAWS, n))
    backup_rng = np.random.default_rng([SEED, 1])
    observed = np.zeros((n, t), dtype=bool)
    grid = np.zeros((n, t))
    observed[design.a, design.m] = True
    grid[design.a, design.m] = residual
    est, se = np.empty((2, POWER_DRAWS, len(VERSIONS)))
    backup_share = np.zeros(POWER_DRAWS)
    for d in range(POWER_DRAWS):
        etas = [np.zeros(n)] + [taus[v] * normals[d] for v in NW_LAGS]
        if resampler == "fixed_design":
            source, backup = power2.fixed_design_sources(observed, first[d], BLOCK, backup_rng)
            moved = grid[design.a, source[design.a, design.m]]
            est[d], se[d] = power2.spread_fits(moved, design, etas)
            backup_share[d] = backup[observed].mean()
        else:
            rows, month = power2.rows_for_months(design.m, first[d])
            picked = power2.Design(
                design.a[rows], month, design.post_sample[rows], design.post_pub[rows]
            )
            est[d], se[d] = power2.spread_fits(residual[rows], picked, etas)
    out = {"settings": settings, "est": est, "se": se, "backup_share": backup_share}
    np.savez_compressed(path, **out)  # type: ignore[arg-type]
    print(f"power {resampler}: {time.time() - t0:.0f} s", flush=True)
    return out


def spread_tables(
    names: Sequence[str], design: power2.Design, fit: power2.PrimaryFit
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """(spread summary, per-predictor contrasts, tau by version in return units)."""
    summary, signals, taus = [], [], {}
    for version, lags in NW_LAGS.items():
        s = power2.signal_spread(fit, design, lags)
        taus[version] = s.tau
        summary.append(
            {
                "version": version,
                "newey_west_lags": lags,
                "used_as_second_version": version == "hetero_nw12",
                "formula": "tau^2 = var(d_i, ddof 1) - mean(se_i^2); tau = sqrt(max(tau^2, 0))",
                "n_predictors": s.contrast.size,
                "mean_d_bps": s.contrast.mean() * BPS,
                "var_d_bps2": s.var_contrast * BPS**2,
                "mean_se2_bps2": s.mean_se2 * BPS**2,
                "tau2_bps2": s.tau2 * BPS**2,
                "tau_bps": s.tau * BPS,
                "negative_variance_set_to_zero": s.tau2 < 0,
                "label": LABEL,
            }
        )
        if s.contrast.size != len(names):
            raise SystemExit("a predictor lacks a window for its own contrast")
        signals.append(
            pd.DataFrame(
                {
                    "anomaly": names,
                    "version": version,
                    "d_bps": s.contrast * BPS,
                    "se_bps": s.se * BPS,
                    "label": LABEL,
                }
            )
        )
    return pd.DataFrame(summary), pd.concat(signals, ignore_index=True), taus


def power_tables(
    results: dict[str, dict[str, Any]], fit: power2.PrimaryFit, benches: dict[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(rejection rates by effect, detectable effects, draws), all in bps."""
    rates, mdes, draws = [], [], []
    for resampler in RESAMPLERS:
        res = results[resampler]
        for k, version in enumerate(VERSIONS):
            est, se = res["est"][:, k] * BPS, res["se"][:, k] * BPS
            head = {
                "resampler": resampler,
                "effects": version,
                "main_text": resampler == "fixed_design" and version != "hetero_plain",
                "note": RESAMPLER_NOTES[resampler].format(
                    share=results["fixed_design"]["backup_share"].mean()
                ),
                "addition_to_plan": resampler == "rows_design" or version == "hetero_plain",
                "seed": SEED,
                "block_months": BLOCK,
            }
            draws.append(
                pd.DataFrame(
                    head | {"draw": np.arange(POWER_DRAWS), "estimate_at_zero_bps": est}
                ).assign(se_bps=se, label=LABEL)
            )
            curves: dict[str, list[float]] = {"reject": [], "reject_fall": []}
            # Extra, not in the plan: critical value that gives 5% size at zero effect.
            crit = float(np.quantile(np.abs(est / se), 0.95))
            adjusted = [float(np.mean(np.abs((est - f) / se) > crit)) for f in FALLS]
            for fall in FALLS:
                out = power2.decisions(est, se, fit.df, float(fall), benches)
                row = head | {"true_fall_bps": fall, "n_draws": POWER_DRAWS}
                for name, flags in out.items():
                    share = float(flags.mean())
                    row[f"rate_{name}"] = share
                    row[f"mc_se_{name}"] = np.sqrt(share * (1 - share) / POWER_DRAWS)
                    if name in curves:
                        curves[name].append(share)
                row["mean_estimate_bps"] = est.mean() - fall
                row["sd_estimate_bps"] = est.std(ddof=1)
                row["mean_se_bps"] = se.mean()
                rates.append(row | {"label": LABEL})
            size = curves["reject"][0]
            mdes.append(
                head
                | {
                    "size_at_zero": size,
                    "size_mc_se": np.sqrt(size * (1 - size) / POWER_DRAWS),
                    "smallest_fall_80pct_power_bps": power2.smallest_detectable(
                        FALLS, np.array(curves["reject"]), TARGET
                    ),
                    "same_counting_only_negative_rejections_bps": power2.smallest_detectable(
                        FALLS, np.array(curves["reject_fall"]), TARGET
                    ),
                    "extra_size_adjusted_80pct_bps": power2.smallest_detectable(
                        FALLS, np.array(adjusted), TARGET
                    ),
                    "extra_size_adjusted_critical_t": crit,
                    "sd_estimate_at_zero_bps": est.std(ddof=1),
                    "mean_se_bps": se.mean(),
                    "real_data_se_bps": fit.se * BPS,
                    **{f"benchmark_{name}_bps": value for name, value in benches.items()},
                    "b1_note": (
                        "b1 is held at its estimate; it and the fixed effects drop out exactly"
                    ),
                    "draws_note": "the same draws are used at every effect size",
                    "label": LABEL,
                }
            )
    return pd.DataFrame(rates), pd.DataFrame(mdes), pd.concat(draws, ignore_index=True)


def benchmarks_bps() -> dict[str, float]:
    """Main and larger benchmark falls from results/revision2_core_benchmarks.csv."""
    table = pd.read_csv(OUT / "revision2_core_benchmarks.csv")
    value = table.groupby("benchmark")["benchmark_fall_bps"].first()
    return {"main": float(value["main_23.7pct"]), "larger": float(value["larger_32pct"])}


def power_checks(
    fit: power2.PrimaryFit, design: power2.Design, results: dict[str, dict[str, Any]]
) -> list[dict[str, object]]:
    """Real fit against the core CSV, and the rows design against task A2's bootstrap draws."""
    core = core_estimate("b2_minus_b1")
    a2 = pd.read_csv(OUT / "revision2_core_bootstrap_draws.csv")
    a2 = a2.loc[a2["model"] == "primary"].sort_values("draw").iloc[:POWER_DRAWS]
    mine = results["rows_design"]["est"][:, 0] * BPS + fit.contrast * BPS
    gap = float(np.max(np.abs(mine - a2["b2_minus_b1"].to_numpy())))
    rows = [
        _check("primary_b2_minus_b1_bps", fit.contrast * BPS, float(core["estimate_bps"]), 1e-8),
        _check("primary_se_bps", fit.se * BPS, float(core["se_bps"]), 1e-8),
        _check("rows_design_vs_a2_bootstrap_max_abs_diff_bps", gap, 0.0, 1e-7),
        _check("n_rows", float(design.a.size), float(core["n_obs"]), 0.0),
    ]
    share = float(results["fixed_design"]["backup_share"].mean())
    rows.append(_info("fixed_design_mean_share_of_cells_from_backup", share))
    return rows


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="where finished chains are saved")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    full, dropped, meta = load_panels()
    panel = shuffle2.date_panel(full, meta)
    design = make_design(dropped)
    fit = power2.primary_fit(dropped["ret"].to_numpy(dtype=float), design)
    spread, signals, taus = spread_tables(panel.names, design, fit)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        swaps = {
            (kind, c): pool.submit(run_chain, panel, kind, c, args.work_dir)
            for kind in KINDS
            for c in range(CHAINS)
        }
        powers = {
            r: pool.submit(run_power, design, fit.residual, taus, r, args.work_dir)
            for r in RESAMPLERS
        }
        chains = {kind: [swaps[(kind, c)].result() for c in range(CHAINS)] for kind in KINDS}
        results = {r: job.result() for r, job in powers.items()}

    frames = swap_stage(panel, chains)
    checks = power_checks(fit, design, results)
    _require(checks)
    rates, mdes, draws = power_tables(results, fit, benchmarks_bps())
    frames |= {
        "power_rates": rates,
        "power_mde": mdes,
        "power_spread": spread,
        "power_signals": signals,
        "power_draws": draws,
        "power_checks": pd.DataFrame(checks),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(args.out_dir / f"revision2_inference_{stem}.csv", index=False)
        log.info("wrote revision2_inference_%s.csv (%d rows)", stem, len(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
