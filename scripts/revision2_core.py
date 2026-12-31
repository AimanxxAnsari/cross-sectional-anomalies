"""Revision round 2, tasks A1 and A2: corrected windows and both effects (post-registration).

Run: uv run python scripts/revision2_core.py [--skip-h4 | --only-h4]
Plan: docs/revision2_plan.md sections 1, 3 and 4. Returns are read through the locked loader
(no month after 2023-12) and results go to results/revision2_core_*.csv. Nothing is written
unless the earlier window first reproduces the earlier study's estimates.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_costs import DEFAULT_LAG, DEFAULT_TIES
from run_registered import run_h1, run_h4, to_long
from scipy import stats as sps

from csa.costs import build_membership, read_signal_panel, rules_from_signal_doc
from csa.costs.spreads import HALF, monthly_leg_spreads
from csa.data import load_returns
from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.revision import load_family, load_long, windows_for
from csa.revision.contrast import (
    ContrastFit,
    Effects,
    Estimate,
    circular_block_indices,
    fit_contrast,
    month_bootstrap,
    month_multiplicities,
)
from csa.revision.decay_models import TREND_ORIGIN_YEAR, build_panel, month_ordinal
from csa.revision.windows2 import (
    VERSIONS,
    WINDOWS,
    Version,
    apply_version,
    label_four_windows,
    window_counts,
)

log = logging.getLogger("revision2_core")
OUT = REPO_ROOT / "results"
RAW = REPO_ROOT / "data" / "raw"
BPS = 1e4
LABEL = "post-registration"
REGISTERED_B2_BPS = -24.3307
REGISTERED_IN_SAMPLE = 110_474
BENCHMARKS = {"main_23.7pct": 0.237, "larger_32pct": 0.32}
POWER_MULTIPLE = 2.80
N_BOOT = 2000
BOOT_BLOCK = 12
BOOT_SEED = 20261230
CUTOFF_2016 = month_ordinal(2016)
BREAK_YEARS = range(1995, 2011)
FE_NAMES = {"pooled": "none", "anomaly": "anomaly", "month": "month", "both": "both"}
CLUSTERINGS = ("month", "two-way")
# The earlier study's model ids, for the reproduction check.
OLD_IDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("pooled", "month"): ("1", "2a"),
    ("pooled", "two-way"): ("2b",),
    ("anomaly", "month"): ("3a1",),
    ("anomaly", "two-way"): ("3a2",),
    ("month", "month"): ("3b1",),
    ("month", "two-way"): ("3b2",),
    ("both", "month"): ("3c1",),
    ("both", "two-way"): ("3c2",),
    ("trend", "month"): ("5",),
    **{(f"break_{y}", "month"): (f"4_{y}",) for y in BREAK_YEARS},
    **{(f"break_fe_{y}", "month"): (f"4fe_{y}",) for y in BREAK_YEARS},
}
# The earlier stacked rows are replaced by task A4, so they are not re-estimated here.
STACKED_PREFIX = "9_"
FIRST_HOLDOUT_YYYYMM = 202401
# The registered H4 code calls the pass flag a turnover check; it compares portfolio sizes.
SIZE_CHECK_OLD = "passed is 1 if turnover validated"
SIZE_CHECK_NEW = "passed is 1 if rebuilt portfolio sizes matched the published leg sizes"


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------


def model_specs(panel: pd.DataFrame) -> list[tuple[str, str, dict[str, np.ndarray]]]:
    """(model id, fixed effects, extra regressors) for every model of the earlier study."""
    specs: list[tuple[str, str, dict[str, np.ndarray]]] = [
        (name, fe, {}) for name, fe in FE_NAMES.items()
    ]
    mo = panel["mo"].to_numpy()
    for prefix, fe in (("break", "none"), ("break_fe", "anomaly")):
        for year in BREAK_YEARS:
            after = (mo > month_ordinal(year)).astype(float)
            specs.append((f"{prefix}_{year}", fe, {"break_after": after}))
    trend = mo / 12.0 + 1970.0 - TREND_ORIGIN_YEAR
    specs.append(("trend", "none", {"trend_per_year": trend}))
    return specs


def fit_model(
    panel: pd.DataFrame,
    fe: str,
    clustering: str,
    extra: dict[str, np.ndarray] | None = None,
    weights: np.ndarray | None = None,
) -> ContrastFit:
    """One decay regression on a versioned panel (see windows2.apply_version)."""
    effects = {
        "none": [],
        "anomaly": [panel["a"]],
        "month": [panel["m"]],
        "both": [panel["a"], panel["m"]],
    }[fe]
    clusters = [panel["m"]] if clustering == "month" else [panel["m"], panel["a"]]
    extras = dict(extra or {})
    if bool(panel["pre_start"].any()):
        extras["pre_start"] = panel["pre_start"].to_numpy(dtype=float)
    return fit_contrast(
        panel["ret"].to_numpy(),
        panel["post_sample"],
        panel["post_publication"],
        clusters,
        fe=effects,
        extra=extras,
        weights=weights,
    )


def equal_weights(panel: pd.DataFrame) -> np.ndarray:
    """One over the number of months kept for the row's predictor."""
    return np.asarray(1.0 / panel.groupby("a")["a"].transform("size"), dtype=float)


def _terms(fit: ContrastFit) -> list[tuple[str, Estimate]]:
    named = [("b1", fit.b1), ("b2", fit.b2), ("b2_minus_b1", fit.b2_minus_b1)]
    others = [n for n in fit.names if n not in ("post_sample", "post_publication")]
    # With a calendar regressor the constant is not the in-sample mean.
    calendar = {"break_after", "trend_per_year"} & set(fit.names)
    level = "constant" if calendar else "in_sample_mean"
    named += [(level if n == "const" else n, fit.combo({n: 1.0})) for n in others]
    return named


def fit_rows(
    model_id: str,
    fe: str,
    version: str,
    variant: str,
    clustering: str,
    panel: pd.DataFrame,
    fit: ContrastFit,
) -> list[dict[str, object]]:
    """Long-format rows (one per term) in bps a month."""
    primary = (model_id, version, variant, clustering) == ("both", "dropped", "base", "two-way")
    head: dict[str, object] = {
        "model_id": model_id,
        "fixed_effects": fe,
        "window_version": version,
        "variant": variant,
        "clustering": clustering,
        "primary": primary,
    }
    tail: dict[str, object] = {
        "n_obs": fit.n_obs,
        "n_anomalies": int(panel["a"].nunique()),
        "n_months": int(panel["m"].nunique()),
        "n_in_sample": int(panel["in_sample"].sum()),
        "last_month": str(panel["month"].max()),
        "cov_min_eigenvalue": fit.min_eig,
        "cov_psd": fit.psd,
        "label": LABEL,
    }
    return [
        head
        | {
            "term": term,
            "estimate_bps": e.estimate * BPS,
            "se_bps": e.se * BPS,
            "t": e.t,
            "p_two_sided": e.p,
            "ci_low_bps": e.ci_low * BPS,
            "ci_high_bps": e.ci_high * BPS,
            "df": e.df,
        }
        | tail
        for term, e in _terms(fit)
    ]


def all_models(panels: dict[Version, pd.DataFrame]) -> pd.DataFrame:
    """Every model x window version x clustering, plus the extra versions on the main window."""
    rows: list[dict[str, object]] = []
    for version, panel in panels.items():
        for model_id, fe, extra in model_specs(panel):
            for clustering in CLUSTERINGS:
                fit = fit_model(panel, fe, clustering, extra)
                rows += fit_rows(model_id, fe, version, "base", clustering, panel, fit)
    main = panels["dropped"]
    short = main.loc[main["mo"] <= CUTOFF_2016].reset_index(drop=True)
    short["a"] = pd.factorize(short["a"], sort=True)[0]
    short["m"] = pd.factorize(short["m"], sort=True)[0]
    for clustering in CLUSTERINGS:
        fit = fit_model(short, "both", clustering)
        rows += fit_rows("both", "both", "dropped", "ends_2016_12", clustering, short, fit)
        for model_id, fe, extra in model_specs(main):
            fit = fit_model(main, fe, clustering, extra, equal_weights(main))
            rows += fit_rows(model_id, fe, "dropped", "equal_weight", clustering, main, fit)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------


def _check(name: str, got: object, want: object, rtol: float = 1e-9) -> dict[str, object]:
    got, want = float(cast(float, got)), float(cast(float, want))
    ok = bool(np.isclose(got, want, rtol=rtol, atol=1e-9))
    return {"check": name, "value": got, "reference": want, "ok": ok, "label": LABEL}


def reproduction_checks(panel: pd.DataFrame) -> pd.DataFrame:
    """The registered window against results/h1_decay_pooled.csv and revision_decay_models.csv.

    Every earlier model is compared except the stacked 9_* rows, which task A4 supersedes. A
    last check fails if any other earlier model was not compared.
    """
    reg = pd.read_csv(OUT / "h1_decay_pooled.csv").iloc[0]
    old = pd.read_csv(OUT / "revision_decay_models.csv").set_index("model_id")
    pooled = fit_model(panel, "none", "month")
    b1, b2 = pooled.b1, pooled.b2
    rows = [
        _check("b2_bps_vs_h1", b2.estimate * BPS, reg["post_publication_bps"]),
        _check("b2_bps_vs_task", round(b2.estimate * BPS, 4), REGISTERED_B2_BPS),
        _check("b2_se_vs_h1", b2.se, reg["post_publication_se"]),
        _check("b2_t_vs_h1", b2.t, reg["post_publication_t"]),
        _check("b1_vs_h1", b1.estimate, reg["post_sample"]),
        _check("n_obs_vs_h1", pooled.n_obs, reg["n_obs"]),
        _check("n_in_sample_vs_h1", int(panel["in_sample"].sum()), REGISTERED_IN_SAMPLE),
    ]
    compared: set[str] = set()
    for model_id, fe, extra in model_specs(panel):
        for clustering in CLUSTERINGS:
            old_ids = OLD_IDS.get((model_id, clustering), ())
            if not old_ids:
                continue
            fit = fit_model(panel, fe, clustering, extra)
            for old_id in old_ids:
                if old_id not in old.index:
                    continue
                ref = old.loc[old_id]
                compared.add(old_id)
                tag = f"old_model_{old_id}"
                rows += [
                    _check(f"{tag}_b2_bps", fit.b2.estimate * BPS, ref["coef_bps"]),
                    _check(f"{tag}_b2_se_bps", fit.b2.se * BPS, ref["se_bps"]),
                    _check(f"{tag}_b1_bps", fit.b1.estimate * BPS, ref["post_sample_coef_bps"]),
                    _check(f"{tag}_b1_t", fit.b1.t, ref["post_sample_t"]),
                    _check(f"{tag}_n_obs", fit.n_obs, ref["n_obs"]),
                ]
    wanted = {i for ids in OLD_IDS.values() for i in ids}
    wanted |= {str(i) for i in old.index if not str(i).startswith(STACKED_PREFIX)}
    rows.append(_check("old_non_stacked_models_not_compared", len(wanted - compared), 0))
    return pd.DataFrame(rows)


def reparameterised_checks(panels: dict[Version, pd.DataFrame]) -> pd.DataFrame:
    """b2 - b1 and its se against the regression on post-any and post-publication dummies."""
    rows = []
    for version, panel in panels.items():
        for model_id, fe in FE_NAMES.items():
            for clustering in CLUSTERINGS:
                diff = fit_model(panel, fe, clustering).b2_minus_b1
                alt = panel.assign(
                    post_sample=panel["post_sample"] | panel["post_publication"],
                )
                # The first dummy is now "after the sample", so the second one is b2 - b1.
                other = fit_model(alt, fe, clustering).b2
                tag = f"{version}_{model_id}_{clustering}"
                rows += [
                    _check(
                        f"reparam_{tag}_estimate_bps", diff.estimate * BPS, other.estimate * BPS
                    ),
                    _check(f"reparam_{tag}_se_bps", diff.se * BPS, other.se * BPS),
                ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Counts, bootstrap, benchmarks
# ---------------------------------------------------------------------------------------------


def count_tables(
    panels: dict[Version, pd.DataFrame], meta: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary of months per window and version, per-predictor counts)."""
    rows: list[tuple[str, str, float]] = []
    for version, panel in panels.items():
        for window in WINDOWS:
            rows.append((f"months_{window}", version, int(panel[window].sum())))
        rows.append(("months_total", version, len(panel)))
        rows.append(("n_anomalies", version, int(panel["anomaly"].nunique())))
    by_signal = {v: window_counts(p) for v, p in panels.items()}
    kept = by_signal["dummy"]
    main_in = by_signal["dropped"]["in_sample"]
    old_in = by_signal["registered"]["in_sample"]
    affected = kept["pre_start"] > 0
    rows += [
        ("pre_start_months", "dummy", int(kept["pre_start"].sum())),
        ("anomalies_with_pre_start_months", "dummy", int(affected.sum())),
        ("pre_start_share_of_registered_in_sample", "dummy",
         float(kept["pre_start"].sum() / old_in.sum())),
        ("min_in_sample_months", "dropped", int(main_in.min())),
        ("anomalies_under_12_in_sample", "dropped", int((main_in < 12).sum())),
    ]  # fmt: skip
    summary = pd.DataFrame(rows, columns=["metric", "window_version", "value"])
    summary["label"] = LABEL
    years = meta.set_index("signalname")
    per = kept.add_prefix("n_").rename_axis("anomaly")
    per.insert(0, "sample_start_year", years.loc[per.index, "sample_start_year"].astype(int))
    per.insert(1, "sample_end_year", years.loc[per.index, "sample_end_year"].astype(int))
    per.insert(2, "publication_year", years.loc[per.index, "year"].astype(int))
    per["n_in_sample_registered"] = old_in
    per["affected"] = affected
    per["under_12_in_sample"] = per["n_in_sample"] < 12
    per["label"] = LABEL
    return summary, per.reset_index()


def run_bootstrap(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(draws in bps, summary) for the primary, pooled and anomaly-effects models."""
    months = np.sort(panel["mo"].unique())
    if not np.array_equal(months, np.arange(months[0], months[-1] + 1)):
        raise SystemExit("calendar months are not contiguous; blocks would skip time")
    rng = np.random.default_rng(BOOT_SEED)
    idx = circular_block_indices(months.size, BOOT_BLOCK, N_BOOT, rng)
    mult = month_multiplicities(idx, months.size)
    x = panel[["post_sample", "post_publication"]].to_numpy(dtype=float)
    draws, summary = [], []
    models: tuple[tuple[str, str, Effects], ...] = (
        ("primary", "both", "both"),
        ("pooled", "none", "none"),
        ("anomaly", "anomaly", "unit"),
    )
    for model, fe, effects in models:
        res = month_bootstrap(
            panel["ret"].to_numpy(), x, ("post_sample", "post_publication"),
            panel["mo"], panel["a"], mult, effects,
        )  # fmt: skip
        frame = pd.DataFrame(res.coefs * BPS, columns=list(res.names))
        out = pd.DataFrame(
            {
                "model": model,
                "draw": np.arange(N_BOOT),
                "b1": frame["post_sample"],
                "b2": frame["post_publication"],
                "b2_minus_b1": frame["post_publication"] - frame["post_sample"],
                "in_sample_mean": frame.get("const", np.nan),
                "anomalies_without_months": res.units_lost,
                "label": LABEL,
            }
        )
        draws.append(out)
        point = fit_model(panel, fe, "two-way")
        for term, est in _terms(point):
            vals = out[term].dropna()
            lo, hi = np.percentile(vals, [2.5, 97.5])
            summary.append(
                {
                    "model": model,
                    "term": term,
                    "estimate_bps": est.estimate * BPS,
                    "boot_se_bps": float(vals.std(ddof=1)),
                    "pct_2_5_bps": lo,
                    "pct_97_5_bps": hi,
                    "n_draws": N_BOOT,
                    "n_not_estimable": int(out[term].isna().sum()),
                    "draws_losing_an_anomaly": int((res.units_lost > 0).sum()),
                    "max_anomalies_lost": int(res.units_lost.max()),
                    "block_months": BOOT_BLOCK,
                    "seed": BOOT_SEED,
                    "label": LABEL,
                }
            )
    return pd.concat(draws, ignore_index=True), pd.DataFrame(summary)


def benchmark_table(models: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    """Each benchmark against the interval for b2 - b1, fixed and with a resampled mean.

    A fall as large as the benchmark is excluded when the lower bound of b2 - b1 is above
    minus (share x in-sample mean). With the mean allowed to vary, each draw gives
    b2 - b1 (primary model) + share x in-sample mean (pooled model, same months), and the fall
    is excluded when the 2.5th percentile of that sum is above zero.
    """

    def pick(model_id: str, variant: str, clustering: str, term: str) -> pd.Series:
        hit = models.loc[
            (models["model_id"] == model_id)
            & (models["window_version"] == "dropped")
            & (models["variant"] == variant)
            & (models["clustering"] == clustering)
            & (models["term"] == term)
        ]
        return hit.iloc[0]

    mean = float(pick("pooled", "base", "month", "in_sample_mean")["estimate_bps"])
    primary = draws.loc[draws["model"] == "primary"].set_index("draw")
    pooled = draws.loc[draws["model"] == "pooled"].set_index("draw")
    rows = []
    for name, share in BENCHMARKS.items():
        bench = share * mean
        head = {
            "benchmark": name,
            "share": share,
            "in_sample_mean_bps": mean,
            "benchmark_fall_bps": bench,
        }
        for variant in ("base", "ends_2016_12", "equal_weight"):
            for clustering in CLUSTERINGS:
                r = pick("both", variant, clustering, "b2_minus_b1")
                mde = POWER_MULTIPLE * r["se_bps"]
                rows.append(
                    head
                    | {
                        "interval": f"analytic_{clustering}",
                        "variant": variant,
                        "primary": bool(r["primary"]),
                        "estimate_bps": r["estimate_bps"],
                        "ci_low_bps": r["ci_low_bps"],
                        "ci_high_bps": r["ci_high_bps"],
                        "excludes_fall_this_large": bool(r["ci_low_bps"] > -bench),
                        "includes_zero": bool(r["ci_low_bps"] <= 0 <= r["ci_high_bps"]),
                        "mde_2_80_se_bps": mde,
                        "mde_smaller_than_benchmark": bool(mde < bench),
                    }
                )
        r = pick("both", "base", "two-way", "b2_minus_b1")
        diff = primary["b2_minus_b1"]
        summed = (diff + share * pooled["in_sample_mean"]).dropna()
        for interval, sample, shift in (
            ("bootstrap_fixed_mean", diff.dropna(), 0.0),
            ("bootstrap_varying_mean_sum", summed, bench),
        ):
            lo, hi = np.percentile(sample, [2.5, 97.5])
            estimate = r["estimate_bps"] + shift
            se = float(sample.std(ddof=1))
            rows.append(
                head
                | {
                    "interval": interval,
                    "variant": "base",
                    "primary": False,
                    "estimate_bps": estimate,
                    "ci_low_bps": lo,
                    "ci_high_bps": hi,
                    "excludes_fall_this_large": bool(lo > (-bench if shift == 0.0 else 0.0)),
                    "includes_zero": bool(lo <= 0 <= hi) if shift == 0.0 else np.nan,
                    "mde_2_80_se_bps": POWER_MULTIPLE * se,
                    "mde_smaller_than_benchmark": bool(POWER_MULTIPLE * se < bench),
                }
            )
    out = pd.DataFrame(rows)
    summed_row = out["interval"] == "bootstrap_varying_mean_sum"
    # A detectable effect has no meaning for the shifted sum, only for b2 - b1 itself.
    out["mde_smaller_than_benchmark"] = out["mde_smaller_than_benchmark"].where(~summed_row)
    out["mde_2_80_se_bps"] = out["mde_2_80_se_bps"].where(~summed_row)
    out["interval_is_for"] = np.where(
        summed_row,
        "(b2 - b1) + share x pooled in-sample mean, same draw; excluded if ci_low_bps > 0",
        "b2 - b1; excluded if ci_low_bps > -benchmark_fall_bps",
    )
    out["label"] = LABEL
    return out


# ---------------------------------------------------------------------------------------------
# H1 and H4
# ---------------------------------------------------------------------------------------------


def drop_pre_start(returns: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Loader output without the months before each predictor's first sample year.

    Every row's signal must have a start year in meta, so filter returns to meta's signals
    first. Raises StatsInputError otherwise, rather than keeping months it cannot date.
    """
    start = returns["signalname"].map(meta.set_index("signalname")["sample_start_year"])
    if start.isna().any():
        unknown = sorted(map(str, returns.loc[start.isna(), "signalname"].unique()))
        raise StatsInputError(f"no sample start year for {unknown[:5]} ({len(unknown)} signals)")
    before = pd.to_datetime(returns["date"]).dt.year < start
    return returns.loc[~before].reset_index(drop=True)


def run_h1_both(
    returns: pd.DataFrame, meta: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H1 with the registered code on both windows. Returns (pooled, per anomaly, checks)."""
    names = meta["signalname"].tolist()
    windows = windows_for(names, meta)
    returns = returns.loc[returns["signalname"].isin(names)]
    pooled, per = [], []
    for version, frame in (("registered", returns), ("dropped", drop_pre_start(returns, meta))):
        table, one, dropped = run_h1(to_long(frame, names), windows, REGISTERED)
        one = one.rename(columns={"label": "fit"})
        table = table.assign(window_version=version, dropped_min_obs=len(dropped))
        one = one.assign(window_version=version)
        for frame_out in (one, table):
            t = frame_out["post_publication_t"]
            frame_out["post_publication_p_two_sided"] = 2 * sps.t.sf(t.abs(), frame_out["df"])
            frame_out["label"] = LABEL
        t_s = one["post_sample"] / one["post_sample_se"]
        one["post_sample_p_two_sided"] = 2 * sps.t.sf(t_s.abs(), one["df"])
        pooled.append(one)
        per.append(table)
    ref = pd.read_csv(OUT / "h1_decay_per_anomaly.csv").set_index("signalname")
    mine = per[0].set_index("signalname").loc[ref.index]
    checks = [
        _check(
            f"h1_per_anomaly_max_abs_diff_{col}",
            float((mine[col] - ref[col]).abs().max(skipna=False)),
            0.0,
        )
        for col in ("in_sample_mean", "post_publication", "post_publication_t")
    ]
    return (
        pd.concat(pooled, ignore_index=True),
        pd.concat(per, ignore_index=True),
        pd.DataFrame(checks),
    )


def _spread_table() -> pd.DataFrame:
    """BidAskSpread by stock-month, filtered at read so no month from 2024 is loaded."""
    raw = pq.read_table(
        RAW / "Predictors.parquet",
        columns=["permno", "yyyymm", "BidAskSpread"],
        filters=[("yyyymm", "<", FIRST_HOLDOUT_YYYYMM)],
    ).to_pandas()
    ym = raw["yyyymm"].astype("int64")
    return pd.DataFrame(
        {
            "permno": raw["permno"].astype("int64"),
            "month": (ym // 100) * 12 + ym % 100 - 1,
            "value": raw["BidAskSpread"],
        }
    )


def rebuild_spreads(leg: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """In-sample average half-spread per H4 signal, with and without pre-start months.

    Signals and spreads only, no returns. Same rules as scripts/build_costs.py (lag 1,
    inclusive ties, mean over months of the mean of the two legs).
    """
    doc = pd.read_csv(RAW / "SignalDoc.csv").set_index("Acronym")
    fam = meta.set_index("signalname")
    spread = _spread_table()
    end_month = (FIRST_HOLDOUT_YYYYMM // 100) * 12
    rows = []
    for name in leg["signalname"]:
        row = cast(pd.Series, doc.loc[name]).copy()
        row["Acronym"] = name
        rules = rules_from_signal_doc(row, signal_lag=DEFAULT_LAG, ties=DEFAULT_TIES)
        panel = read_signal_panel(RAW / "Predictors.parquet", name)
        panel = panel.loc[panel["yyyymm"] < FIRST_HOLDOUT_YYYYMM]
        members = build_membership(panel, rules)
        members = members.loc[members["month"] < end_month]
        sp = monthly_leg_spreads(members, spread)
        both = sp[["long_mean", "short_mean"]].mean(axis=1)
        start = int(cast(Any, fam.loc[name, "sample_start_year"]))
        end = int(cast(Any, fam.loc[name, "sample_end_year"]))
        out: dict[str, object] = {"signalname": name}
        for version, first in (("registered", 0), ("dropped", start * 12)):
            mask = (sp["month"] >= first) & (sp["month"] <= end * 12 + 11)
            s = sp.loc[mask]
            members_n = s["n_long"].sum() + s["n_short"].sum()
            valid = s["valid_long"].sum() + s["valid_short"].sum()
            out[f"half_spread_in_sample_{version}"] = HALF * float(both.loc[mask].mean())
            out[f"coverage_in_sample_{version}"] = valid / members_n if members_n else np.nan
            out[f"months_with_spread_{version}"] = int(both.loc[mask].notna().sum())
        rows.append(out)
        log.info("spread %s", name)
    result = pd.DataFrame(rows)
    result["half_spread_in_sample_frozen"] = leg["half_spread_in_sample"].to_numpy()
    result["label"] = LABEL
    return result


def run_h4_both(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H4 on both windows. Returns (regressions, spreads, checks); stops if not reproduced."""
    family = load_family(h2_only=False)
    leg = pd.read_csv(OUT / "leg_spreads.csv")
    spreads = rebuild_spreads(leg, family)
    gap = (
        spreads["half_spread_in_sample_registered"] - spreads["half_spread_in_sample_frozen"]
    ) * (BPS)
    checks = [_check("h4_spread_max_abs_diff_bps", float(gap.abs().max(skipna=False)), 0.0)]
    if spreads["half_spread_in_sample_dropped"].isna().any():
        raise StatsInputError("a signal has no in-sample spread on the corrected window")
    used = family.loc[family["signalname"].isin(leg["signalname"])]
    returns = returns.loc[returns["signalname"].isin(leg["signalname"])]
    frames = []
    for version, frame in (("registered", returns), ("dropped", drop_pre_start(returns, used))):
        legs = leg.copy()
        if version == "dropped":
            values = spreads["half_spread_in_sample_dropped"].to_numpy()
            legs["half_spread_in_sample"] = values
        res = run_h4(frame, family, legs, REGISTERED)
        res["units"] = res["units"].str.replace(SIZE_CHECK_OLD, SIZE_CHECK_NEW, regex=False)
        k = res["model"].map({"primary": 2, "secondary_with_pass_dummy": 3})
        res["p_two_sided"] = 2 * sps.t.sf(res["t"].abs(), res["n"] - k)
        frames.append(res.assign(window_version=version, label=LABEL))
    out = pd.concat(frames, ignore_index=True)
    ref = pd.read_csv(OUT / "h4.csv")
    old = out.loc[out["window_version"] == "registered"].reset_index(drop=True)
    for i, r in ref.iterrows():
        tag = f"h4_{r['model']}_{r['term']}"
        for col in ("estimate", "se", "n"):
            checks.append(_check(f"{tag}_{col}", old.loc[cast(int, i), col], r[col], rtol=1e-8))
    return out, spreads, pd.DataFrame(checks)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def _require(checks: pd.DataFrame) -> None:
    bad = checks.loc[~checks["ok"].astype(bool)]
    if len(bad):
        raise SystemExit(f"reproduction failed, stopping:\n{bad.to_string(index=False)}")


def _write(frames: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(out_dir / f"revision2_core_{stem}.csv", index=False)
        log.info("wrote revision2_core_%s.csv (%d rows)", stem, len(frame))


Stage = tuple[dict[str, pd.DataFrame], list[pd.DataFrame]]


def main_stage() -> Stage:
    """A1 (windows, counts, H1) and A2 (models, bootstrap, benchmarks): (files, checks)."""
    meta = load_family()
    names = meta["signalname"].tolist()
    base = build_panel(load_long(names), windows_for(names, meta))
    labelled = label_four_windows(base[["anomaly", "date", "ret"]], meta)
    panels: dict[Version, pd.DataFrame] = {v: apply_version(labelled, v) for v in VERSIONS}

    repro = reproduction_checks(panels["registered"])
    _require(repro)
    log.info("registered window reproduced (%d checks)", len(repro))
    reparam = reparameterised_checks(panels)
    _require(reparam)

    t0 = time.time()
    models = all_models(panels)
    log.info("models: %.0f s", time.time() - t0)
    counts, per_signal = count_tables(panels, meta)
    t0 = time.time()
    draws, boot = run_bootstrap(panels["dropped"])
    log.info("bootstrap: %.0f s", time.time() - t0)

    returns = load_returns(RAW / "PredictorPortsFull.parquet")
    h1, h1_per, h1_checks = run_h1_both(returns, meta)
    frames = {
        "checks": pd.concat([repro, reparam, h1_checks], ignore_index=True),
        "counts": counts,
        "signals": per_signal,
        "models": models,
        "bootstrap": boot,
        "bootstrap_draws": draws,
        "benchmarks": benchmark_table(models, draws),
        "h1": h1,
        "h1_per_anomaly": h1_per,
    }
    return frames, [repro, reparam, h1_checks]


def h4_stage() -> Stage:
    """H4 with the in-sample mean and half-spread recomputed: (files, checks)."""
    t0 = time.time()
    returns = load_returns(RAW / "PredictorPortsFull.parquet")
    res, spreads, checks = run_h4_both(returns)
    log.info("H4: %.0f s", time.time() - t0)
    return {"h4_checks": checks, "h4_spreads": spreads, "h4": res}, [checks]


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--skip-h4", action="store_true")
    group.add_argument("--only-h4", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stages = []
    if not args.only_h4:
        stages.append(main_stage())
    if not args.skip_h4:
        stages.append(h4_stage())
    for _, checks in stages:
        for check in checks:
            _require(check)
    for frames, _ in stages:
        _write(frames, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
