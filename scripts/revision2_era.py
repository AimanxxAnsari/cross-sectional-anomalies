"""Revision round 2, tasks A5 (calendar time) and A7 (imprecise dates), post-registration.

Run: uv run python scripts/revision2_era.py
Plan: docs/revision2_plan.md sections 5.2 and 5.5. Returns are read through the locked loader
(no month after 2023-12) and results go to results/revision2_era_*.csv. Nothing is written
unless the original-portfolio models first reproduce results/revision2_core_models.csv.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.revision import era2 as era
from csa.revision import load_family, load_long
from csa.revision.contrast import ContrastFit, fit_contrast
from csa.revision.decay_models import same_month_table

Row = dict[str, object]

log = logging.getLogger("revision2_era")
OUT = REPO_ROOT / "results"
RAW = REPO_ROOT / "data" / "raw"
BPS = 1e4
LABEL = "post-registration"
BREAK_YEARS = range(1995, 2011)
SHARES = {"23.7pct": 0.237, "32pct": 0.32}
ORIGINAL_FILE = "PredictorPortsFull.parquet"
ALT_FILES = {
    "vw_deciles": "PredictorAltPorts_DecilesVW.parquet",
    "nyse20": "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet",
}
BASE_MODELS = {"pooled": "none", "anomaly": "anomaly", "month": "month", "both": "both"}
DATE_VARIANTS: tuple[tuple[str, str, int], ...] = (
    ("publication_minus_1", "year", -1),
    ("publication_plus_1", "year", 1),
    ("publication_plus_2", "year", 2),
    ("sample_end_minus_1", "sample_end_year", -1),
    ("sample_end_plus_1", "sample_end_year", 1),
)
DATE_NOTE = (
    "Working-paper dates are not in the data; publication year minus 1 is only a stand-in. "
    "One date moves at a time."
)


def model_list() -> list[tuple[str, str, int | None]]:
    """(model id, fixed effects, break year) for the four base and two break-year families."""
    specs: list[tuple[str, str, int | None]] = [(k, v, None) for k, v in BASE_MODELS.items()]
    for prefix, fe in (("break", "none"), ("break_fe", "anomaly")):
        specs += [(f"{prefix}_{y}", fe, y) for y in BREAK_YEARS]
    return specs


def fit_rows(fit: ContrastFit, head: dict[str, object], panel: pd.DataFrame) -> list[Row]:
    """One row per term (b1, b2, b2 - b1 and the other coefficients), in bps a month."""
    terms = [("b1", fit.b1), ("b2", fit.b2), ("b2_minus_b1", fit.b2_minus_b1)]
    for name in fit.names:
        if name not in ("post_sample", "post_publication"):
            level = "constant" if "break_after" in fit.names else "in_sample_mean"
            terms.append((level if name == "const" else name, fit.combo({name: 1.0})))
    tail = {
        "n_obs": fit.n_obs,
        "n_anomalies": int(panel["a"].nunique()),
        "n_months": int(panel["m"].nunique()),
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
        for term, e in terms
    ]


def run_specs(
    panel: pd.DataFrame,
    specs: Sequence[tuple[str, str, int | None]],
    head: dict[str, object],
) -> list[Row]:
    """Every spec under both clusterings. A spec that cannot be estimated gets a failed row."""
    rows: list[Row] = []
    for model_id, fe, year in specs:
        for clustering in era.CLUSTERINGS:
            top = head | {"model_id": model_id, "fixed_effects": fe, "clustering": clustering}
            try:
                fit = era.fit_spec(panel, fe, clustering, year)
            except StatsInputError as exc:
                rows.append(top | {"term": "not_estimated", "note": str(exc), "label": LABEL})
                continue
            rows += fit_rows(fit, top, panel)
    return rows


def add_benchmarks(models: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """b2 - b1 intervals against shares of the same panel's pooled in-sample mean.

    keys identify a panel. The mean is the pooled model's constant with month clustering (the
    point estimate does not depend on clustering), never a break model's constant.
    """
    pooled = models.loc[
        (models["model_id"] == "pooled")
        & (models["clustering"] == "month")
        & (models["term"] == "in_sample_mean"),
        [*keys, "estimate_bps"],
    ].rename(columns={"estimate_bps": "in_sample_mean_bps"})
    out = models.loc[models["term"] == "b2_minus_b1"].merge(pooled, on=keys, validate="m:1")
    for name, share in SHARES.items():
        out[f"benchmark_{name}_bps"] = share * out["in_sample_mean_bps"]
        out[f"excludes_fall_{name}"] = out["ci_low_bps"] > -out[f"benchmark_{name}_bps"]
    out["includes_zero"] = (out["ci_low_bps"] <= 0) & (out["ci_high_bps"] >= 0)
    keep = [
        *keys,
        "model_id",
        "clustering",
        "estimate_bps",
        "se_bps",
        "ci_low_bps",
        "ci_high_bps",
        "includes_zero",
        "in_sample_mean_bps",
        *[f"{p}_{n}{s}" for n in SHARES for p, s in (("benchmark", "_bps"), ("excludes_fall", ""))],
        "label",
    ]
    return out[keep]


# ---------------------------------------------------------------------------------------------
# A5
# ---------------------------------------------------------------------------------------------


def sample_panels(
    meta: pd.DataFrame, original: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Panels for every sample, and the list of predictors missing or short in each file."""
    names = meta["signalname"].tolist()
    panels = {"original_208": original}
    listed: list[dict[str, object]] = []
    for tag, filename in ALT_FILES.items():
        alt = era.dropped_panel(load_long(names, path=RAW / filename), meta)
        present = sorted(alt["anomaly"].unique())
        counts = era.short_windows(alt)
        short = counts.loc[counts["under_12_in_sample"] | counts["under_12_post_publication"]]
        for name in sorted(set(names) - set(present)):
            listed.append({"file": filename, "signalname": name, "reason": "not in file"})
        for r in short.to_dict("records"):
            listed.append(
                {
                    "file": filename,
                    "signalname": r["anomaly"],
                    "reason": "under 12 in-sample or post-publication months after pre-start drop",
                    "n_in_sample": r["n_in_sample"],
                    "n_post_sample": r["n_post_sample"],
                    "n_post_publication": r["n_post_publication"],
                }
            )
        panels[tag] = alt
        panels[f"original_on_{tag}_signals"] = era.on_signals(original, present)
        panels[f"original_on_{tag}_signal_months"] = era.on_signal_months(original, alt)
        if len(short):
            enough = sorted(set(present) - set(short["anomaly"]))
            panels[f"{tag}_min12"] = era.on_signals(alt, enough)
            panels[f"original_on_{tag}_min12_signals"] = era.on_signals(original, enough)
        if not listed or all(row["file"] != filename for row in listed):
            listed.append({"file": filename, "signalname": "", "reason": "none missing or short"})
    missing = pd.DataFrame(listed)
    missing["label"] = LABEL
    return panels, missing


def a5_models(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Base and break-year models for every sample."""
    rows: list[Row] = []
    for sample, panel in panels.items():
        rows += run_specs(panel, model_list(), {"sample": sample})
        log.info("A5 models: %s", sample)
    out = pd.DataFrame(rows)
    # The original 208 break models were already run in A2. A matched set that drops nothing is
    # the same panel again.
    original = panels["original_208"]
    same = [k for k, v in panels.items() if k != "original_208" and len(v) == len(original)]
    out["source"] = np.select(
        [out["sample"] == "original_208", out["sample"].isin(same)],
        ["reproduces revision2_core_models.csv", "duplicate of original_208 (nothing dropped)"],
        default="new in A5",
    )
    return out


def reproduction(models: pd.DataFrame, core: pd.DataFrame) -> pd.DataFrame:
    """Compare the original-portfolio rows with the A2 results, term by term."""
    keys = ["model_id", "clustering", "term"]
    ref = core.loc[(core["window_version"] == "dropped") & (core["variant"] == "base")]
    mine = models.loc[models["sample"] == "original_208"]
    both = mine.merge(ref, on=keys, how="left", suffixes=("", "_core"), validate="1:1")
    rows = []
    for col in ("estimate_bps", "se_bps", "ci_low_bps", "ci_high_bps", "n_obs"):
        gap = (both[col] - both[f"{col}_core"]).abs()
        rows.append(
            {
                "check": f"max_abs_diff_{col}",
                "n_compared": int(gap.notna().sum()),
                "n_rows": len(both),
                "value": float(gap.max(skipna=False)),
                "ok": bool((gap <= 1e-6).all()),
                "label": LABEL,
            }
        )
    return pd.DataFrame(rows)


def same_month(panel: pd.DataFrame) -> pd.DataFrame:
    """Published minus unpublished by era, both control groups, with 95% intervals."""
    out = same_month_table(panel)
    half = sps.t.ppf(0.975, out["n_months"] - 1) * out["se_bps"]
    out["ci_low_bps"] = out["mean_diff_bps"] - half
    out["ci_high_bps"] = out["mean_diff_bps"] + half
    out["control"] = out["contrast"].map(
        {"unpublished": "all unpublished", "post_sample": "past sample end only"}
    )
    order = {e: i for i, e in enumerate(["all", *out.loc[out["era"] != "all", "era"].unique()])}
    out = out.assign(_o=out["era"].map(order)).sort_values(["_o", "contrast"], kind="stable")
    out["sample"] = "original_208, pre-start months dropped"
    return out.drop(columns=["_o", "p_less", "description"])


# ---------------------------------------------------------------------------------------------
# A5: why the break-year models differ from the month-effects model
# ---------------------------------------------------------------------------------------------


def gap_tables(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per break year, pair and term; the same split by calendar year)."""
    summary, years = [], []
    for anomaly_fe, pair in ((False, "break_vs_month"), (True, "break_fe_vs_both")):
        for year in BREAK_YEARS:
            for term in era.TERMS:
                gap = era.break_gap(panel, year, anomaly_fe=anomaly_fe, term=term)
                diff = gap.b_break - gap.b_month
                head = {"pair": pair, "break_year": year, "term": term}
                row = head | {
                    "break_model_bps": gap.b_break * BPS,
                    "month_model_bps": gap.b_month * BPS,
                    "cross_month_bps": gap.b_cross * BPS,
                    "within_month_share": gap.within_share,
                    "gap_bps": diff * BPS,
                    "gap_sum_of_parts_bps": float(gap.rows["gap_part"].sum()) * BPS,
                }
                for clustering, se in gap.gap_se.items():
                    key = clustering.replace("-", "_")
                    row[f"gap_se_{key}_bps"] = se * BPS
                    row[f"gap_t_{key}"] = diff / se
                summary.append(row | {"label": LABEL})
                by_year = era.gap_by_year(gap)
                by_year["gap_part_bps"] = by_year.pop("gap_part") * BPS
                tags = pd.DataFrame([head | {"label": LABEL}])
                years.append(by_year.merge(tags, how="cross"))
    return pd.DataFrame(summary), pd.concat(years, ignore_index=True)


def calendar_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean return and counts by calendar year and window."""
    out = era.calendar_means(panel)
    out["mean_bps"] = out.pop("mean") * BPS
    return out.assign(label=LABEL)


def _period(year: pd.Series, edges: dict[str, int]) -> pd.Series:
    """Label years by the first period whose last year is not before them."""
    labels = list(edges)
    pos = np.searchsorted(np.array(list(edges.values())), year.to_numpy())
    return pd.Series([labels[i] for i in pos], index=year.index, name="period")


def period_tables(gap_years: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """(gap split summed over periods, window counts and means by period)."""
    edges = {"to_1989": 1989, "1990_1999": 1999, "2000_2002": 2002, "2003_on": 9999}
    gaps = gap_years.assign(period=_period(gap_years["year"], edges))
    keys = ["pair", "break_year", "term", "period"]
    parts = ["gap_part_bps", "share_z2_break", "share_z2_month"]
    gaps = gaps.groupby(keys, sort=False)[parts].sum().reset_index().assign(label=LABEL)
    period = _period(1970 + panel["mo"] // 12, edges)
    means = panel.groupby([period, panel["window"]])["ret"].agg(n_obs="size", mean_bps="mean")
    means["mean_bps"] *= BPS
    return gaps, means.reset_index().assign(label=LABEL)


def overlap_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Window by side-of-break counts and means for every break year."""
    out = pd.concat([era.overlap(panel, y) for y in BREAK_YEARS], ignore_index=True)
    out["mean_bps"] = out.pop("mean") * BPS
    return out.assign(label=LABEL)


def _diag_fit(
    panel: pd.DataFrame,
    fe: str,
    clustering: str,
    cols: dict[str, np.ndarray],
) -> ContrastFit:
    clusters = [panel["m"]] if clustering == "month" else [panel["m"], panel["a"]]
    effects = {
        "none": [],
        "anomaly": [panel["a"]],
        "month": [panel["m"]],
        "both": [panel["a"], panel["m"]],
    }[fe]
    first, second, *rest = cols.items()
    if (first[0], second[0]) != ("post_sample", "post_publication"):
        raise StatsInputError("the first two columns must be the window dummies")
    return fit_contrast(
        panel["ret"].to_numpy(), first[1], second[1], clusters, fe=effects, extra=dict(rest)
    )


def diagnostics(panel: pd.DataFrame) -> pd.DataFrame:
    """Extra specifications used only to explain the gap. All are reported.

    year_effects: calendar-year dummies instead of a single break. mixed_months: break models
    on months that have both in-sample and post-sample predictors. split_at_break: separate
    window effects before and after the break, also with month and both effects (there the
    break dummy itself is absorbed), which shows whether same-month effects differ by period.
    """
    rows: list[Row] = []
    years = 1970 + panel["mo"] // 12
    ps = panel["post_sample"].to_numpy(dtype=float)
    pp = panel["post_publication"].to_numpy(dtype=float)
    dummies = {f"year_{y}": (years == y).to_numpy(dtype=float) for y in sorted(years.unique())[1:]}
    both = panel.groupby("mo")[["in_sample", "post_sample"]].transform("any").all(axis=1)
    mixed = era.recode(panel.loc[both])
    for clustering in era.CLUSTERINGS:
        for fe in ("none", "anomaly"):
            top: Row = {"fixed_effects": fe, "clustering": clustering}
            cols = {"post_sample": ps, "post_publication": pp, **dummies}
            fit = _diag_fit(panel, fe, clustering, cols)
            head: Row = top | {"diagnostic": "year_effects"}
            keep = ("b1", "b2", "b2_minus_b1")
            rows += [r for r in fit_rows(fit, head, panel) if r["term"] in keep]
            for year in BREAK_YEARS:
                head = top | {"diagnostic": "mixed_months", "break_year": year}
                try:
                    rows += fit_rows(era.fit_spec(mixed, fe, clustering, year), head, mixed)
                except StatsInputError as exc:
                    rows.append(head | {"term": "not_estimated", "note": str(exc), "label": LABEL})
        for fe in era.FE:
            for year in BREAK_YEARS:
                after = era.after_break(panel, year)
                split = {
                    "post_sample": ps * (1 - after),
                    "post_publication": pp * (1 - after),
                    "post_sample_after_break": ps * after,
                    "post_publication_after_break": pp * after,
                }
                if fe in ("none", "anomaly"):
                    split["break_after"] = after
                head = {"fixed_effects": fe, "clustering": clustering}
                head |= {"diagnostic": "split_at_break", "break_year": year}
                try:
                    fit = _diag_fit(panel, fe, clustering, split)
                except StatsInputError as exc:
                    rows.append(head | {"term": "not_estimated", "note": str(exc), "label": LABEL})
                    continue
                rows += _split_rows(fit, head, panel)
        log.info("diagnostics: %s", clustering)
    out = pd.DataFrame(rows)
    # These two were added after the first results had been seen.
    late = (out["diagnostic"] == "split_at_break") & out["fixed_effects"].isin(["month", "both"])
    out["added_after_first_results"] = late
    return out


def _split_rows(fit: ContrastFit, head: dict[str, object], panel: pd.DataFrame) -> list[Row]:
    """b1 and b2 - b1 on each side of the break, and the change between the sides."""
    early = ("post_sample", "post_publication")
    late = ("post_sample_after_break", "post_publication_after_break")
    combos = {}
    for side, (ps, pp) in (("up_to_break", early), ("after_break", late)):
        combos[f"b1_{side}"] = {ps: 1.0}
        combos[f"b2_minus_b1_{side}"] = {pp: 1.0, ps: -1.0}
    combos["b1_after_minus_up_to"] = {late[0]: 1.0, early[0]: -1.0}
    combos["b2_minus_b1_after_minus_up_to"] = {late[1]: 1.0, late[0]: -1.0, early[1]: -1.0,
                                               early[0]: 1.0}  # fmt: skip
    rows = []
    for term, weights in combos.items():
        e = fit.combo(weights)
        rows.append(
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
                "n_obs": fit.n_obs,
                "n_anomalies": int(panel["a"].nunique()),
                "n_months": int(panel["m"].nunique()),
                "cov_psd": fit.psd,
                "label": LABEL,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# A7
# ---------------------------------------------------------------------------------------------


def a7_tables(
    meta: pd.DataFrame, long: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(models, counts, per-predictor months) with one date moved at a time."""
    specs = [(k, v, None) for k, v in BASE_MODELS.items()]
    base = era.dropped_panel(long, meta)
    models: list[Row] = []
    counts, signals = [], []
    for variant, field, shift in (("unshifted", "year", 0), *DATE_VARIANTS):
        moved, skipped = era.shift_dates(meta, field, shift)
        panel = era.dropped_panel(long.loc[long["anomaly"].isin(moved["signalname"])], moved)
        head: Row = {"variant": variant, "field": field, "shift_years": shift}
        models += run_specs(panel, specs, head | {"sample": "shifted dates"})
        if skipped:
            same = era.on_signals(base, moved["signalname"].tolist())
            models += run_specs(same, specs, head | {"sample": "unshifted dates, same signals"})
        flags = era.short_windows(panel)
        counts.append(
            head
            | {
                "n_signals": len(meta),
                "n_skipped_publication_before_sample_end": len(skipped),
                "n_used": int(flags.shape[0]),
                "n_no_post_sample_months": int(flags["no_post_sample"].sum()),
                "n_under_12_in_sample": int(flags["under_12_in_sample"].sum()),
                "n_under_12_post_publication": int(flags["under_12_post_publication"].sum()),
                "months_in_sample": int(panel["in_sample"].sum()),
                "months_post_sample": int(panel["post_sample"].sum()),
                "months_post_publication": int(panel["post_publication"].sum()),
                "note": DATE_NOTE,
                "label": LABEL,
            }
        )
        tags = pd.DataFrame([head]).assign(label=LABEL)
        signals.append(flags.assign(skipped=False).merge(tags, how="cross"))
        if skipped:
            gone = pd.DataFrame({"anomaly": skipped}).assign(skipped=True)
            signals.append(gone.merge(tags, how="cross"))
        log.info("A7: %s", variant)
    out = pd.DataFrame(models)
    out["primary"] = (out["model_id"] == "both") & (out["clustering"] == "two-way")
    out["note"] = DATE_NOTE
    return out, pd.DataFrame(counts), pd.concat(signals, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    meta = load_family()
    long = load_long(meta["signalname"].tolist(), path=RAW / ORIGINAL_FILE)
    original = era.dropped_panel(long, meta)
    panels, missing = sample_panels(meta, original)
    models = a5_models(panels)
    checks = reproduction(models, pd.read_csv(OUT / "revision2_core_models.csv"))
    if not checks["ok"].all():
        raise SystemExit(f"reproduction failed, stopping:\n{checks.to_string(index=False)}")

    gap, gap_years = gap_tables(original)
    dates, date_counts, date_signals = a7_tables(meta, long)
    gap_periods, period_means = period_tables(gap_years, original)
    date_keys = ["variant", "sample"]
    frames = {
        "reproduction": checks,
        "models": models,
        "benchmarks": add_benchmarks(models, ["sample"]),
        "missing": missing,
        "same_month": same_month(original),
        "gap_summary": gap,
        "gap_by_year": gap_years,
        "gap_by_period": gap_periods,
        "period_means": period_means,
        "calendar_means": calendar_table(original),
        "overlap": overlap_table(original),
        "diagnostics": diagnostics(original),
        "dates_models": dates,
        "dates_benchmarks": add_benchmarks(dates, date_keys),
        "dates_counts": date_counts,
        "dates_signals": date_signals,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(args.out_dir / f"revision2_era_{stem}.csv", index=False)
        log.info("wrote revision2_era_%s.csv (%d rows)", stem, len(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
