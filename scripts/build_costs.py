"""Pilot: rebuild membership and turnover for a few signals and validate against Nlong/Nshort.

Run: uv run python scripts/build_costs.py --pilot
Reads one signal column at a time from Predictors.parquet and never touches returns.
Writes results/pilot_turnover_validation.csv, results/pilot_turnover.csv and
results/pilot_validation_variants.csv (every documented alternative, none hidden).
"""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq

from csa.costs import (
    CostInputError,
    UnsupportedRuleError,
    build_membership,
    mean_turnover,
    monthly_costs,
    published_counts,
    read_signal_panel,
    rules_from_signal_doc,
    two_sided_turnover,
    validate_counts,
)
from csa.costs.membership import Ties
from csa.costs.spreads import HALF, monthly_leg_spreads
from csa.costs.validate import read_published_meta
from csa.data.config import REPO_ROOT
from csa.data.holdout import HOLDOUT
from csa.stats import windows_from_years

log = logging.getLogger("build_costs")

# Chosen from SignalDoc fields only (EW, no filters, documented quantile), a mix of Portfolio
# Period 1 and 12, before looking at any validation result.
PILOT_SIGNALS = (
    "Cash",
    "NOA",
    "ReturnSkew",
    "TrendFactor",
    "AssetGrowth",
    "cfp",
    "EntMult",
    "ChInv",
)
DEFAULT_LAG = 1
DEFAULT_TIES: Ties = "inclusive"
LAST_YYYYMM_EXCLUSIVE = 202401
HOLDOUT_FIRST_RUNNING = HOLDOUT.first_month.year * 12 + HOLDOUT.first_month.month - 1
LAGS = (1, 0)
TIES: tuple[Ties, ...] = ("inclusive", "strict")


def run_pilot(raw: Path, out: Path) -> None:
    doc = pd.read_csv(raw / "SignalDoc.csv").set_index("Acronym")
    rows = []
    for name in PILOT_SIGNALS:
        panel = read_signal_panel(raw / "Predictors.parquet", name)
        panel = panel.loc[panel["yyyymm"] < LAST_YYYYMM_EXCLUSIVE]  # keep 2024-2025 out
        pub = published_counts(raw / "PredictorPortsFull.parquet", name)
        for lag, ties in itertools.product(LAGS, TIES):
            row = cast(pd.Series, doc.loc[name]).copy()
            row["Acronym"] = name
            rules = rules_from_signal_doc(row, signal_lag=lag, ties=ties)
            members = build_membership(panel, rules)
            res = validate_counts(members, pub)
            try:
                turn = mean_turnover(members)
            except CostInputError as exc:  # report the problem, keep the other signals going
                log.warning("%s lag=%d ties=%s turnover failed: %s", name, lag, ties, exc)
                turn = float("nan")
            rows.append(
                {
                    "signal": name,
                    "portfolio_period": rules.period,
                    "signal_lag": lag,
                    "ties": ties,
                    "months_compared": res.months_compared,
                    "share_within_5pct": res.share_within,
                    "median_abs_rel_error": res.median_abs_rel_error,
                    "median_signed_rel_error": res.median_signed_rel_error,
                    "pass": res.passed,
                    "mean_turnover": turn,
                }
            )
            log.info("%s lag=%d ties=%s share=%.3f", name, lag, ties, res.share_within)
        del panel
    allv = pd.DataFrame(rows)
    allv.to_csv(out / "pilot_validation_variants.csv", index=False)
    d = allv[(allv["signal_lag"] == DEFAULT_LAG) & (allv["ties"] == DEFAULT_TIES)]
    d[
        [
            "signal",
            "portfolio_period",
            "months_compared",
            "share_within_5pct",
            "median_abs_rel_error",
            "pass",
        ]
    ].to_csv(out / "pilot_turnover_validation.csv", index=False)
    d[["signal", "mean_turnover"]].rename(
        columns={"mean_turnover": "mean_monthly_two_sided_turnover"}
    ).to_csv(out / "pilot_turnover.csv", index=False)


def _periods(month: pd.Series) -> pd.PeriodIndex:
    """Running month numbers to monthly periods."""
    m = month.astype("int64")
    # from_fields exists at runtime but is missing from the pandas stubs
    return pd.PeriodIndex.from_fields(  # type: ignore[attr-defined,no-any-return]
        year=(m // 12).to_numpy(), month=(m % 12 + 1).to_numpy(), freq="M"
    )


def _window_masks(month: pd.Series, sample_end_year: int, pub_year: int) -> dict[str, pd.Series]:
    """Boolean masks for all pre-holdout, in-sample and post-publication months."""
    sample_end, pub_date = windows_from_years(sample_end_year, pub_year)
    per = pd.Series(_periods(month), index=month.index)
    pre = per < HOLDOUT.first_month
    return {
        "all": pre,
        "in_sample": pre & (per <= sample_end.to_period("M")),
        "post_pub": pre & (per > pub_date.to_period("M")),
    }


def _mean(x: pd.Series) -> float:
    return float(x.mean()) if len(x) else float("nan")


def _one_signal(
    name: str, doc_row: pd.Series, fam_row: pd.Series, ctx: dict[str, Any]
) -> dict[str, Any]:
    """Rebuild, validate, and measure turnover and spreads for one signal."""
    rules = rules_from_signal_doc(doc_row, signal_lag=DEFAULT_LAG, ties=DEFAULT_TIES)
    panel = read_signal_panel(ctx["raw"] / "Predictors.parquet", name)
    panel = panel.loc[panel["yyyymm"] < LAST_YYYYMM_EXCLUSIVE]
    members = build_membership(panel, rules)
    members = members.loc[members["month"] < HOLDOUT_FIRST_RUNNING]
    pub = published_counts(ctx["raw"] / "PredictorPortsFull.parquet", name, meta=ctx["meta"])
    res = validate_counts(members, pub)
    sy, py = int(fam_row["sample_end_year"]), int(fam_row["year"])
    result: dict[str, Any] = {
        "rules": rules,
        "res": res,
        "turnover": None,
        "spreads": None,
        "note": "",
    }
    try:
        t = two_sided_turnover(members)
        w = _window_masks(t["month"], sy, py)
        result["turnover"] = {k: _mean(t.loc[v, "turnover"]) for k, v in w.items()} | {
            f"n_{k}": int(v.sum()) for k, v in w.items()
        }
    except CostInputError as exc:
        result["note"] = f"turnover failed: {exc}"
    sp = monthly_leg_spreads(members, ctx["spread"])
    w = _window_masks(sp["month"], sy, py)
    result["spreads"] = {}
    for k in ("in_sample", "post_pub"):
        s = sp.loc[w[k]]
        n = s["n_long"].sum() + s["n_short"].sum()
        valid = s["valid_long"].sum() + s["valid_short"].sum()
        both = pd.concat([s["long_mean"], s["short_mean"]], axis=1).mean(axis=1)
        result["spreads"][k] = {
            "long": HALF * _mean(s["long_mean"]),
            "short": HALF * _mean(s["short_mean"]),
            "both": HALF * _mean(both),
            "coverage": float(valid / n) if n else float("nan"),
        }
    return result


def run_all(raw: Path, out: Path) -> None:
    """Registered rule on every net candidate. Never touches returns or 2024-2025."""
    fam = pd.read_csv(out / "family.csv")
    fam = fam.loc[fam["included_net_candidate"]].set_index("signalname")
    doc = pd.read_csv(raw / "SignalDoc.csv").set_index("Acronym")
    ym = pq.read_table(raw / "Predictors.parquet", columns=["permno", "yyyymm", "BidAskSpread"])
    sp = ym.to_pandas()
    sp = sp.loc[sp["yyyymm"] < LAST_YYYYMM_EXCLUSIVE]
    e = sp["yyyymm"].astype("int64")
    spread = pd.DataFrame(
        {
            "permno": sp["permno"].astype("int64"),
            "month": (e // 100) * 12 + e % 100 - 1,
            "value": sp["BidAskSpread"],
        }
    )
    ctx: dict[str, Any] = {
        "raw": raw,
        "meta": read_published_meta(raw / "PredictorPortsFull.parquet"),
        "spread": spread,
    }
    val_rows, turn_rows, spr_rows = [], [], []
    for key, frow in fam.iterrows():
        name = str(key)
        drow = cast(pd.Series, doc.loc[name]).copy()
        drow["Acronym"] = name
        base = {
            "signalname": name,
            "cat_data": drow["Cat.Data"],
            "cat_form": frow["cat_form"],
            "portfolio_period": frow["portfolio_period"],
        }
        try:
            r = _one_signal(name, drow, frow, ctx)
        except (UnsupportedRuleError, CostInputError) as exc:
            log.info("%s unsupported: %s", name, exc)
            val_rows.append(base | {"status": "unsupported", "reason": str(exc)})
            continue
        res = r["res"]
        status = "pass" if res.passed else "fail"
        log.info("%s %s share=%.3f", name, status, res.share_within)
        val_rows.append(
            base
            | {
                "status": status,
                "reason": r["note"],
                "months_compared": res.months_compared,
                "share_within_5pct": res.share_within,
                "median_abs_rel_error": res.median_abs_rel_error,
                "median_signed_rel_error": res.median_signed_rel_error,
            }
        )
        t = r["turnover"] or {}
        turn_rows.append(
            {
                "signalname": name,
                "status": status,
                "mean_turnover_all": t.get("all", float("nan")),
                "mean_turnover_in_sample": t.get("in_sample", float("nan")),
                "mean_turnover_post_pub": t.get("post_pub", float("nan")),
                "n_months_all": t.get("n_all", 0),
                "n_months_post_pub": t.get("n_post_pub", 0),
            }
        )
        a, b = r["spreads"]["in_sample"], r["spreads"]["post_pub"]
        spr_rows.append(
            {
                "signalname": name,
                "status": status,
                "half_spread_in_sample": a["both"],
                "half_spread_long_in_sample": a["long"],
                "half_spread_short_in_sample": a["short"],
                "coverage_in_sample": a["coverage"],
                "half_spread_post_pub": b["both"],
                "half_spread_long_post_pub": b["long"],
                "half_spread_short_post_pub": b["short"],
                "coverage_post_pub": b["coverage"],
            }
        )
    v = pd.DataFrame(val_rows)
    v.to_csv(out / "turnover_validation.csv", index=False)
    pd.DataFrame(turn_rows).to_csv(out / "turnover.csv", index=False)
    pd.DataFrame(spr_rows).to_csv(out / "leg_spreads.csv", index=False)
    summarise(v).to_csv(out / "turnover_validation_summary.csv", index=False)


LAST_RUNNING_MONTH = 2025 * 12 + 12 - 1  # December 2025, the end of the holdout


def _spread_panel(raw: Path) -> pd.DataFrame:
    """BidAskSpread for every stock-month through 2025-12, as (permno, month, value)."""
    sp = pq.read_table(raw / "Predictors.parquet", columns=["permno", "yyyymm", "BidAskSpread"])
    df = sp.to_pandas()
    e = df["yyyymm"].astype("int64")
    return pd.DataFrame(
        {
            "permno": df["permno"].astype("int64"),
            "month": (e // 100) * 12 + e % 100 - 1,
            "value": df["BidAskSpread"],
        }
    )


def run_costs(raw: Path, out: Path, interim: Path) -> None:
    """Monthly cost series for every rebuilt signal. Signals and spreads only, no returns.

    Pre-2024 months go to costs_monthly.parquet, 2024-2025 to costs_monthly_holdout.parquet,
    so the pre-2024 analysis cannot read holdout months by accident.
    """
    val = pd.read_csv(out / "turnover_validation.csv")
    val = val.loc[val["status"].isin(["pass", "fail"])].set_index("signalname")
    fam = pd.read_csv(out / "family.csv").set_index("signalname")
    doc = pd.read_csv(raw / "SignalDoc.csv").set_index("Acronym")
    spread = _spread_panel(raw)
    frames = []
    for key, vrow in val.iterrows():
        name = str(key)
        drow = cast(pd.Series, doc.loc[name]).copy()
        drow["Acronym"] = name
        rules = rules_from_signal_doc(drow, signal_lag=DEFAULT_LAG, ties=DEFAULT_TIES)
        panel = read_signal_panel(raw / "Predictors.parquet", name)
        members = build_membership(panel, rules)
        members = members.loc[members["month"] <= LAST_RUNNING_MONTH]
        c = monthly_costs(members, spread)
        c.insert(0, "signalname", name)
        c["status"] = vrow["status"]
        c["month"] = _periods(c["month"]).to_timestamp(how="end").normalize()
        frames.append(c)
        log.info("%s %s rows=%d", name, vrow["status"], len(c))
    allc = pd.concat(frames, ignore_index=True)
    cut = pd.Timestamp("2024-01-01")
    interim.mkdir(parents=True, exist_ok=True)
    allc.loc[allc["month"] < cut].to_parquet(interim / "costs_monthly.parquet", index=False)
    allc.loc[allc["month"] >= cut].to_parquet(
        interim / "costs_monthly_holdout.parquet", index=False
    )
    pre = allc.loc[allc["month"] < cut]
    costs_summary(pre, fam).to_csv(out / "costs_summary.csv", index=False)


def costs_summary(pre: pd.DataFrame, fam: pd.DataFrame) -> pd.DataFrame:
    """Mean monthly cost in bps, in-sample and post-publication, pre-2024 months only."""
    rows = []
    for name, g in pre.groupby("signalname"):
        f = fam.loc[name]
        sample_end, pub = windows_from_years(
            int(cast(int, f["sample_end_year"])), int(cast(int, f["year"]))
        )
        per = g["month"].dt.to_period("M")
        masks = {
            "in_sample": per <= sample_end.to_period("M"),
            "post_pub": per > pub.to_period("M"),
        }
        row: dict[str, object] = {"signalname": name, "status": g["status"].iloc[0]}
        for k, m in masks.items():
            s = g.loc[m]
            row[f"mean_cost_bps_{k}"] = 1e4 * float(s["cost"].mean()) if len(s) else float("nan")
            row[f"mean_turnover_{k}"] = float(s["turnover"].mean()) if len(s) else float("nan")
            row[f"n_months_{k}"] = len(s)
            row[f"n_cost_nan_{k}"] = int(s["cost"].isna().sum())
            row[f"mean_filled_share_{k}"] = (
                float(s["filled_share"].mean()) if len(s) else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(v: pd.DataFrame) -> pd.DataFrame:
    """Counts by status, then pass rates by Cat.Data and Portfolio Period."""
    rows: list[dict[str, object]] = []
    for s in ("pass", "fail", "unsupported"):
        rows.append({"dimension": "status", "level": s, "n_total": int((v["status"] == s).sum())})
    for dim, col in (("cat_data", "cat_data"), ("portfolio_period", "portfolio_period")):
        for lvl, g in v.groupby(col):
            n = {s: int((g["status"] == s).sum()) for s in ("pass", "fail", "unsupported")}
            rebuilt = n["pass"] + n["fail"]
            rows.append(
                {
                    "dimension": dim,
                    "level": lvl,
                    "n_total": len(g),
                    "n_pass": n["pass"],
                    "n_fail": n["fail"],
                    "n_unsupported": n["unsupported"],
                    "pass_rate_of_rebuilt": n["pass"] / rebuilt if rebuilt else float("nan"),
                    "pass_rate_of_all": n["pass"] / len(g),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--pilot", action="store_true", help="8 pilot signals, all variants")
    grp.add_argument("--costs", action="store_true", help="monthly cost series, 60 rebuilt")
    grp.add_argument("--all", action="store_true", help="every net candidate, registered rule")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw, out = REPO_ROOT / "data" / "raw", REPO_ROOT / "results"
    if args.pilot:
        run_pilot(raw, out)
    elif args.costs:
        run_costs(raw, out, REPO_ROOT / "data" / "interim")
    else:
        run_all(raw, out)


if __name__ == "__main__":
    main()
