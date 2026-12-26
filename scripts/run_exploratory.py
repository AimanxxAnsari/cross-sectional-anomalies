"""EXPLORATORY analyses that were not pre-registered. Writes results/exploratory_*.csv.

Run: uv run python scripts/run_exploratory.py
Every output row carries a `label` column saying EXPLORATORY, and every file name starts with
`exploratory_`. None of this changes a registered result. The registered settings still come from
csa.registered.REGISTERED through csa.pipeline (via scripts/run_registered.py); returns come from
the locked loader, so no 2024+ month is read.

Files:
  exploratory_dsr_top5.csv           deflated Sharpe ratio of the 5 anomalies with the highest t
  exploratory_placebo_groups.csv     placebos split by SignalDoc (variants of predictors vs rest)
  exploratory_cost_sensitivity.csv   H3 under cheaper cost proxies and a filled-spread filter
  exploratory_cost_rebuild_check.csv rebuild with no adjustment against the stored costs
  exploratory_h4_robustness.csv      H4 on validated signals only and without leverage points
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_registered as rr

from csa import pipeline
from csa.data import load_returns
from csa.data.config import REPO_ROOT
from csa.registered import REGISTERED, RegisteredSpec
from csa.stats import deflated_sharpe_ratio, sharpe_ratio

log = logging.getLogger("run_exploratory")

LABEL = "EXPLORATORY (not pre-registered)"
TOP_K = 5
SCALES = (0.75, 0.5)
# Chen and Velikov (2023): the low-frequency spread proxy runs 25 to 50 bps high after 2003.
FULL_SPREAD_CUT = 0.0025
CUT_FROM_YEAR = 2004
FILLED_LIMIT = 0.5
LEVERAGE_DROP = 3
RANK_MARKER = "variant"  # SignalDoc Evidence Summary text that marks a variant of a predictor
QUARTERLY_PATTERN = r"quarter|qtrly|qtr"
LAST_PRE_HOLDOUT_RUNNING = 2023 * 12 + 11  # running month number of 2023-12 (year * 12 + month - 1)
CHECK_SIGNALS = 2

DEFAULT_PATHS = {
    **rr.DEFAULT_PATHS,
    "predictors": REPO_ROOT / "data" / "raw" / "Predictors.parquet",
}


def _label(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.insert(0, "label", LABEL)
    return out


# ---------------------------------------------------------------------------------------------
# a. Deflated Sharpe ratio for the top anomalies by t
# ---------------------------------------------------------------------------------------------


def dsr_top_by_t(wide: pd.DataFrame, h2: pd.DataFrame, spec: RegisteredSpec) -> pd.DataFrame:
    """DSR of the TOP_K anomalies by post-publication t, with n_trials = family size.

    wide is the post-publication panel (months x anomalies, NaN where not observed) and h2 the
    registered h2_gross table (t per anomaly). Trial Sharpes are the per-month Sharpe ratios of
    every anomaly in the family, each on its own months.
    """
    sharpes = pd.Series(
        {
            n: sharpe_ratio(col.dropna().to_numpy(float), spec.periods_per_year).per_period
            for n, col in wide.items()
        }
    )
    top = h2.sort_values("t", ascending=False).head(TOP_K)
    rows = []
    for rank, (_, r) in enumerate(top.iterrows(), start=1):
        name = r[rr.SIGNAL]
        res = deflated_sharpe_ratio(
            wide[name].dropna().to_numpy(float), sharpes.to_numpy(float), spec.periods_per_year
        )
        rows.append(
            {
                "rank_by_t": rank,
                rr.SIGNAL: name,
                "t": r["t"],
                "p_by": r["p_by"],
                "n_months": int(r["n_months"]),
                "sharpe_annualised": res.sharpe.annualised,
                "n_trials": res.n_trials,
                "expected_max_sharpe_annualised": res.expected_max_annualised,
                "psr_vs_zero": res.psr_vs_zero,
                "dsr_deflated": res.deflated,
            }
        )
    return _label(pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------
# b. Placebo groups
# ---------------------------------------------------------------------------------------------


def placebo_group_labels(doc: pd.DataFrame) -> pd.DataFrame:
    """Group labels for each placebo from SignalDoc (Cat.Signal == Placebo rows).

    variant_group: "variant_of_predictor" if the Evidence Summary says variant (these are the
    quarterly and June or lag versions of published predictors), else "other_placebo".
    quarterly: True if the description or name says quarterly. predictability_in_op is the
    SignalDoc field (indirect or 4_not).
    """
    ev = doc["Evidence Summary"].fillna("").str.contains(RANK_MARKER, case=False)
    desc = doc["LongDescription"].fillna("").str.contains(QUARTERLY_PATTERN, case=False)
    name = doc["Acronym"].str.contains(r"(?:_q|_Q|q|Quart|Quarterly)$")
    return pd.DataFrame(
        {
            rr.SIGNAL: doc["Acronym"],
            "variant_group": np.where(ev, "variant_of_predictor", "other_placebo"),
            "quarterly": (desc | name).to_numpy(),
            "predictability_in_op": doc["Predictability in OP"],
        }
    )


def _group_row(grouping: str, group: str, t: pd.DataFrame, q: float) -> dict[str, object]:
    return {
        "grouping": grouping,
        "group": group,
        "n": len(t),
        "survivors_by": int(t["reject_by"].sum()),
        "n_p_below_q": int((t["p"] < q).sum()),
        "share_p_below_q": float((t["p"] < q).mean()) if len(t) else float("nan"),
        "mean_bps": float(t["mean_bps"].mean()) if len(t) else float("nan"),
    }


def placebo_groups(
    placebo: pd.DataFrame, predictors: pd.DataFrame, doc: pd.DataFrame, spec: RegisteredSpec
) -> pd.DataFrame:
    """Survivors under BY (decided in the full placebo family) and the share of p below q.

    The predictors' own row is the H2 family, for comparison with the placebo groups.
    """
    q = spec.fdr_q
    lab = placebo_group_labels(doc)
    t = placebo.merge(lab, on=rr.SIGNAL, how="left")
    rows = [_group_row("all", "all_placebos", t, q)]
    for col in ("variant_group", "predictability_in_op"):
        for g, sub in t.groupby(col):
            rows.append(_group_row(col, str(g), sub, q))
    for flag, sub in t.groupby("quarterly"):
        rows.append(_group_row("quarterly", "quarterly" if flag else "not_quarterly", sub, q))
    rows.append(_group_row("published_predictors", "h2_family", predictors, q))
    return _label(pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------
# c. Cost sensitivity
# ---------------------------------------------------------------------------------------------


def scaled_costs(costs: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Costs with every per-stock half-spread multiplied by scale. Exact, cost is linear in it."""
    out = costs.copy()
    out[rr.COSTS_COST] = out[rr.COSTS_COST] * scale
    return out


def drop_filled_months(costs: pd.DataFrame, limit: float) -> pd.DataFrame:
    """Costs with months whose filled_share exceeds limit set to NaN (so net is dropped there)."""
    out = costs.copy()
    bad = out[rr.COSTS_FILLED] > limit
    out.loc[bad, rr.COSTS_COST] = np.nan
    return out


def cut_spread(spread: pd.DataFrame, cut: float, from_running_month: int) -> pd.DataFrame:
    """Subtract cut from the full spread (a fraction of price) from a running month on, floor 0.

    spread has columns permno, month (year * 12 + month - 1) and value. NaN stays NaN.
    """
    out = spread.copy()
    after = out["month"] >= from_running_month
    out.loc[after, "value"] = np.maximum(out.loc[after, "value"] - cut, 0.0)
    return out


def rebuild_costs(
    predictors: Path,
    signal_doc: Path,
    names: list[str],
    spread: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild monthly costs for the named signals from a (possibly adjusted) spread panel.

    Same rules as scripts/build_costs.py (inclusive ties, signal lag 1). Pre-2024 months only.
    Output columns: signalname, month (Period), turnover, cost, filled_share.
    """
    import build_costs as bc

    from csa.costs import (
        build_membership,
        monthly_costs,
        read_signal_panel,
        rules_from_signal_doc,
    )

    doc = pd.read_csv(signal_doc).set_index("Acronym")
    frames = []
    for name in names:
        row = doc.loc[name].copy()
        row["Acronym"] = name
        rules = rules_from_signal_doc(
            row,  # type: ignore[arg-type]
            signal_lag=bc.DEFAULT_LAG,
            ties=bc.DEFAULT_TIES,
        )
        members = build_membership(read_signal_panel(predictors, name), rules)
        members = members.loc[members["month"] <= LAST_PRE_HOLDOUT_RUNNING]
        c = monthly_costs(members, spread)
        c.insert(0, rr.SIGNAL, name)
        c[rr.COSTS_MONTH] = bc._periods(c["month"])
        frames.append(c[[rr.SIGNAL, rr.COSTS_MONTH, "turnover", "cost", "filled_share"]])
    return pd.concat(frames, ignore_index=True)


def read_pre_holdout_spread(predictors: Path) -> pd.DataFrame:
    """Full BidAskSpread per stock-month, months through 2023-12 only."""
    import build_costs as bc

    sp = bc._spread_panel(predictors.parent)
    return sp.loc[sp["month"] <= LAST_PRE_HOLDOUT_RUNNING].reset_index(drop=True)


def _family_row(
    variant: str, family: str, res: pd.DataFrame | None, excluded: int, note: str
) -> dict[str, object]:
    base: dict[str, object] = {
        "variant": variant,
        "family": family,
        "n_excluded_short": excluded,
        "note": note,
    }
    if res is None:
        return {**base, "n": 0}
    best = res.sort_values("p").iloc[0]
    return {
        **base,
        "n": len(res),
        "survivors_by": int(res["reject_by"].sum()),
        "survivors_bh": int(res["reject_bh"].sum()),
        "survivors_romano_wolf": int(res["reject_rw"].sum()),
        "n_positive_net_mean": int((res["mean"] > 0).sum()),
        "mean_net_bps": float(res["mean_bps"].mean()),
        "median_net_bps": float(res["mean_bps"].median()),
        "smallest_p_signal": best[rr.SIGNAL],
        "smallest_p": float(best["p"]),
        "smallest_p_by": float(res["p_by"].min()),
        "survivor_names": ";".join(res.loc[res["reject_by"], rr.SIGNAL]),
    }


def cost_sensitivity(
    gross_wide: pd.DataFrame,
    variants: dict[str, tuple[pd.DataFrame, str]],
    validation: pd.Series,
    spec: RegisteredSpec,
) -> pd.DataFrame:
    """H3 primary and secondary under each cost variant: {name: (costs frame, note)}."""
    rows = []
    for variant, (costs, note) in variants.items():
        for family, status in (("primary", rr.STATUS_PASS), ("secondary", rr.STATUS_FAIL)):
            names = validation.index[validation == status].tolist()
            res, _, excluded, _ = rr.run_h3_family(gross_wide, costs, names, spec)
            rows.append(_family_row(variant, family, res, len(excluded), note))
    return _label(pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------
# d. H4 robustness
# ---------------------------------------------------------------------------------------------


def leverage(spread: pd.Series) -> pd.Series:
    """Hat values of a regression of an outcome on a constant and the spread."""
    x = np.column_stack([np.ones(len(spread)), spread.to_numpy(float)])
    h = np.einsum("ij,jk,ik->i", x, np.linalg.inv(x.T @ x), x)
    return pd.Series(h, index=spread.index)


def _h4_row(variant: str, data: pd.DataFrame, spec: RegisteredSpec, note: str) -> dict[str, object]:
    res = pipeline.cost_decay_regression(data["decay_bps"], data["spread_bps"], spec)
    return {
        "variant": variant,
        "slope": res["slope"],
        "se": res["se"],
        "t": res["t"],
        "p_less": res["p_less"],
        "n": res["n"],
        "cov_type": spec.h4_cov_type,
        "note": note,
    }


def h4_robustness(data: pd.DataFrame, spec: RegisteredSpec) -> pd.DataFrame:
    """H4 primary regression on all signals, on validated signals only, without leverage points.

    data: one row per signal with decay_bps, spread_bps and passed (see run_registered.h4_inputs).
    """
    rows = [_h4_row("all_rebuilt", data, spec, "as registered")]
    validated = data[data["passed"] > 0]
    rows.append(
        _h4_row("validated_only", validated, spec, "signals that passed the turnover check")
    )
    hat = leverage(data["spread_bps"])
    drop = hat.sort_values(ascending=False).head(LEVERAGE_DROP).index
    rows.append(
        _h4_row(
            "without_highest_leverage",
            data.drop(index=drop),
            spec,
            "dropped: " + ";".join(map(str, drop)),
        )
    )
    return _label(pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def run(
    paths: dict[str, Path], n_boot: int | None = None, rebuild: bool = True
) -> dict[str, pd.DataFrame]:
    """Run every exploratory analysis and write the CSVs. Returns the frames by file stem."""
    spec = REGISTERED
    if n_boot is not None:
        spec = dataclasses.replace(spec, romano_wolf_n_boot=n_boot)
    out_dir = Path(paths["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    family = pd.read_csv(paths["family"])
    h2_meta = family.loc[family[rr.FAMILY_INCLUDED_H2].astype(bool)].reset_index(drop=True)
    names = h2_meta[rr.SIGNAL].tolist()
    returns = load_returns(Path(paths["returns"]))
    long = rr.to_long(returns, names)
    windows = rr.windows_for(names, h2_meta)
    gross_wide = rr.post_publication_wide(long, windows)
    h2 = pd.read_csv(Path(paths["out_dir"]) / "h2_gross.csv")

    out["exploratory_dsr_top5"] = dsr_top_by_t(gross_wide, h2, spec)

    doc = pd.read_csv(paths["signal_doc"])
    doc = doc.loc[doc["Cat.Signal"] == "Placebo"]
    placebo = pd.read_csv(Path(paths["out_dir"]) / "placebo_h2.csv")
    out["exploratory_placebo_groups"] = placebo_groups(placebo, h2, doc, spec)

    validation = pd.read_csv(paths["validation"]).set_index(rr.SIGNAL)[rr.VALIDATION_STATUS]
    costs = rr.read_costs(Path(paths["costs"]))
    variants: dict[str, tuple[pd.DataFrame, str]] = {
        "registered": (costs, "stored costs, as registered"),
        **{
            f"half_spread_x{s}": (
                scaled_costs(costs, s),
                f"every per-stock half-spread multiplied by {s}",
            )
            for s in SCALES
        },
        "exclude_filled_share_gt_0.5": (
            drop_filled_months(costs, FILLED_LIMIT),
            "months with more than half of traded weight on a filled spread are dropped",
        ),
    }
    checks = pd.DataFrame()
    predictors = Path(paths["predictors"])
    if rebuild and predictors.exists():
        rebuilt_names = validation.index[validation.isin([rr.STATUS_PASS, rr.STATUS_FAIL])]
        spread = read_pre_holdout_spread(predictors)
        first_run = CUT_FROM_YEAR * 12
        adjusted = cut_spread(spread, FULL_SPREAD_CUT, first_run)
        cut_costs = rebuild_costs(
            predictors, Path(paths["signal_doc"]), list(rebuilt_names), adjusted
        )
        note = (
            "per-stock full spread minus 25 bps from 2004-01, floored at zero, costs rebuilt "
            "from the stock-level trades (exact)"
        )
        variants["full_spread_minus_25bps_after_2003"] = (cut_costs, note)
        same = rebuild_costs(
            predictors, Path(paths["signal_doc"]), list(rebuilt_names[:CHECK_SIGNALS]), spread
        )
        merged = same.merge(costs, on=[rr.SIGNAL, rr.COSTS_MONTH], suffixes=("_rebuilt", ""))
        diff = (merged["cost_rebuilt"] - merged[rr.COSTS_COST]).abs()
        checks = pd.DataFrame(
            {
                rr.SIGNAL: merged[rr.SIGNAL].unique(),
                "max_abs_cost_diff": [
                    float(diff[merged[rr.SIGNAL] == s].max()) for s in merged[rr.SIGNAL].unique()
                ],
                "n_months": [
                    int((merged[rr.SIGNAL] == s).sum()) for s in merged[rr.SIGNAL].unique()
                ],
            }
        )
        out["exploratory_cost_rebuild_check"] = _label(checks)
    out["exploratory_cost_sensitivity"] = cost_sensitivity(gross_wide, variants, validation, spec)

    leg = pd.read_csv(paths["leg_spreads"])
    out["exploratory_h4_robustness"] = h4_robustness(rr.h4_inputs(returns, family, leg, spec), spec)

    for stem, frame in out.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for key, default in DEFAULT_PATHS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=Path, default=default)
    ap.add_argument(
        "--n-boot", type=int, default=None, help="TESTS ONLY: Romano-Wolf replications."
    )
    ap.add_argument(
        "--no-rebuild",
        action="store_true",
        help="skip the stock-level rebuild of the 25 bps spread cut variant",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = {k: getattr(args, k) for k in DEFAULT_PATHS}
    frames = run(paths, args.n_boot, rebuild=not args.no_rebuild)
    print(f"wrote {len(frames)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
