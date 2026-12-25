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

import pandas as pd

from csa.costs import (
    CostInputError,
    build_membership,
    mean_turnover,
    published_counts,
    read_signal_panel,
    rules_from_signal_doc,
    validate_counts,
)
from csa.costs.membership import Ties
from csa.data.config import REPO_ROOT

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
LAGS = (1, 0)
TIES: tuple[Ties, ...] = ("inclusive", "strict")


def run_pilot(raw: Path, out: Path) -> None:
    doc = pd.read_csv(raw / "SignalDoc.csv").set_index("Acronym")
    rows = []
    for name in PILOT_SIGNALS:
        panel = read_signal_panel(raw / "Predictors.parquet", name)
        pub = published_counts(raw / "PredictorPortsFull.parquet", name)
        for lag, ties in itertools.product(LAGS, TIES):
            row = doc.loc[name].copy()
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", required=True)
    ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_pilot(REPO_ROOT / "data" / "raw", REPO_ROOT / "results")


if __name__ == "__main__":
    main()
