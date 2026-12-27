"""W1 decay: is the post-publication drop publication or the calendar era? (post-registration)

Run: uv run python scripts/revision_decay.py [--n-perm 1000]
Reads the registered H1 sample through the locked loader (no month after 2023-12) and writes
results/revision_decay_*.csv. Model 1 must reproduce results/h1_decay_pooled.csv or the run
stops before writing anything else.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from csa.data.config import REPO_ROOT
from csa.revision import load_family, load_long, windows_for
from csa.revision.decay_models import (
    break_fe_rows,
    build_panel,
    era_means,
    permutation_pairs_test,
    permutation_test,
    run_models,
    same_month_relative_table,
    same_month_table,
    split_means,
    stacked_rows,
)

log = logging.getLogger("revision_decay")
OUT = REPO_ROOT / "results"
REGISTERED_CSV = OUT / "h1_decay_pooled.csv"


def check_model_one(models: pd.DataFrame) -> None:
    """Stop unless model 1 equals the registered pooled coefficient, se and t."""
    reg = pd.read_csv(REGISTERED_CSV).iloc[0]
    m1 = models.loc[models["model_id"] == "1"].iloc[0]
    pairs = (
        (m1["coef_bps"], reg["post_publication_bps"]),
        (m1["se_bps"], reg["post_publication_se"] * 1e4),
        (m1["t"], reg["post_publication_t"]),
        (m1["n_obs"], reg["n_obs"]),
    )
    if not all(np.isclose(a, b, rtol=1e-9, atol=0) for a, b in pairs):
        raise SystemExit(f"model 1 does not reproduce {REGISTERED_CSV.name}: {pairs}")
    log.info("model 1 reproduces %s exactly", REGISTERED_CSV.name)


def _perm_frame(draws: pd.DataFrame, summary: dict[str, float]) -> pd.DataFrame:
    """Summary rows followed by one row per draw, in the layout of the permutation CSVs."""
    out = pd.concat(
        [
            pd.DataFrame(
                {"row_type": "summary", "item": list(summary), "value": list(summary.values())}
            ),
            draws.assign(row_type="draw"),
        ],
        ignore_index=True,
    )
    out["label"] = "post-registration"
    return out


def main(argv: list[str] | None = None) -> int:
    """Run all models and write the eight CSVs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    fam = load_family()
    names = fam["signalname"].tolist()
    lab = build_panel(load_long(names), windows_for(names, fam))
    log.info("panel: %d rows, %d anomalies", len(lab), lab["anomaly"].nunique())

    models = run_models(lab)
    check_model_one(models)

    t0 = time.time()
    stacked = stacked_rows(lab)
    log.info("stacked design: %.1f s", time.time() - t0)
    models_all = pd.concat(
        [
            models,
            stacked.drop(columns=["treated_level_bps", "treated_level_t"], errors="ignore"),
            break_fe_rows(lab),
        ],
        ignore_index=True,
    )

    t0 = time.time()
    draws, summary = permutation_test(lab, n_perm=args.n_perm)
    runtime = time.time() - t0
    log.info("permutation: %d draws in %.1f s", args.n_perm, runtime)
    perm = _perm_frame(draws, summary)

    t0 = time.time()
    pair_draws, pair_summary = permutation_pairs_test(lab, n_perm=args.n_perm)
    log.info("pair permutation: %d draws in %.1f s", args.n_perm, time.time() - t0)
    if pair_summary["fast_vs_model_3c1_abs_diff_bps"] > 1e-6:
        raise SystemExit("fast two-way estimator does not equal model 3c1 to 1e-6 bps")
    perm_pairs = _perm_frame(pair_draws, pair_summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_all.to_csv(args.out_dir / "revision_decay_models.csv", index=False)
    era_means(lab).to_csv(args.out_dir / "revision_decay_era_means.csv", index=False)
    same_month_table(lab).to_csv(args.out_dir / "revision_decay_same_month.csv", index=False)
    perm.to_csv(args.out_dir / "revision_decay_permutation.csv", index=False)
    perm_pairs.to_csv(args.out_dir / "revision_decay_permutation_pairs.csv", index=False)
    same_month_relative_table(lab).to_csv(
        args.out_dir / "revision_decay_same_month_relative.csv", index=False
    )
    split_means(lab).to_csv(args.out_dir / "revision_decay_split_2003.csv", index=False)
    stacked.to_csv(args.out_dir / "revision_decay_stacked.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
