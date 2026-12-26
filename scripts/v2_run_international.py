"""Run the international check (I1 and I2) on a JKP world_ex_us file.

Run (later, once, on the real file; tested here on synthetic files only):
    uv run python scripts/v2_run_international.py --jkp-file F --reason WHY

Writes results/v2_i1_signals.csv, results/v2_i1_pool.csv and results/v2_i2.csv. Every table
carries the attribution "derived from JKP Global Factor Data, CC BY-NC 4.0, Jensen, Kelly and
Pedersen (2023)". Opening the file writes logs/jkp_access.jsonl first. Only months up to 2025-12
are used. The publication year and sample end year come from results/family.csv, the US figures
for I2 from results/h1_decay_per_anomaly.csv.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT, DataConfig
from csa.errors import CSAError
from csa.v2.international import ATTRIBUTION, JKP_MAP, load_jkp_factor, run_i1, run_i2, wide_by_osap

log = logging.getLogger("v2_run_international")
RESULTS = REPO_ROOT / "results"


def run(args: argparse.Namespace) -> int:
    """Load the JKP factors, run I1 and I2, write the three tables."""
    family = pd.read_csv(args.family)
    keys = family["signalname"].tolist()
    years = dict(zip(keys, family["year"].tolist(), strict=True))
    ends = dict(zip(keys, family["sample_end_year"].tolist(), strict=True))
    names = list(JKP_MAP)
    pub = {n: int(years[n]) for n in names}
    end = {n: int(ends[n]) for n in names}
    us = pd.read_csv(args.us)
    raw = load_jkp_factor(
        args.jkp_file,
        factors=list(JKP_MAP.values()),
        region=args.region,
        weighting=args.weighting,
        reason=args.reason,
        data_config=DataConfig(repo_root=args.repo_root),
    )
    wide = wide_by_osap(raw)
    i1 = run_i1(wide, pub)
    i2 = run_i2(wide, pub, end, us)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sig = i1.signals.copy()
    sig["source"] = ATTRIBUTION
    sig.to_csv(args.out_dir / "v2_i1_signals.csv", index=False)
    pool = pd.DataFrame(
        [
            {
                **i1.pool,
                "gate_reject": i1.gate_reject,
                "n_reject": i1.n_reject,
                "n_positive": i1.n_positive,
                "alpha": i1.alpha,
                "source": ATTRIBUTION,
            }
        ]
    )
    pool.to_csv(args.out_dir / "v2_i1_pool.csv", index=False)
    i2.to_csv(args.out_dir / "v2_i2.csv", index=False)
    print(sig[["signal", "n_months", "mean_bps", "nw_t", "p", "p_holm", "reject"]].to_string())
    print(f"pool gate: p {i1.pool['p']:.4f}, reject {i1.gate_reject}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jkp-file", type=Path, required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--region", default="world_ex_us")
    ap.add_argument("--weighting", default="vw_cap")
    ap.add_argument("--family", type=Path, default=RESULTS / "family.csv")
    ap.add_argument("--us", type=Path, default=RESULTS / "h1_decay_per_anomaly.csv")
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return run(args)
    except CSAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
