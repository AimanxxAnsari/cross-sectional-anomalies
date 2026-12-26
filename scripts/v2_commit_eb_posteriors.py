"""Commit the E1 posteriors of the forward pool before any forward month is opened.

Run: uv run python scripts/v2_commit_eb_posteriors.py

Reads CSVs only: results/h2_gross.csv (v1 gross post-publication mean and Newey-West se per
signal, 208 rows), results/v1_gross_sd.csv (the sample standard deviation of the same months,
written by scripts/v2_extract_v1_sd.py, because h2_gross.csv has no standard deviation and the
registered unit is the Sharpe ratio) and results/v2_pool_narrow.csv (pool membership).
Writes results/v2_eb_posteriors.csv. See csa.v2.eb_check for the formulas.
The t(4) sensitivity is not computed: csa.stats.shrinkage fits the normal prior only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT
from csa.errors import CSAError
from csa.v2.eb_check import fit_family, predictive_table, sharpe_inputs

log = logging.getLogger("v2_commit_eb_posteriors")
RESULTS = REPO_ROOT / "results"


def read_pool(path: Path) -> list[str]:
    """Pool signals: rows of the pool file with included True, in file order."""
    frame = pd.read_csv(path)
    return [str(s) for s in frame.loc[frame["included"].astype(bool), "signalname"]]


def run(gross_path: Path, sd_path: Path, pool_path: Path, out_path: Path) -> pd.DataFrame:
    """Fit the family and write the pool's posterior table. Raises CSAError on bad input."""
    if not sd_path.exists():
        raise CSAError(
            f"standard deviations not found at {sd_path}. h2_gross.csv has no sd, so the Sharpe "
            "unit needs scripts/v2_extract_v1_sd.py first (v1 data only)."
        )
    gross = pd.read_csv(gross_path)
    sd = pd.read_csv(sd_path).set_index("signalname")["sd"]
    fit = fit_family(sharpe_inputs(gross, sd))
    table = predictive_table(fit, read_pool(pool_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    log.info("family %d, mu0 %.3f, tau %.3f", len(gross), fit.shrinkage.mu0, fit.shrinkage.tau)
    return table


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gross", type=Path, default=RESULTS / "h2_gross.csv")
    ap.add_argument("--sd", type=Path, default=RESULTS / "v1_gross_sd.csv")
    ap.add_argument("--pool", type=Path, default=RESULTS / "v2_pool_narrow.csv")
    ap.add_argument("--out", type=Path, default=RESULTS / "v2_eb_posteriors.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        table = run(args.gross, args.sd, args.pool, args.out)
    except CSAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(table[["signalname", "v1_sharpe", "posterior_mean", "posterior_sd"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
