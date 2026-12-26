"""Write results/v1_gross_sd.csv: the sample sd of each signal's v1 gross post-publication months.

Run: uv run python scripts/v2_extract_v1_sd.py

Why: results/h2_gross.csv has the mean and Newey-West se but not the standard deviation, and the
registered E1 unit is the annualised Sharpe ratio (mean / sd * sqrt(12)). This script rebuilds the
same post-publication series as scripts/run_registered.py (same windows, same family file) and
saves sd (ddof 1, monthly decimals) and the month count for a check against h2_gross.csv.
It reads v1 returns through csa.data.load_returns, which cuts everything from 2024-01 on, so it
cannot see the holdout or any new release. Output columns: signalname, sd, n_months.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_registered import DEFAULT_PATHS, post_publication_wide, to_long, windows_for

from csa.data import load_returns
from csa.errors import CSAError

log = logging.getLogger("v2_extract_v1_sd")


def build(returns_path: Path, family_path: Path, gross_path: Path) -> pd.DataFrame:
    """Per-signal sd and month count; raises CSAError if a count differs from h2_gross.csv."""
    family = pd.read_csv(family_path)
    meta = family.loc[family["included_h2"].astype(bool)].reset_index(drop=True)
    names = meta["signalname"].tolist()
    long = to_long(load_returns(returns_path), names)
    wide = post_publication_wide(long, windows_for(names, meta))
    out = pd.DataFrame(
        {
            "signalname": wide.columns,
            "sd": wide.std(ddof=1).to_numpy(),
            "n_months": wide.count().to_numpy(),
        }
    )
    gross = pd.read_csv(gross_path).set_index("signalname")["n_months"]
    check = out.set_index("signalname")["n_months"]
    bad = [n for n in gross.index if check.get(n) != gross[n]]
    if bad:
        raise CSAError(f"month counts differ from h2_gross.csv for {bad[:5]}")
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--returns", type=Path, default=DEFAULT_PATHS["returns"])
    ap.add_argument("--family", type=Path, default=DEFAULT_PATHS["family"])
    ap.add_argument("--gross", type=Path, default=DEFAULT_PATHS["out_dir"] / "h2_gross.csv")
    ap.add_argument("--out", type=Path, default=DEFAULT_PATHS["out_dir"] / "v1_gross_sd.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        table = build(args.returns, args.family, args.gross)
    except CSAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    table.to_csv(args.out, index=False)
    log.info("wrote %d rows to %s", len(table), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
