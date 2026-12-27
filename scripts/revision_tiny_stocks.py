"""W4 (post-registration): tiny-stocks robustness on the pinned OSAP alternative files.

Run: uv run python scripts/revision_tiny_stocks.py
Reads only data/raw files through csa.revision.load_long (2024 onward is cut on read) and
writes results/revision_tiny_{files,missing,gross,survivors,decay}.csv. Basis points a month.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT
from csa.revision import load_family, load_long
from csa.revision.tiny_stocks import FILES, decay_models, file_layout, gross_tests, survivor_status

log = logging.getLogger("revision_tiny_stocks")
RAW = REPO_ROOT / "data" / "raw"
RESULTS = REPO_ROOT / "results"
POST_REG = "post-registration"


def run(raw_dir: Path = RAW, out_dir: Path = RESULTS) -> dict[str, pd.DataFrame]:
    """Run every file and write the five CSVs. Returns the frames keyed by file stem."""
    family = load_family()
    h2 = pd.read_csv(out_dir / "h2_gross.csv")
    registered: list[str] = h2.loc[h2["reject_by"].astype(bool), "signalname"].tolist()
    files, missing_rows, gross, surv, decay = [], [], [], [], []
    for name, role in FILES:
        path = raw_dir / name
        layout = file_layout(path)
        if not layout["has_LS"]:
            log.error("%s has no LS rows; stopping for this file", name)
            files.append(
                {
                    "file": name,
                    "role": role,
                    "layout_notes": "no LS rows, skipped",
                    **layout,
                    "status": "skipped",
                }
            )
            continue
        long = load_long(path=path)
        table, missing, short = gross_tests(long, family)
        months = long["month"]
        files.append(
            {
                "file": name,
                "role": role,
                "status": "run",
                "label": POST_REG,
                **layout,
                "layout_notes": "default TableSchema: port LS, percent, month-end snapped",
                "n_signals_in_file_LS": int(long["anomaly"].nunique()),
                "n_family_present": len(family) - len(missing),
                "n_family_missing": len(missing),
                "n_too_short_under_60_months": len(short),
                "n_tested": len(table),
                "first_month": str(months.min()),
                "last_month": str(months.max()),
                "by_survivors": int(table["reject_by"].sum()),
            }
        )
        missing_rows += [{"file": name, "signalname": m, "reason": "not in file"} for m in missing]
        missing_rows += [
            {"file": name, "signalname": s, "reason": "fewer than 60 post-publication months"}
            for s in short
        ]
        g = table.copy()
        g.insert(0, "file", name)
        gross.append(g)
        s = survivor_status(table, missing, short, registered)
        s.insert(0, "file", name)
        surv.append(s)
        if role != "secondary":
            decay.append(decay_models(name, long, family))
        log.info("%s: %d tested, %d BY survivors", name, len(table), int(table["reject_by"].sum()))
    surv_df = pd.concat(surv, ignore_index=True)
    out = {
        "revision_tiny_files": pd.DataFrame(files),
        "revision_tiny_missing": pd.DataFrame(missing_rows),
        "revision_tiny_gross": pd.concat(gross, ignore_index=True),
        "revision_tiny_survivors": surv_df,
        "revision_tiny_decay": pd.concat(decay, ignore_index=True),
    }
    for stem, frame in out.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False)
    counts = pd.crosstab(surv_df["file"], surv_df["status"])
    print(counts.to_string())
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=RAW)
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.raw_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
