"""W4 (post-registration): tiny-stocks robustness on the pinned OSAP alternative files.

Run: uv run python scripts/revision_tiny_stocks.py
Reads only data/raw files through csa.revision.load_long (2024 onward is cut on read) and
writes results/revision_tiny_*.csv (files, missing, gross, survivors, decay, new_survivors,
counts). Basis points a month.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT
from csa.revision import load_family, load_long
from csa.revision.tiny_stocks import (
    FILES,
    check_cut,
    count_row,
    decay_models,
    file_layout,
    gross_tests,
    new_survivors,
    survivor_status,
)

log = logging.getLogger("revision_tiny_stocks")
RAW = REPO_ROOT / "data" / "raw"
RESULTS = REPO_ROOT / "results"
POST_REG = "post-registration"
DECILE_FILE = "PredictorAltPorts_DecilesVW.parquet"
ORIGINAL_FILE = "PredictorPortsFull.parquet"


def sha256_of(path: Path) -> str:
    """sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hashes() -> dict[str, str]:
    """sha256 per file name from data/manifest.json (checked by hand against the plan table)."""
    manifest = json.loads((REPO_ROOT / "data" / "manifest.json").read_text())
    entries = manifest["files"] if isinstance(manifest, dict) and "files" in manifest else manifest
    return {e["name"]: e["sha256"] for e in entries}


def run(raw_dir: Path = RAW, out_dir: Path = RESULTS) -> dict[str, pd.DataFrame]:
    """Run every file and write the five CSVs. Returns the frames keyed by file stem."""
    family = load_family()
    h2 = pd.read_csv(out_dir / "h2_gross.csv")
    registered: list[str] = h2.loc[h2["reject_by"].astype(bool), "signalname"].tolist()
    files, missing_rows, gross, surv, decay = [], [], [], [], []
    new_rows, count_rows = [], []
    hashes = manifest_hashes()
    decile_names: list[str] = []
    original_long = None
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
        last_month = check_cut(long)
        digest = sha256_of(path)
        sha_ok = digest == hashes[name] if name in hashes else None
        if sha_ok is False:
            log.error("%s sha256 differs from the manifest", name)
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
                "first_month": str(long["month"].min()),
                "last_month": last_month,
                "cut_at_2023_12": last_month == "2023-12",
                "sha256": digest,
                "sha256_matches_manifest": sha_ok,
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
        if name == ORIGINAL_FILE:
            original_long = long
        if name == DECILE_FILE:
            decile_names = sorted(set(long["anomaly"]))
        if role != "reference_main":
            new_rows.append(new_survivors(table, h2, registered, name, role))
        count_rows.append(count_row(name, role, table, missing, short, registered))
        if role != "secondary":
            decay.append(decay_models(name, long, family))
        log.info("%s: %d tested, %d BY survivors", name, len(table), int(table["reject_by"].sum()))
    if original_long is not None and decile_names:
        sub = family[family["signalname"].isin(decile_names)].reset_index(drop=True)
        table, missing, short = gross_tests(original_long, sub)
        count_rows.append(
            count_row(
                f"{ORIGINAL_FILE} restricted to the {len(sub)} signals in {DECILE_FILE}",
                "restricted_original",
                table,
                sorted(set(family["signalname"]) - set(decile_names)),
                short,
                registered,
            )
        )
    surv_df = pd.concat(surv, ignore_index=True)
    out = {
        "revision_tiny_files": pd.DataFrame(files),
        "revision_tiny_missing": pd.DataFrame(missing_rows),
        "revision_tiny_gross": pd.concat(gross, ignore_index=True),
        "revision_tiny_survivors": surv_df,
        "revision_tiny_decay": pd.concat(decay, ignore_index=True),
        "revision_tiny_new_survivors": pd.concat(new_rows, ignore_index=True),
        "revision_tiny_counts": pd.DataFrame(count_rows),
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
