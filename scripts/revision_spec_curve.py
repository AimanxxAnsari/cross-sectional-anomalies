"""R8 specification curve (post-registration): 1,944 combinations of analyst choices.

Run: uv run python scripts/revision_spec_curve.py
Reads returns only through the locked loader (no month after 2023-12) and the pinned French
factors. Writes results/revision_spec_curve{,_by_signal,_by_choice,_summary}.csv.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT
from csa.revision import load_factors, load_family, load_long, post_publication_wide, windows_for
from csa.revision.spec_curve import (
    CORRECTION_NAMES,
    LAG_SETTINGS,
    MEASURES,
    SHIFTS,
    STARTS,
    WEIGHTINGS,
    CellResult,
    build_grid,
    by_choice_table,
    by_signal_table,
    cell_result,
    family_cell,
    registered_check,
    restrict,
    summarise_curve,
    summary_table,
)

log = logging.getLogger("revision_spec_curve")
RAW = REPO_ROOT / "data" / "raw"
OUT = REPO_ROOT / "results"


def run(raw_dir: Path = RAW, out_dir: Path = OUT) -> dict[str, pd.DataFrame]:
    """Run every cell of the grid and write the four CSVs."""
    family = load_family()
    names = family["signalname"].tolist()
    registered = (
        pd.read_csv(out_dir / "h2_gross.csv").query("reject_by")["signalname"].astype(str).tolist()
    )
    factors = load_factors()
    results: dict[str, CellResult] = {}
    for weighting, fname in WEIGHTINGS:
        long = load_long(names, path=raw_dir / fname)
        have = [n for n in names if n in set(long["anomaly"])]
        for shift in SHIFTS:
            windows = windows_for(have, family, publication_shift_years=shift)
            full = post_publication_wide(long, windows)
            for start in STARTS:
                wide = restrict(full, start)
                for measure in MEASURES:
                    for lag in LAG_SETTINGS:
                        table = family_cell(wide, measure, factors, lag)
                        for corr in CORRECTION_NAMES:
                            sid = f"{measure}|{weighting}|s{shift}|{start}|l{lag}|{corr}"
                            results[sid] = cell_result(table, corr, len(names))
        log.info("done weighting %s", weighting)
    grid = build_grid()
    if not registered_check(results, grid, registered):
        raise RuntimeError("registered combination did not return the registered survivors")
    curve = summarise_curve(grid, results, registered, names)
    by_signal = by_signal_table(results, grid, registered, names)
    reg_n = int(curve.loc[curve["is_registered"], "n_survivors"].iloc[0])
    outputs = {
        "revision_spec_curve": curve,
        "revision_spec_curve_by_signal": by_signal,
        "revision_spec_curve_by_choice": by_choice_table(curve),
        "revision_spec_curve_summary": summary_table(curve, by_signal, reg_n),
    }
    for name, df in outputs.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.time()
    run()
    log.info("run time %.1f s", time.time() - t0)
