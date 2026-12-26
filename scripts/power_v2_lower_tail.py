"""Size of the mirrored (lower tail) test of PREREGISTRATION_v2.md section 7.

Run: uv run python scripts/power_v2_lower_tail.py [--n-paths 10000] [--n-jobs 8]

The mirrored test is the section 4.2 procedure on the negated pool series: count =
1 + #{t_boot >= t_obs} of -x, reject at a look iff count <= that look's registered max count.
The max counts were calibrated on the upper tail only, so this script measures the false
positive rate of the mirrored rule under the same three nulls and the same fresh-path set up
as scripts/power_v2.py, with a new seed (20261228) so the paths differ from the other checks.

Each null path is drawn exactly as in csa.v2.calibration (same rng stream per path) and then
negated before the three looks are counted. Only pre-2024 data is read, through the locked
loaders used by scripts/power_v2.py.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

from power_v2 import (
    BLOCK_LENGTH,
    LOOKS,
    POOLS,
    RESULTS,
    SIZE_NULLS,
    PoolContext,
    rejection_summary,
)

from csa.v2.calibration import (
    _ar1_path,
    _lag1,
    _look_counts,
    _stationary_indices,
)

log = logging.getLogger("power_v2_lower_tail")

SEED_LOWER = 20261228
CUTOFFS = RESULTS / "power_v2_cutoffs.csv"
OUT_CSV = RESULTS / "power_v2_size_check_lower.csv"

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


def registered_max_counts(path: Path = CUTOFFS) -> dict[str, tuple[int, ...]]:
    """Registered max_count per pool at the looks in LOOKS, read from the cutoffs file."""
    table = pd.read_csv(path)
    out: dict[str, tuple[int, ...]] = {}
    for pool in POOLS:
        sub = table.loc[table["pool"] == pool].set_index("look_months")
        out[pool] = tuple(int(sub["max_count"].astype(int).loc[m]) for m in LOOKS)
    return out


def _negated_counts(
    paths: range, *, series: FloatArray, n_boot: int, seed: int, null: str
) -> IntArray:
    """Counts 1 + #{t_boot >= t_obs} of the negated null path, shape (n_paths, n_looks)."""
    centred = series - series.mean()
    vol, phi = float(series.std(ddof=1)), _lag1(series)
    zero = np.zeros(1)
    out = np.empty((len(paths), len(LOOKS)), dtype=np.int64)
    for j, i in enumerate(paths):
        rng = np.random.default_rng([seed, i])
        if null == "block_resample":
            idx = _stationary_indices(series.size, max(LOOKS), BLOCK_LENGTH, rng)
            noise = centred[idx]
        else:
            noise = _ar1_path(rng, max(LOOKS), vol, phi, heavy_tails=null == "ar1_t4")
        flipped = -noise
        for k, n in enumerate(LOOKS):
            out[j, k] = _look_counts(flipped[:n], zero, n_boot, BLOCK_LENGTH, rng)[0]
    return out


def lower_tail_counts(
    series: FloatArray, *, n_paths: int, n_boot: int, seed: int, null: str, n_jobs: int
) -> IntArray:
    """Mirrored-test counts for n_paths null paths. Same numbers for any n_jobs."""
    work = partial(_negated_counts, series=series, n_boot=n_boot, seed=seed, null=null)
    if n_jobs <= 1:
        return work(range(n_paths))
    bounds = np.linspace(0, n_paths, min(n_jobs * 4, n_paths) + 1).astype(int)
    chunks = [range(int(a), int(b)) for a, b in itertools.pairwise(bounds) if b > a]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        parts = list(ex.map(work, chunks))
    return np.concatenate(parts, axis=0)


def size_row(
    pool: str, null: str, counts: IntArray, max_count: tuple[int, ...], args: argparse.Namespace
) -> dict[str, float | int | str]:
    """One output row: any-look and marginal rejection rates of the mirrored rule."""
    rates = rejection_summary(counts <= np.asarray(max_count), LOOKS)
    return {
        "pool": pool,
        "null": null,
        "size_any_look": rates["reject_any_look"],
        "size_any_look_se": rates["reject_any_look_se"],
        **{f"marginal_{m}m": rates[f"reject_marginal_{m}m"] for m in LOOKS},
        **{f"marginal_{m}m_se": rates[f"reject_marginal_{m}m_se"] for m in LOOKS},
        **{f"max_count_{m}m": max_count[k] for k, m in enumerate(LOOKS)},
        "n_paths": args.n_paths,
        "n_boot": args.n_boot,
        "seed": SEED_LOWER,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-paths", type=int, default=10_000)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    caps = registered_max_counts()
    rows: list[dict[str, float | int | str]] = []
    for pool in POOLS:
        ctx = PoolContext(pool, RESULTS)
        for null in SIZE_NULLS:
            t0 = time.perf_counter()
            counts = lower_tail_counts(
                ctx.series,
                n_paths=args.n_paths,
                n_boot=args.n_boot,
                seed=SEED_LOWER,
                null=null,
                n_jobs=args.n_jobs,
            )
            row = size_row(pool, null, counts, caps[pool], args)
            log.info(
                "%s %s: any look %.4f (%.0fs)",
                pool,
                null,
                row["size_any_look"],
                time.perf_counter() - t0,
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))
    print(f"total {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
