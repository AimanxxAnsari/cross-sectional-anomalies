"""Size of the mirrored (lower tail) test of PREREGISTRATION_v2.md section 7.

Run: uv run python scripts/power_v2_lower_tail.py [--n-paths 10000] [--n-jobs 8]

The mirrored test is the section 4.2 procedure on the negated pool series: count =
1 + #{t_boot >= t_obs} of -x, reject at a look iff count <= that look's registered max count.
The registered max counts were calibrated on the upper tail only, so the mirrored test gets
its own: calibrated exactly like the registered robust rule (strictest max count over the three
nulls, 20000 paths, seed 20261225, per look marginal quantile rule from
csa.v2.calibration.cutoffs_from_counts) but on negated paths. The script then measures the
false positive rate of the mirrored rule on fresh paths (seed 20261228, same three nulls) with
both the lower calibrated max counts and, for the record, the registered upper ones.

Each null path is drawn exactly as in csa.v2.calibration (same rng stream per path) and then
negated before the three looks are counted. Only pre-2024 data is read, through the locked
loaders used by scripts/power_v2.py.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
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
    ALPHAS,
    BLOCK_LENGTH,
    LOOKS,
    POOLS,
    RESULTS,
    SIZE_NULLS,
    PoolContext,
    rejection_summary,
)

from csa.v2.calibration import (
    ROBUST_NULL,
    CalibratedCutoffs,
    _ar1_path,
    _lag1,
    _look_counts,
    _stationary_indices,
    cutoffs_from_counts,
)

log = logging.getLogger("power_v2_lower_tail")

SEED_LOWER = 20261228
SEED_CAL = 20261225
N_PATHS_CAL = 20_000
CUTOFFS = RESULTS / "power_v2_cutoffs.csv"
OUT_CSV = RESULTS / "power_v2_size_check_lower.csv"
OUT_UPPER_CSV = RESULTS / "power_v2_size_check_lower_upper_cutoffs.csv"
OUT_CUTOFFS = RESULTS / "power_v2_cutoffs_lower.csv"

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


def _se(v: float, n: int) -> float:
    return math.sqrt(max(v * (1.0 - v), 0.0) / n)


def robust_lower_cutoffs(
    counts_by_null: dict[str, IntArray], *, n_boot: int, seed: int = SEED_CAL
) -> CalibratedCutoffs:
    """Strictest max count over the nulls, from negated-path counts (same rule as upper tail).

    Mirrors csa.v2.calibration.calibrate_robust_cutoffs, which draws its own paths, so it
    cannot take counts directly. Each null gives its own per look max count through
    cutoffs_from_counts and the registered value is the minimum over nulls.
    """
    own = {
        n: cutoffs_from_counts(
            c,
            looks=LOOKS,
            alphas=ALPHAS,
            n_boot=n_boot,
            block_length=BLOCK_LENGTH,
            seed=seed,
            null=n,
        )
        for n, c in counts_by_null.items()
    }
    final = tuple(min(o.max_count[k] for o in own.values()) for k in range(len(LOOKS)))
    thr = np.asarray(final)
    rej = {n: c <= thr for n, c in counts_by_null.items()}
    n_paths = next(iter(counts_by_null.values())).shape[0]
    return CalibratedCutoffs(
        looks=LOOKS,
        alphas=tuple(float(a) for a in ALPHAS),
        max_count=final,
        n_boot=n_boot,
        n_paths=n_paths,
        block_length=BLOCK_LENGTH,
        seed=seed,
        null=ROBUST_NULL,
        achieved_marginal=tuple(
            max(float(r[:, k].mean()) for r in rej.values()) for k in range(len(LOOKS))
        ),
        achieved_any_look=max(float(r.any(axis=1).mean()) for r in rej.values()),
    )


def cutoff_rows(
    pool: str,
    rule: CalibratedCutoffs,
    counts_by_null: dict[str, IntArray],
    ctx: PoolContext,
    n_boot: int,
) -> list[dict[str, float | int | str]]:
    """One row per look in the layout of results/power_v2_cutoffs.csv, for the lower tail."""
    own = {
        n: cutoffs_from_counts(
            c,
            looks=LOOKS,
            alphas=ALPHAS,
            n_boot=n_boot,
            block_length=BLOCK_LENGTH,
            seed=rule.seed,
            null=n,
        )
        for n, c in counts_by_null.items()
    }
    thr = np.asarray(rule.max_count)
    rows: list[dict[str, float | int | str]] = []
    for k, m in enumerate(LOOKS):
        row: dict[str, float | int | str] = {
            "pool": pool,
            "look_months": m,
            "alpha": ALPHAS[k],
            "max_count": rule.max_count[k],
            "equivalent_p": rule.max_count[k] / (n_boot + 1),
        }
        for n, o in own.items():
            row[f"max_count_{n}"] = o.max_count[k]
        row["binding_null"] = "+".join(
            n for n, o in own.items() if o.max_count[k] == rule.max_count[k]
        )
        for n, c in counts_by_null.items():
            row[f"achieved_marginal_{n}"] = float((c[:, k] <= thr[k]).mean())
            row[f"achieved_any_look_{n}"] = float((c <= thr).any(axis=1).mean())
        a, anyl = rule.achieved_marginal[k], rule.achieved_any_look
        row.update(
            {
                "achieved_marginal": a,
                "achieved_marginal_se": _se(a, rule.n_paths),
                "achieved_any_look": anyl,
                "achieved_any_look_se": _se(anyl, rule.n_paths),
                "null": rule.null,
                "seed": rule.seed,
                "n_paths": rule.n_paths,
                "n_boot": n_boot,
                "block_length": BLOCK_LENGTH,
                "n_signals": len(ctx.names),
                "noise_months": ctx.series.size,
                "calibration_rule": ctx.rule,
                "pool_monthly_vol": ctx.vol,
                "pool_lag1_autocorr": ctx.phi,
                "tail": "lower_negated_paths",
            }
        )
        rows.append(row)
    return rows


def size_row(
    pool: str,
    null: str,
    counts: IntArray,
    max_count: tuple[int, ...],
    args: argparse.Namespace,
    source: str,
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
        "cutoffs_source": source,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-paths", type=int, default=10_000)
    ap.add_argument("--n-paths-cal", type=int, default=N_PATHS_CAL)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    ap.add_argument("--out-upper", type=Path, default=OUT_UPPER_CSV)
    ap.add_argument("--out-cutoffs", type=Path, default=OUT_CUTOFFS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.perf_counter()
    upper = registered_max_counts()
    cut_rows: list[dict[str, float | int | str]] = []
    low_rows: list[dict[str, float | int | str]] = []
    up_rows: list[dict[str, float | int | str]] = []
    for pool in POOLS:
        ctx = PoolContext(pool, RESULTS)
        cal = {
            null: lower_tail_counts(
                ctx.series,
                n_paths=args.n_paths_cal,
                n_boot=args.n_boot,
                seed=SEED_CAL,
                null=null,
                n_jobs=args.n_jobs,
            )
            for null in SIZE_NULLS
        }
        rule = robust_lower_cutoffs(cal, n_boot=args.n_boot)
        cut_rows.extend(cutoff_rows(pool, rule, cal, ctx, args.n_boot))
        log.info(
            "%s lower max counts %s (%.0fs)", pool, rule.max_count, time.perf_counter() - start
        )
        for null in SIZE_NULLS:
            counts = lower_tail_counts(
                ctx.series,
                n_paths=args.n_paths,
                n_boot=args.n_boot,
                seed=SEED_LOWER,
                null=null,
                n_jobs=args.n_jobs,
            )
            low_rows.append(size_row(pool, null, counts, rule.max_count, args, "lower_calibrated"))
            up_rows.append(size_row(pool, null, counts, upper[pool], args, "registered_upper"))
            log.info(
                "%s %s: any look %.4f (upper cutoffs %.4f)",
                pool,
                null,
                low_rows[-1]["size_any_look"],
                up_rows[-1]["size_any_look"],
            )
    for rows, path in (
        (cut_rows, args.out_cutoffs),
        (low_rows, args.out),
        (up_rows, args.out_upper),
    ):
        table = pd.DataFrame(rows)
        table.to_csv(path, index=False)
        print(path.name)
        print(table.round(4).to_string(index=False))
    print(f"total {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
