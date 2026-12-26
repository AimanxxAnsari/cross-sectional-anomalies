"""EXPLORATORY: how much do the Romano-Wolf p-values move with the bootstrap seed?

Run: uv run python scripts/run_rw_seed_stability.py
The registered seed is fixed in csa.registered.REGISTERED and the registered results keep it.
This script reruns only the Romano-Wolf stepdown, for the H2 family and the H3 primary family,
under 10 other seeds. Replications (10,000) and every other registered setting stay as
registered. Inputs and code path are the ones in scripts/run_registered.py (same loaders, same
panels, same evaluate_family), so the only thing that changes is the seed. Only pre-2024
returns are read (load_returns) and data/interim/costs_monthly.parquet.

Files:
  exploratory_rw_seeds.csv           one row per family, seed and signal with RW p below the
                                     cutoff for any seed (plus the survivor count of that seed)
  exploratory_rw_seeds_summary.csv   min, median and max RW p per signal over the 10 seeds,
                                     next to the registered-seed value
  exploratory_rw_seeds_survivors.csv RW survivor count per family and seed
Every row carries a `label` column saying EXPLORATORY. None of this changes a registered result.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_registered as rr

from csa.data import load_returns
from csa.registered import REGISTERED, RegisteredSpec

log = logging.getLogger("run_rw_seed_stability")

LABEL = "EXPLORATORY (not pre-registered)"
P_CUTOFF = 0.2
N_SEEDS = 10
# Seeds are the registered seed plus 1..10, so they are easy to list and none repeats it.
SEED_OFFSETS = tuple(range(1, N_SEEDS + 1))
FAMILIES = ("h2", "h3_primary")
REGISTERED_ROLE = "registered"
ALTERNATIVE_ROLE = "alternative"

DEFAULT_PATHS = {
    k: v
    for k, v in rr.DEFAULT_PATHS.items()
    if k in ("returns", "family", "validation", "costs", "out_dir")
}


def load_panels(paths: dict[str, Path]) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Post-publication gross panel, the H3 primary names and the monthly costs.

    Mirrors the start of run_registered.run, using its own functions.
    """
    family = pd.read_csv(paths["family"])
    meta = family.loc[family[rr.FAMILY_INCLUDED_H2].astype(bool)].reset_index(drop=True)
    names = meta[rr.SIGNAL].tolist()
    returns = load_returns(Path(paths["returns"]))
    long = rr.to_long(returns, names)
    windows = rr.windows_for(names, meta)
    gross_wide = rr.post_publication_wide(long, windows)
    validation = pd.read_csv(paths["validation"]).set_index(rr.SIGNAL)[rr.VALIDATION_STATUS]
    primary = validation.index[validation == rr.STATUS_PASS].tolist()
    costs = rr.read_costs(Path(paths["costs"]))
    return gross_wide, primary, costs


def rw_for_seed(
    gross_wide: pd.DataFrame,
    primary: list[str],
    costs: pd.DataFrame,
    spec: RegisteredSpec,
) -> dict[str, pd.DataFrame]:
    """RW results (signalname, p_rw, reject_rw) per family under the seed held in spec."""
    out: dict[str, pd.DataFrame] = {}
    h2 = rr.evaluate_family(gross_wide, spec).reset_index()
    out["h2"] = h2[[rr.SIGNAL, "p_rw", "reject_rw"]]
    res, _, _, _ = rr.run_h3_family(gross_wide, costs, primary, spec)
    if res is not None:
        out["h3_primary"] = res[[rr.SIGNAL, "p_rw", "reject_rw"]]
    return out


def collect(
    gross_wide: pd.DataFrame,
    primary: list[str],
    costs: pd.DataFrame,
    spec: RegisteredSpec,
) -> pd.DataFrame:
    """Long table of every family, seed and signal. Seed role marks the registered seed."""
    seeds = [(REGISTERED_ROLE, spec.seed)] + [
        (ALTERNATIVE_ROLE, spec.seed + k) for k in SEED_OFFSETS
    ]
    frames = []
    for role, seed in seeds:
        log.info("seed %d (%s)", seed, role)
        per_family = rw_for_seed(gross_wide, primary, costs, dataclasses.replace(spec, seed=seed))
        for fam, res in per_family.items():
            frames.append(res.assign(family=fam, seed=seed, seed_role=role))
    return pd.concat(frames, ignore_index=True)


def survivors_table(all_rows: pd.DataFrame) -> pd.DataFrame:
    """Number of RW rejections per family and seed."""
    grp = all_rows.groupby(["family", "seed_role", "seed"], sort=False)["reject_rw"]
    out = grp.sum().astype(int).rename("n_rw_survivors").reset_index()
    out.insert(0, "label", LABEL)
    return out


def near_signals(all_rows: pd.DataFrame, cutoff: float = P_CUTOFF) -> pd.DataFrame:
    """Rows of every signal whose RW p is below the cutoff under any seed (registered included)."""
    hit = all_rows.loc[all_rows["p_rw"] < cutoff, ["family", rr.SIGNAL]].drop_duplicates()
    keep = all_rows.merge(hit, on=["family", rr.SIGNAL])
    surv = survivors_table(all_rows)[["family", "seed", "n_rw_survivors"]]
    keep = keep.merge(surv, on=["family", "seed"])
    cols = ["family", "seed_role", "seed", rr.SIGNAL, "p_rw", "reject_rw", "n_rw_survivors"]
    keep = keep[cols].sort_values(["family", rr.SIGNAL, "seed"]).reset_index(drop=True)
    keep.insert(0, "label", LABEL)
    return keep


def summarise(near: pd.DataFrame) -> pd.DataFrame:
    """Min, median and max RW p over the alternative seeds, next to the registered-seed p."""
    alt = near.loc[near["seed_role"] == ALTERNATIVE_ROLE]
    stats = alt.groupby(["family", rr.SIGNAL])["p_rw"].agg(["min", "median", "max"])
    stats = stats.rename(columns=lambda c: f"p_rw_{c}")
    stats["n_seeds_reject"] = alt.groupby(["family", rr.SIGNAL])["reject_rw"].sum().astype(int)
    reg = near.loc[near["seed_role"] == REGISTERED_ROLE].set_index(["family", rr.SIGNAL])
    stats["p_rw_registered_seed"] = reg["p_rw"]
    out = stats.reset_index()
    out["n_seeds"] = N_SEEDS
    out.insert(0, "label", LABEL)
    return out


def run(paths: dict[str, Path], n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    """Run all seeds and write the three CSVs. n_boot is for tests only."""
    spec = REGISTERED
    if n_boot is not None:
        spec = dataclasses.replace(spec, romano_wolf_n_boot=n_boot)
    gross_wide, primary, costs = load_panels(paths)
    all_rows = collect(gross_wide, primary, costs, spec)
    near = near_signals(all_rows)
    frames = {
        "exploratory_rw_seeds": near,
        "exploratory_rw_seeds_summary": summarise(near),
        "exploratory_rw_seeds_survivors": survivors_table(all_rows),
    }
    out_dir = Path(paths["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, frame in frames.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False)
    return frames


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for key, default in DEFAULT_PATHS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=Path, default=default)
    ap.add_argument("--n-boot", type=int, default=None, help="TESTS ONLY: replications.")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frames = run({k: getattr(args, k) for k in DEFAULT_PATHS}, args.n_boot)
    print(f"wrote {len(frames)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
