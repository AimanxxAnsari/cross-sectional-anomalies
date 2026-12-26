"""Command-line steps for a v2 forward look: membership, calibrate, revision and run.

Run (later, on a real release; tested here on synthetic files only):
    uv run python scripts/v2_run_look.py membership --release R --changed A,B --looks-run 0
    uv run python scripts/v2_run_look.py calibrate --noise-panel P.csv --members A,B --out C.json
    uv run python scripts/v2_run_look.py revision --new NEW --old OLD --reason WHY
    uv run python scripts/v2_run_look.py run --release R --look 1 --changed A,B --looks-run 0 \
        --cutoffs C.json --reason WHY

Order for a look (PREREGISTRATION_v2.md section 4.3): revision, then membership (dates only),
then calibrate if the pool shrank and commit the cutoffs file, then run. ``run`` refuses to open
any forward month if the cutoffs file was calibrated for a different pool than the one that
remains after the membership rule.

``run`` writes results/v2_look<N>.csv (F1), and with --eb-posteriors also v2_look<N>_e1.csv, and
with --costs-csv (columns signalname, date, cost, turnover; decimals) a descriptive net report
v2_look<N>_net.csv for ShortInterest and VolumeTrend. The net report makes no test decision.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from csa.data.config import REPO_ROOT, DataConfig
from csa.errors import CSAError, StatsInputError
from csa.v2.eb_check import forward_sharpes, score_predictions
from csa.v2.forward import (
    cutoffs_for_membership,
    load_cutoffs,
    net_descriptive,
    pool_exits,
    run_look,
    save_cutoffs,
    trigger_look,
)
from csa.v2.forward_data import (
    LOOK_MONTHS,
    balanced_month_count,
    load_forward_months,
    load_revision_window,
    read_forward_extent,
    release_last_month,
)
from csa.v2.revision import revision_table

log = logging.getLogger("v2_run_look")
RESULTS = REPO_ROOT / "results"
NET_SIGNALS = ("ShortInterest", "VolumeTrend")


def pool_members(pool_csv: Path, drop: list[str]) -> list[str]:
    """Included rows of the pool file, minus signals that already left (--drop)."""
    frame = pd.read_csv(pool_csv)
    names = [str(s) for s in frame.loc[frame["included"].astype(bool), "signalname"]]
    unknown = [d for d in drop if d not in names]
    if unknown:
        raise StatsInputError(f"--drop names not in the pool: {unknown}")
    return [n for n in names if n not in drop]


def split(text: str) -> list[str]:
    """Comma-separated names to a list, empty string to an empty list."""
    return [t.strip() for t in text.split(",") if t.strip()]


def fix_pool(args: argparse.Namespace) -> tuple[list[str], dict[str, str], int | None]:
    """Apply the pool exits, then the look trigger. Reads dates only and logs nothing.

    Returns (kept, dropped with reasons, triggered look number or None).
    """
    previous = pool_members(args.pool, split(args.drop))
    ext = read_forward_extent(args.release, signals=previous)
    kept, dropped = pool_exits(
        previous, ext, release_last_month(args.release), changed=split(args.changed)
    )
    n_balanced = balanced_month_count(args.release, signals=list(kept)) if kept else 0
    return list(kept), dropped, trigger_look(n_balanced, args.looks_run)


def cmd_membership(args: argparse.Namespace) -> int:
    """Print the pool exits and the look this release triggers. Dates only, logs nothing."""
    kept, dropped, look = fix_pool(args)
    print("kept:", ",".join(kept))
    print("dropped:", ", ".join(f"{k} ({v})" for k, v in dropped.items()) or "none")
    if look is None:
        print(f"no look triggered (looks run so far: {args.looks_run})")
    else:
        print(f"triggers look {look} ({LOOK_MONTHS[look - 1]} balanced months)")
    if dropped:
        print("recalibrate the cutoffs for the kept pool and commit them before `run`")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Calibrate cutoffs for a pool from a v1 noise panel CSV (index column date)."""
    panel = pd.read_csv(args.noise_panel, index_col=0, parse_dates=True)
    members = split(args.members)
    settings: dict[str, Any] = {}
    if args.n_paths is not None:
        settings["n_paths"] = args.n_paths
    if args.n_boot is not None:
        settings["n_boot"] = args.n_boot
    cut = cutoffs_for_membership(panel, members, **settings)
    save_cutoffs(args.out, cut, members)
    print("max_count", cut.max_count, "achieved", cut.achieved_marginal)
    return 0


def cmd_revision(args: argparse.Namespace) -> int:
    """Compare a new release with the old one on months up to 2025-12 (logged)."""
    family = pd.read_csv(args.family)
    years = dict(zip(family["signalname"].tolist(), family["year"].tolist(), strict=True))
    names = pool_members(args.pool, split(args.drop))
    first = {n: f"{int(years[n]) + 1}-01" for n in names}
    cfg = DataConfig(repo_root=args.repo_root)
    new = load_revision_window(args.new, signals=names, reason=args.reason, data_config=cfg)
    old = load_revision_window(args.old, signals=names, reason=args.reason, data_config=cfg)
    table = revision_table(new, old, first)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table[["signal", "n_common", "r2", "corr2", "changed"]].to_string())
    return 0


def read_costs(path: Path) -> pd.DataFrame:
    """Costs CSV (signalname, date, cost, turnover) with dates snapped to month end."""
    frame = pd.read_csv(path, parse_dates=["date"])
    frame["date"] = frame["date"].dt.normalize() + pd.offsets.MonthEnd(0)
    return frame


def cmd_run(args: argparse.Namespace) -> int:
    """Open the look's forward months and run F1 (and the optional E1 and net reports)."""
    n = LOOK_MONTHS[args.look - 1]
    cutoffs, cut_members = load_cutoffs(args.cutoffs)
    kept, dropped, triggered = fix_pool(args)
    if triggered != args.look:
        raise StatsInputError(
            f"look {args.look} was requested but this release triggers "
            f"{'no look' if triggered is None else f'look {triggered}'} "
            f"(looks run so far: {args.looks_run})"
        )
    if set(kept) != set(cut_members):
        raise StatsInputError(
            f"cutoffs were calibrated for {sorted(cut_members)} but the pool for this look is "
            f"{sorted(kept)} (dropped {sorted(dropped)}); recalibrate and commit first"
        )
    cfg = DataConfig(repo_root=args.repo_root)
    months = load_forward_months(
        args.release, signals=list(kept), n_months=n, reason=args.reason, data_config=cfg
    )
    res = run_look(months, args.look - 1, cutoffs, members=kept)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    row = dataclasses.asdict(res)
    row["members"] = ";".join(res.members)
    row["dropped"] = ";".join(f"{k}:{v}" for k, v in dropped.items())
    pd.DataFrame([row]).to_csv(out_dir / f"v2_look{args.look}.csv", index=False)
    print(
        f"F1 look {args.look}: mean {res.mean_bps:.1f} bps, count {res.count}, "
        f"max_count {res.max_count}, reject {res.reject}"
    )
    if args.eb_posteriors is not None:
        pred = pd.read_csv(args.eb_posteriors)
        pred = pred.loc[pred["signalname"].isin(kept)].reset_index(drop=True)
        scored, n_in, n_tot = score_predictions(pred, forward_sharpes(months), n)
        scored.to_csv(out_dir / f"v2_look{args.look}_e1.csv", index=False)
        print(f"E1: {n_in} of {n_tot} forward Sharpe ratios inside the predictive interval")
    if args.costs_csv is not None:
        write_net(months, read_costs(args.costs_csv), out_dir / f"v2_look{args.look}_net.csv")
    return 0


def write_net(months: pd.DataFrame, costs: pd.DataFrame, path: Path) -> None:
    """Descriptive net report for the net signals that are in the pool. No test decision."""
    rows = []
    for name in NET_SIGNALS:
        if name not in months.columns:
            log.warning("%s is not in the pool for this look, no net report", name)
            continue
        sub = costs.loc[costs["signalname"] == name].set_index("date")
        rep = net_descriptive(months[name], sub["cost"], sub["turnover"], signal=name)
        rows.append({**dataclasses.asdict(rep), "decision": "none (descriptive)"})
    pd.DataFrame(rows).to_csv(path, index=False)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one sub-command per step."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("membership", "run"):
        p = sub.add_parser(name)
        p.add_argument("--release", type=Path, required=True)
        p.add_argument("--look", type=int, choices=(1, 2, 3), required=(name == "run"))
        p.add_argument("--pool", type=Path, default=RESULTS / "v2_pool_narrow.csv")
        p.add_argument("--drop", default="", help="comma list of signals that already left")
        p.add_argument(
            "--changed",
            default="",
            help="comma list of signals the revision check marked definition changed",
        )
        p.add_argument("--looks-run", type=int, choices=(0, 1, 2, 3), default=0)
        if name == "run":
            p.add_argument("--cutoffs", type=Path, required=True)
            p.add_argument("--reason", required=True)
            p.add_argument("--out-dir", type=Path, default=RESULTS)
            p.add_argument("--eb-posteriors", type=Path, default=None)
            p.add_argument("--costs-csv", type=Path, default=None)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--noise-panel", type=Path, required=True)
    cal.add_argument("--members", required=True)
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("--n-paths", type=int, default=None)
    cal.add_argument("--n-boot", type=int, default=None)
    rev = sub.add_parser("revision")
    rev.add_argument("--new", type=Path, required=True)
    rev.add_argument("--old", type=Path, required=True)
    rev.add_argument("--reason", required=True)
    rev.add_argument("--family", type=Path, default=RESULTS / "family.csv")
    rev.add_argument("--pool", type=Path, default=RESULTS / "v2_pool_narrow.csv")
    rev.add_argument("--out", type=Path, default=RESULTS / "v2_revision_check.csv")
    rev.add_argument("--drop", default="", help="comma list of signals that already left")
    return ap


COMMANDS = {
    "membership": cmd_membership,
    "calibrate": cmd_calibrate,
    "revision": cmd_revision,
    "run": cmd_run,
}


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return COMMANDS[args.cmd](args)
    except CSAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
