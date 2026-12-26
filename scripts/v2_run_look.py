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

The trigger is always the narrow pool's (--narrow-pool, --narrow-drop). A run for another pool
(the wide one, with its own --pool) must use that same look. If that pool lacks n balanced months
it is "not run": ``run`` writes a status row, logs nothing, opens no returns, and exits 0.
Files for a non-narrow pool carry a _wide suffix, for example v2_look1_wide.csv.

``run`` writes results/v2_look<N>.csv (F1), and with --eb-posteriors also v2_look<N>_e1.csv, and
with --costs-csv (columns signalname, date, cost, turnover; decimals) a descriptive net report
v2_look<N>_net.csv for ShortInterest and VolumeTrend. The net report makes no test decision.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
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
    load_lower_max_counts,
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
from csa.v2.lower_tail import calibrate_lower_series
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


@dataclasses.dataclass(frozen=True)
class PoolFix:
    """Result of the pool exits and the look trigger for one release.

    kept and dropped are for the pool in --pool. trigger is the look the NARROW pool triggers
    (None if none). n_balanced is the balanced forward month count of the kept --pool members.
    is_narrow is True when --pool is the narrow pool itself.
    """

    kept: list[str]
    dropped: dict[str, str]
    trigger: int | None
    n_balanced: int
    is_narrow: bool


def _exits(pool: Path, drop: str, args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """Members of a pool after the section 4.4 step 3 exits. Reads dates only."""
    previous = pool_members(pool, split(drop))
    ext = read_forward_extent(args.release, signals=previous)
    kept, dropped = pool_exits(
        previous, ext, release_last_month(args.release), changed=split(args.changed)
    )
    return list(kept), dropped


def _balanced(args: argparse.Namespace, kept: list[str]) -> int:
    """Balanced forward months of the kept members, 0 for an empty pool."""
    return balanced_month_count(args.release, signals=kept) if kept else 0


def fix_pool(args: argparse.Namespace) -> PoolFix:
    """Apply the pool exits, then the look trigger. Reads dates only and logs nothing.

    The trigger always comes from the narrow pool's remaining members (section 4.3), using
    --narrow-pool and --narrow-drop. When --pool is the same file, it is the narrow pool and
    --drop applies to both.
    """
    is_narrow = Path(args.pool).resolve() == Path(args.narrow_pool).resolve()
    kept, dropped = _exits(args.pool, args.drop, args)
    n_balanced = _balanced(args, kept)
    if is_narrow:
        narrow_balanced = n_balanced
    else:
        narrow_kept, _ = _exits(args.narrow_pool, args.narrow_drop, args)
        narrow_balanced = _balanced(args, narrow_kept)
    trigger = trigger_look(narrow_balanced, args.looks_run)
    return PoolFix(kept, dropped, trigger, n_balanced, is_narrow)


def wide_runnable(fix: PoolFix, look: int) -> tuple[bool, str]:
    """Whether the --pool pool can run at this look: it needs n balanced months of its own."""
    need = LOOK_MONTHS[look - 1]
    if not fix.kept:
        return False, "no remaining members"
    if fix.n_balanced < need:
        return False, f"{fix.n_balanced} balanced months, need {need}"
    return True, ""


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def membership_row(args: argparse.Namespace, fix: PoolFix) -> dict[str, str]:
    """One-row membership record: release hash and last month, kept, dropped, narrow trigger."""
    return {
        "pool": "narrow" if fix.is_narrow else "wide",
        "release_sha256": sha256_file(args.release),
        "release_last_month": str(release_last_month(args.release)),
        "kept": ";".join(fix.kept),
        "dropped": ";".join(f"{k}:{v}" for k, v in fix.dropped.items()),
        "dropped_names": ";".join(fix.dropped),
        "narrow_trigger": "" if fix.trigger is None else str(fix.trigger),
        "looks_run": str(args.looks_run),
    }


def read_membership(path: Path) -> dict[str, str]:
    """Read a membership record written by `membership --membership-out` (all values text)."""
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if len(frame) != 1:
            raise ValueError(f"expected one row, got {len(frame)}")
        return {str(k): str(v) for k, v in frame.iloc[0].items()}
    except (OSError, ValueError) as exc:
        raise StatsInputError(f"cannot read membership file {path}: {exc}") from exc


def check_membership(args: argparse.Namespace, fix: PoolFix) -> None:
    """Refuse if the pool or trigger differs from the committed record, or a past drop is missing.

    Runs before any forward month is opened or logged. Compares the kept list (as a set) and the
    narrow trigger with ``--membership``, and requires every signal dropped in a
    ``--previous-membership`` file to be in ``--drop``.
    """
    if args.membership is not None:
        rec = read_membership(args.membership)
        want_kept = {t for t in rec.get("kept", "").split(";") if t}
        trig = "" if fix.trigger is None else str(fix.trigger)
        if want_kept != set(fix.kept) or rec.get("narrow_trigger") != trig:
            raise StatsInputError(
                f"membership file {args.membership} does not match this run: file kept "
                f"{sorted(want_kept)} trigger {rec.get('narrow_trigger')!r}, now kept "
                f"{sorted(fix.kept)} trigger {trig!r}"
            )
    given = set(split(args.drop))
    for prev in args.previous_membership:
        gone = {t for t in read_membership(prev).get("dropped_names", "").split(";") if t}
        missing = sorted(gone - given)
        if missing:
            raise StatsInputError(f"{prev} lists dropped signals that are not in --drop: {missing}")


def cmd_membership(args: argparse.Namespace) -> int:
    """Print the pool exits and the look this release triggers. Dates only, logs nothing."""
    fix = fix_pool(args)
    if args.membership_out is not None:
        args.membership_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([membership_row(args, fix)]).to_csv(args.membership_out, index=False)
    print("kept:", ",".join(fix.kept))
    print("dropped:", ", ".join(f"{k} ({v})" for k, v in fix.dropped.items()) or "none")
    if fix.trigger is None:
        print(f"no look triggered (looks run so far: {args.looks_run})")
    else:
        print(f"narrow pool triggers look {fix.trigger} ({LOOK_MONTHS[fix.trigger - 1]} months)")
        if not fix.is_narrow:
            ok, why = wide_runnable(fix, fix.trigger)
            print(f"this pool at look {fix.trigger}: " + ("can run" if ok else f"not run ({why})"))
    if fix.dropped:
        print("recalibrate the cutoffs for the kept pool and commit them before `run`")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Calibrate cutoffs for a pool from a v1 noise panel CSV (index column date).

    --tail upper (default) is the registered F1 rule. --tail lower calibrates the mirrored test
    on negated null paths (csa.v2.lower_tail), for a pool that shrank.
    """
    panel = pd.read_csv(args.noise_panel, index_col=0, parse_dates=True)
    members = split(args.members)
    settings: dict[str, Any] = {}
    if args.n_paths is not None:
        settings["n_paths"] = args.n_paths
    if args.n_boot is not None:
        settings["n_boot"] = args.n_boot
    if args.tail == "lower":
        settings["calibrate"] = calibrate_lower_series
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
    fix = fix_pool(args)
    kept, dropped = fix.kept, fix.dropped
    if fix.trigger != args.look:
        raise StatsInputError(
            f"look {args.look} was requested but the narrow pool triggers "
            f"{'no look' if fix.trigger is None else f'look {fix.trigger}'} "
            f"(looks run so far: {args.looks_run})"
        )
    out_dir = args.out_dir
    tag = "" if fix.is_narrow else "_wide"
    check_membership(args, fix)
    ok, why = wide_runnable(fix, args.look)
    if not ok:
        # Section 4.3: no balanced months for this pool, so it is "not run". Nothing is opened.
        out_dir.mkdir(parents=True, exist_ok=True)
        row = {"look": args.look, "status": "not run", "reason": why, "members": ";".join(kept)}
        pd.DataFrame([row]).to_csv(out_dir / f"v2_look{args.look}{tag}.csv", index=False)
        print(f"look {args.look}: not run for this pool ({why})")
        return 0
    cutoffs, cut_members = load_cutoffs(args.cutoffs)
    if set(kept) != set(cut_members):
        raise StatsInputError(
            f"cutoffs were calibrated for {sorted(cut_members)} but the pool for this look is "
            f"{sorted(kept)} (dropped {sorted(dropped)}); recalibrate and commit first"
        )
    lower = lower_max_counts(args, fix.is_narrow, kept)
    cfg = DataConfig(repo_root=args.repo_root)
    months = load_forward_months(
        args.release, signals=list(kept), n_months=n, reason=args.reason, data_config=cfg
    )
    res = run_look(months, args.look - 1, cutoffs, members=kept, lower_max_counts=lower)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = dataclasses.asdict(res)
    row["members"] = ";".join(res.members)
    row["dropped"] = ";".join(f"{k}:{v}" for k, v in dropped.items())
    pd.DataFrame([row]).to_csv(out_dir / f"v2_look{args.look}{tag}.csv", index=False)
    print(
        f"F1 look {args.look}: mean {res.mean_bps:.1f} bps, count {res.count}, "
        f"max_count {res.max_count}, reject {res.reject}"
    )
    print(
        f"mirrored: count {res.mirrored_count}, max_count {res.mirrored_max_count}, "
        f"rejects {res.mirrored_rejects}; positive 12-month blocks "
        f"{res.n_blocks_positive} of {res.n_blocks}"
    )
    if args.eb_posteriors is not None:
        pred = pd.read_csv(args.eb_posteriors)
        pred = pred.loc[pred["signalname"].isin(kept)].reset_index(drop=True)
        scored, n_in, n_tot = score_predictions(pred, forward_sharpes(months), n)
        scored.to_csv(out_dir / f"v2_look{args.look}{tag}_e1.csv", index=False)
        print(f"E1: {n_in} of {n_tot} forward Sharpe ratios inside the predictive interval")
    if args.costs_csv is not None:
        write_net(months, read_costs(args.costs_csv), out_dir / f"v2_look{args.look}{tag}_net.csv")
    return 0


def lower_max_counts(args: argparse.Namespace, is_narrow: bool, kept: list[str]) -> tuple[int, ...]:
    """Mirrored max counts for this pool from --cutoffs-lower (CSV by pool, or calibrate JSON).

    A .json file is the output of `calibrate --tail lower` and must match the kept members.
    """
    path: Path = args.cutoffs_lower
    if path.suffix == ".json":
        cut, members = load_cutoffs(path)
        if set(members) != set(kept):
            raise StatsInputError(
                f"lower cutoffs were calibrated for {sorted(members)}, the pool is {sorted(kept)}"
            )
        return cut.max_count
    return load_lower_max_counts(path, "narrow" if is_narrow else "wide", LOOK_MONTHS)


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
            "--narrow-pool",
            type=Path,
            default=RESULTS / "v2_pool_narrow.csv",
            help="narrow pool file, used for the look trigger",
        )
        p.add_argument(
            "--narrow-drop",
            default="",
            help="comma list of narrow pool signals that already left (trigger only)",
        )
        p.add_argument(
            "--changed",
            default="",
            help="comma list of signals the revision check marked definition changed",
        )
        p.add_argument("--looks-run", type=int, choices=(0, 1, 2, 3), default=0)
        if name == "membership":
            p.add_argument("--membership-out", type=Path, default=None)
        if name == "run":
            p.add_argument("--cutoffs", type=Path, required=True)
            p.add_argument(
                "--cutoffs-lower",
                type=Path,
                default=RESULTS / "power_v2_cutoffs_lower.csv",
                help="mirrored test max counts: CSV by pool, or JSON from calibrate --tail lower",
            )
            p.add_argument("--membership", type=Path, default=None)
            p.add_argument("--previous-membership", type=Path, action="append", default=[])
            p.add_argument("--reason", required=True)
            p.add_argument("--out-dir", type=Path, default=RESULTS)
            p.add_argument("--eb-posteriors", type=Path, default=None)
            p.add_argument("--costs-csv", type=Path, default=None)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--noise-panel", type=Path, required=True)
    cal.add_argument("--members", required=True)
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("--tail", choices=("upper", "lower"), default="upper")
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
