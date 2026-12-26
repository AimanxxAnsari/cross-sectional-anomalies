"""H5: open the 2024-2025 holdout once and run the registered pooled test.

Run this only after the in-sample results and the findings write-up are committed and pushed.
It refuses if the unlock log already has an entry (the holdout is used once) or if the working
tree has uncommitted changes (so the commit in the log entry is the code that ran).

What it does, as registered in PREREGISTRATION.md section 6:

* Picks the H3 primary survivors (BY-adjusted one-sided p below q and a positive net mean).
  If there are none it falls back to the H2 survivors, gross, and then to the average included
  predictor, exactly as the "Definition of survives" paragraph says.
* Calls ``load_holdout_returns`` once. That writes the unlock log line before any data comes back.
* Builds the equal-weighted portfolio of the chosen signals, net of the holdout costs, month by
  month, and runs ``pipeline.holdout_pooled_test`` (stationary block bootstrap, registered
  block length, replications and seed).
* Writes ``results/h5_holdout.csv`` (one row) and ``results/h5_holdout_monthly.csv``.

Returns are decimals per month; the CSVs also carry bps columns.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from csa import pipeline
from csa.data import DataConfig, load_holdout_returns
from csa.data.config import REPO_ROOT
from csa.errors import HoldoutLockedError, StatsInputError
from csa.registered import REGISTERED, RegisteredSpec

log = logging.getLogger("run_holdout")

SIGNAL = "signalname"
BPS = 1e4
REASON = (
    "H5 as pre-registered: pooled one-sided test of the H3 survivors over 2024-01 to 2025-12, "
    "run once after the in-sample findings were committed and pushed."
)

DEFAULT_PATHS = {
    "returns": REPO_ROOT / "data" / "raw" / "PredictorPortsFull.parquet",
    "costs": REPO_ROOT / "data" / "interim" / "costs_monthly_holdout.parquet",
    "h3_primary": REPO_ROOT / "results" / "h3_net_primary.csv",
    "h2_gross": REPO_ROOT / "results" / "h2_gross.csv",
    "family": REPO_ROOT / "results" / "family.csv",
    "out_dir": REPO_ROOT / "results",
}


@dataclass(frozen=True)
class Selection:
    """Which signals H5 tests and on what basis."""

    names: list[str]
    basis: str  # "h3_primary_net", "h2_gross" or "average_predictor_gross"
    net: bool


def survivors(frame: pd.DataFrame, q: float) -> list[str]:
    """Signals with BY p below q and a positive mean, in file order."""
    ok = (frame["p_by"] < q) & (frame["mean"] > 0)
    return frame.loc[ok, SIGNAL].tolist()


def select(paths: dict[str, Path], spec: RegisteredSpec) -> Selection:
    """Apply the registered fallback chain: H3 primary, then H2 gross, then all predictors."""
    h3_frame = pd.read_csv(paths["h3_primary"])
    h3 = survivors(h3_frame, spec.fdr_q)
    if "survives" in h3_frame:
        stored = h3_frame.loc[h3_frame["survives"].astype(bool), SIGNAL].tolist()
        if stored != h3:
            raise StatsInputError(f"H3 survivors {h3} differ from the survives column {stored}")
    if h3:
        return Selection(h3, "h3_primary_net", net=True)
    h2 = survivors(pd.read_csv(paths["h2_gross"]), spec.fdr_q)
    if h2:
        return Selection(h2, "h2_gross", net=False)
    fam = pd.read_csv(paths["family"])
    return Selection(
        fam.loc[fam["included_h2"].astype(bool), SIGNAL].tolist(), "average_predictor_gross", False
    )


def check_not_opened(cfg: DataConfig) -> None:
    """The holdout is used once: refuse if the log already has an entry."""
    p = cfg.holdout_log_path
    if p.exists() and p.read_text(encoding="utf-8").strip():
        raise HoldoutLockedError(f"{p} already has an unlock entry; H5 has been run")


def check_clean_tree(repo_root: Path) -> None:
    """Refuse to run from uncommitted code, so the logged commit is what ran."""
    out = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=True
    )
    if out.stdout.strip():
        raise HoldoutLockedError("commit or stash changes before opening the holdout")


def holdout_months(spec: RegisteredSpec) -> pd.PeriodIndex:
    return pd.period_range(spec.first_holdout_month, spec.last_holdout_month, freq="M")


def cost_panel(costs: pd.DataFrame, sel: Selection, spec: RegisteredSpec) -> pd.DataFrame:
    """Months x signals cost (decimals). Zero for a gross basis. Reads no returns."""
    months = holdout_months(spec)
    if not sel.net:
        return pd.DataFrame(0.0, index=months, columns=sel.names)
    c = costs.loc[costs[SIGNAL].isin(sel.names)].copy()
    c["month"] = pd.PeriodIndex(pd.to_datetime(c["month"]), freq="M")
    if c.duplicated([SIGNAL, "month"]).any():
        raise StatsInputError("holdout costs have duplicate (signal, month) rows")
    cost = c.pivot_table(index="month", columns=SIGNAL, values="cost", aggfunc="first")
    return cost.reindex(index=months, columns=sel.names)


def check_costs_complete(cost: pd.DataFrame) -> None:
    """Refuse before the unlock if any selected signal lacks a cost in a holdout month."""
    missing = cost.isna()
    if missing.any().any():
        gaps = {str(k): int(v) for k, v in missing.sum().items() if v}
        raise StatsInputError(f"holdout costs are missing months: {gaps}")


def holdout_panel(
    returns: pd.DataFrame, cost: pd.DataFrame, sel: Selection, spec: RegisteredSpec
) -> pd.DataFrame:
    """Monthly gross, cost and net of the equal-weighted portfolio over the holdout months.

    A month is used only if every selected signal has a return and a cost, so the portfolio
    weights never change silently. Missing months are reported, not filled.
    """
    months = holdout_months(spec)
    r = returns.loc[returns[SIGNAL].isin(sel.names)].copy()
    r["month"] = pd.PeriodIndex(pd.to_datetime(r["date"]), freq="M")
    gross = r.pivot_table(index="month", columns=SIGNAL, values="ret", aggfunc="first")
    gross = gross.reindex(index=months, columns=sel.names)
    complete = gross.notna().all(axis=1) & cost.notna().all(axis=1)
    out = pd.DataFrame(
        {
            "month": months.astype(str),
            "complete": complete.to_numpy(),
            "gross": gross.mean(axis=1).where(complete).to_numpy(),
            "cost": cost.mean(axis=1).where(complete).to_numpy(),
        }
    )
    out["net"] = out["gross"] - out["cost"]
    return out


def summarise(panel: pd.DataFrame, sel: Selection, spec: RegisteredSpec) -> pd.DataFrame:
    """Run the registered pooled test on the portfolio series and return one summary row."""
    series = panel.loc[panel["complete"], "net"]
    if series.empty:
        raise StatsInputError("no complete holdout month for the selected signals")
    res = pipeline.holdout_pooled_test(series.reset_index(drop=True), spec)
    row = {
        "basis": sel.basis,
        "net": sel.net,
        "signals": ";".join(sel.names),
        "n_signals": len(sel.names),
        "first_month": str(spec.first_holdout_month),
        "last_month": str(spec.last_holdout_month),
        "n_months": int(series.size),
        "n_missing_months": int((~panel["complete"]).sum()),
        "mean_bps": res.mean * BPS,
        "mean_gross_bps": panel.loc[panel["complete"], "gross"].mean() * BPS,
        "mean_cost_bps": panel.loc[panel["complete"], "cost"].mean() * BPS,
        "t_iid": res.t_stat,
        "p_one_sided": res.p_value,
        "ci_low_bps": res.ci_low * BPS,
        "ci_high_bps": res.ci_high * BPS,
        "ci_level": res.ci_level,
        "block_length": spec.holdout_block_length,
        "n_boot": spec.holdout_n_boot,
        "seed": spec.seed,
        "alpha": spec.fdr_q,
        "reject_null": bool(res.p_value < spec.fdr_q),
    }
    return pd.DataFrame([row])


def run(
    paths: dict[str, Path],
    cfg: DataConfig | None = None,
    spec: RegisteredSpec = REGISTERED,
    require_clean_tree: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select, unlock once, test, write. Returns (summary, monthly panel)."""
    cfg = cfg or DataConfig()
    check_not_opened(cfg)
    if require_clean_tree:
        check_clean_tree(cfg.repo_root)
    sel = select(paths, spec)
    log.info("H5 basis %s on %d signal(s): %s", sel.basis, len(sel.names), sel.names)
    cost = cost_panel(pd.read_parquet(paths["costs"]), sel, spec)
    check_costs_complete(cost)
    out_dir = Path(paths["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Everything above reads no returns. The next line writes the unlock log entry.
    returns = load_holdout_returns(Path(paths["returns"]), reason=REASON, data_config=cfg)
    panel = holdout_panel(returns, cost, sel, spec)
    summary = summarise(panel, sel, spec)
    summary.to_csv(out_dir / "h5_holdout.csv", index=False)
    monthly = panel.assign(
        gross_bps=panel["gross"] * BPS, cost_bps=panel["cost"] * BPS, net_bps=panel["net"] * BPS
    )
    monthly.to_csv(out_dir / "h5_holdout_monthly.csv", index=False)
    return summary, panel


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for key, default in DEFAULT_PATHS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=Path, default=default)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary, _ = run({k: getattr(args, k) for k in DEFAULT_PATHS})
    print(summary.T.to_string(header=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
