"""Pools, calibrated rejection rule and power for the v2 pre-registration primary test F1.

Run: uv run python scripts/power_v2.py [--n-paths-cal 20000] [--n-paths-oos 10000]
                                       [--n-paths-power 10000] [--n-boot 10000] [--n-jobs 8]
     uv run python scripts/power_v2.py --legacy-ar1        (rewrite the *_ar1.csv comparison files)
     uv run python scripts/power_v2.py --iid-sensitivity   (size table of the iid draft)

F1 pools the forward signals with an equal-weighted portfolio and tests its mean with the
registered one-sided stationary block bootstrap (mean block 3, 10,000 draws, seed 20261225),
studentised with the Newey-West (HAC) standard error (studentise="hac" in
csa.stats.pooled_mean_bootstrap). It is looked at cumulatively after 12, 24 and 36 balanced months
with target marginal null rejection rates 0.01, 0.02 and 0.02.

The registered rule is the strictest across three nulls
(csa.v2.calibration.calibrate_robust_cutoffs): at each look, the smallest max_count of the
rules calibrated on block resamples, Gaussian AR(1) and AR(1) with t(4) innovations. The
block-resample-only rule is kept in the *_resample.csv files.

Single-null rule (csa.v2.calibration). The bootstrap p-value lives on the grid
(1 + count) / (B + 1), so the rule is written on the integer c = 1 + #{t_boot >= t_obs}:
reject at look k iff c <= max_count[k]. max_count[k] is the largest integer for which the
share of null paths with c <= max_count[k] is at most alpha_k. The block-resample null paths
are resamples of the pool's own demeaned balanced months before 2024 (mean block 3), which keeps
fat tails, volatility clustering and the real autocorrelation. The first draft calibrated on
Gaussian AR(1) noise; those files are
kept as power_v2_cutoffs_ar1.csv, power_v2_size_check_ar1.csv and power_v2_ar1.csv, and the iid
draft as *_iid.csv.

Checks with fresh paths (seed 20261226): the registered rule under three nulls (block resample,
Gaussian AR(1), AR(1) with t(4) innovations). Power uses another seed (20261227): a constant mean
is added to the resampled null paths for each pool Sharpe.

Two pools: the narrow pool (Benjamini-Yekutieli gross survivors with a positive mean and data to
2025-12, 9 signals) and the wide pool (Benjamini-Hochberg survivors, same rules, 36 signals). The
membership comes from results/h2_gross.csv and the signal date coverage of the returns file
(dates only, no return values are read for 2024 or 2025), and is written to
results/v2_pool_narrow.csv and results/v2_pool_wide.csv. Return values come only from
csa.data.load_returns (before 2024). The in-sample means are context only.

Also written: power_v2_net_descriptive.csv, how wide a 95% interval on the net mean of
ShortInterest and VolumeTrend would be after 12, 24 and 36 forward months.

Outputs, all in results/: v2_pool_narrow.csv, v2_pool_wide.csv, power_v2_calibration.csv,
power_v2_cutoffs.csv, power_v2_size_check.csv, power_v2.csv (robust rule, three nulls),
power_v2_*_resample.csv (block-resample-only rule), power_v2_mde.csv,
power_v2_per_signal.csv, power_v2_net_descriptive.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_registered import (
    net_and_gross_wide,
    post_publication_wide,
    read_costs,
    to_long,
    windows_for,
)

from csa.data import load_returns, read_signal_extent
from csa.data.config import REPO_ROOT
from csa.data.holdout import HOLDOUT
from csa.errors import StatsInputError
from csa.stats import block_bootstrap_indices, newey_west_matrix, newey_west_mean
from csa.v2.calibration import (
    CalibratedCutoffs,
    calibrate_robust_cutoffs,
    look_rejects,
    null_counts,
)

log = logging.getLogger("power_v2")

LOOKS = (12, 24, 36)
ALPHAS = (0.01, 0.02, 0.02)
SHARPES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
BLOCK_LENGTH = 3
SEED = 20261225
STUDENTISE = "hac"
PHI_HIGH = 0.3
PERIODS = 12
POWER_TARGET = 0.80
MDE_LEVEL = 0.05
MIN_BALANCED_MONTHS = 120
RESULTS = REPO_ROOT / "results"
RETURNS = REPO_ROOT / "data" / "raw" / "PredictorPortsFull.parquet"
FAMILY = RESULTS / "family.csv"
GROSS = RESULTS / "h2_gross.csv"
POOLS = ("narrow", "wide")
SEED_OOS = SEED + 1
SEED_POWER = SEED + 2
SIZE_NULLS = ("block_resample", "ar1_normal", "ar1_t4")
COSTS = REPO_ROOT / "data" / "interim" / "costs_monthly.parquet"
NET_SIGNALS = ("ShortInterest", "VolumeTrend")
Z_95 = float(sps.norm.ppf(0.975))
FloatArray = NDArray[np.float64]
Row = dict[str, Any]
IntArray = NDArray[np.int64]


# ---------------------------------------------------------------------------------------------
# Pool membership (dates only)
# ---------------------------------------------------------------------------------------------


def select_pool(gross: pd.DataFrame, extent: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Candidates are signals with gross[flag] True and a positive mean, kept if data reach the end.

    gross is results/h2_gross.csv (signalname, mean, reject_by, reject_bh). extent is the output
    of read_signal_extent (dates and counts only). flag is "reject_by" or "reject_bh". A signal
    is kept when it has a return in every one of the sealed months (2024-01 to 2025-12, a count
    of 24), which means its data run to 2025-12. Output columns: signalname, in_by_pool,
    last_month, included, reason. Raises StatsInputError if a candidate is not in the extent.
    """
    need = {"signalname", "mean", "reject_by", "reject_bh"}
    if need - set(gross.columns):
        raise StatsInputError(f"gross table is missing columns {sorted(need - set(gross.columns))}")
    full = (HOLDOUT.last_month - HOLDOUT.first_month).n + 1
    cand = gross.loc[gross[flag].astype(bool) & (gross["mean"] > 0)]
    info = extent.set_index("signal")
    rows = []
    for _, r in cand.iterrows():
        name = str(r["signalname"])
        if name not in info.index:
            raise StatsInputError(f"{name} is not in the returns file extent")
        e = info.loc[name]
        held = int(str(e["n_holdout_months"]))
        pre_last = str(pd.Period(str(e["last_month_pre_holdout"])[:7], "M"))
        keep = held == full
        if keep:
            last, why = str(HOLDOUT.last_month), f"data run to {HOLDOUT.last_month}"
        elif held == 0:
            last, why = pre_last, f"data end {pre_last}, before {HOLDOUT.last_month}"
        else:
            last = pre_last
            why = f"only {held} of {full} months in {HOLDOUT.first_month} to {HOLDOUT.last_month}"
        rows.append(
            {
                "signalname": name,
                "in_by_pool": bool(r["reject_by"]),
                "last_month": last,
                "included": keep,
                "reason": why,
            }
        )
    return pd.DataFrame(rows)


def build_pool_files(out_dir: Path, gross_path: Path = GROSS, ports: Path = RETURNS) -> None:
    """Write v2_pool_narrow.csv (BY survivors) and v2_pool_wide.csv (BH survivors)."""
    gross = pd.read_csv(gross_path)
    extent = read_signal_extent(ports)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pool, flag in (("narrow", "reject_by"), ("wide", "reject_bh")):
        table = select_pool(gross, extent, flag)
        table.to_csv(out_dir / f"v2_pool_{pool}.csv", index=False)
        log.info("pool %s: %d candidates, %d kept", pool, len(table), int(table["included"].sum()))


def read_pool(path: Path) -> list[str]:
    """Included signals of a pool file."""
    table = pd.read_csv(path)
    need = {"signalname", "in_by_pool", "last_month", "included", "reason"}
    if need - set(table.columns):
        raise StatsInputError(f"{path} is missing columns {sorted(need - set(table.columns))}")
    names = table.loc[table["included"].astype(bool), "signalname"].astype(str).tolist()
    if len(names) < 2:
        raise StatsInputError(f"{path} has fewer than 2 included signals")
    return names


# ---------------------------------------------------------------------------------------------
# Calibration of the noise
# ---------------------------------------------------------------------------------------------


def _pool_row(series: pd.Series, kind: str) -> dict[str, float | str]:
    """Volatility, lag-1 autocorrelation and mean of one pool series (month-end Period index)."""
    s = series.dropna()
    if len(s) < 24:
        raise StatsInputError(f"{kind}: need at least 24 months, got {len(s)}")
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    vol = float(s.std(ddof=1))
    return {
        "kind": kind,
        "n_months": float(len(s)),
        "first_month": str(s.index.min()),
        "monthly_vol": vol,
        "lag1_autocorr": float(s.reindex(full).autocorr(lag=1)),
        "in_sample_monthly_mean": float(s.mean()),
        "in_sample_annual_sharpe": float(s.mean() / vol * math.sqrt(PERIODS)),
    }


def calibrate(wide: pd.DataFrame) -> tuple[pd.DataFrame, float, list[dict[str, float | str]]]:
    """Noise parameters from a months-by-signals panel of post-publication returns (decimals).

    Returns (per-signal table, mean pairwise correlation, pool rows). The pool rows are for two
    rules: "pool_balanced", the equal-weighted mean over months where every signal is observed,
    and "pool_available", the mean of whichever signals are observed each month. Each row has
    n_months, first_month, monthly_vol, lag1_autocorr, in-sample mean (context only), and
    mean_signal_vol (average per-signal volatility over the months that rule uses, for the
    per-signal Sharpe conversion). The available row also has mean_signals_per_month.
    Raises StatsInputError if the panel is too short, has a flat column or two signals overlap in
    fewer than 12 months.
    """
    complete = wide.dropna()
    if wide.shape[1] < 2 or len(complete) < 24:
        raise StatsInputError("need at least 2 signals and 24 months where all are observed")
    vol = wide.std(ddof=1)
    if (vol <= 0).any() or vol.isna().any():
        raise StatsInputError("a signal has zero or undefined volatility")
    corr = wide.corr(min_periods=12).to_numpy()
    if np.isnan(corr).any():
        raise StatsInputError("two signals overlap in fewer than 12 months")
    k = len(corr)
    mean_corr = float((corr.sum() - k) / (k * (k - 1)))
    per_signal = pd.DataFrame(
        {
            "signal": list(wide.columns),
            "n_months": wide.count().to_numpy(),
            "monthly_vol": vol.to_numpy(),
            "in_sample_monthly_mean": wide.mean().to_numpy(),
            "in_sample_annual_sharpe": (wide.mean() / vol * math.sqrt(PERIODS)).to_numpy(),
        }
    )
    bal = _pool_row(complete.mean(axis=1), "pool_balanced")
    bal["mean_signal_vol"] = float(complete.std(ddof=1).mean())
    bal["mean_signals_per_month"] = float(k)
    avail_series = wide.mean(axis=1).where(wide.notna().any(axis=1))
    avail = _pool_row(avail_series, "pool_available")
    avail["mean_signal_vol"] = float(vol.mean())
    avail["mean_signals_per_month"] = float(wide.notna().sum(axis=1).mean())
    return per_signal, mean_corr, [bal, avail]


def choose_rule(rows: Sequence[dict[str, float | str]]) -> str:
    """Rule used for the simulation: balanced if it has at least 120 months, else available.

    The forward pool is balanced by construction (every signal is observed in every forward
    month, and F1 counts a month only then), so balanced months have the right composition. The
    available average mixes months with one signal and months with all of them, so its
    volatility and autocorrelation describe a portfolio that changes over time. The 120-month
    floor is about ten years, enough to estimate a volatility to about 6% and an autocorrelation
    to about 0.09.
    """
    by_kind = {str(r["kind"]): r for r in rows}
    if float(by_kind["pool_balanced"]["n_months"]) >= MIN_BALANCED_MONTHS:
        return "pool_balanced"
    return "pool_available"


def load_wide(names: Sequence[str]) -> pd.DataFrame:
    """Post-publication panel of the named signals, before 2024 only (locked loader)."""
    family = pd.read_csv(FAMILY)
    meta = family.loc[family["signalname"].isin(names)].reset_index(drop=True)
    if len(meta) != len(set(names)):
        raise StatsInputError("family.csv is missing some of the pool signals")
    listed = list(names)
    long = to_long(load_returns(RETURNS), listed)
    return post_publication_wide(long, windows_for(listed, meta))


# ---------------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------------


def simulate_pool(
    rng: np.random.Generator, n_months: int, monthly_vol: float, phi: float, monthly_mean: float
) -> FloatArray:
    """One AR(1) path with stationary start. monthly_vol is the marginal volatility (decimal)."""
    if monthly_vol <= 0.0 or not -1.0 < phi < 1.0:
        raise StatsInputError(f"bad monthly_vol {monthly_vol} or phi {phi}")
    shocks = rng.standard_normal(n_months) * monthly_vol * math.sqrt(1.0 - phi * phi)
    x = np.empty(n_months)
    x[0] = rng.standard_normal() * monthly_vol
    for t in range(1, n_months):
        x[t] = phi * x[t - 1] + shocks[t]
    return x + monthly_mean


def _null_se(rows: FloatArray, studentise: str) -> FloatArray:
    """Standard error of the mean of each row of a (B, n) array, iid or Newey-West."""
    if studentise == "hac":
        return newey_west_matrix(rows.T)[1]
    if studentise != "iid":
        raise StatsInputError(f"studentise must be 'iid' or 'hac', got {studentise!r}")
    sd = rows.std(axis=1, ddof=1)
    if np.any(sd <= 0.0):
        raise StatsInputError("returns have zero variance, the t-statistic is undefined")
    out: FloatArray = sd / math.sqrt(rows.shape[1])
    return out


def bootstrap_null_t(
    x: FloatArray,
    n_boot: int,
    rng: np.random.Generator,
    block_length: int = BLOCK_LENGTH,
    studentise: str = STUDENTISE,
) -> tuple[float, FloatArray]:
    """Standard error of the mean of x and the bootstrap null t-statistics.

    The null series is x re-centred to mean zero, resampled with the stationary block bootstrap
    and studentised in each replication with the same standard error as the data (iid, or
    Newey-West), exactly as in csa.stats.pooled_mean_bootstrap (same indices for the same rng).
    The null and the standard error do not depend on the mean of x, so one draw serves every
    shift of the mean: t_obs = (mean + shift) / se.
    """
    n = x.size
    se = float(_null_se(x[None, :], studentise)[0])
    idx = block_bootstrap_indices(n, n_boot, block_length, rng, "stationary")
    centred = (x - x.mean())[idx]
    t_boot: FloatArray = centred.mean(axis=1) / _null_se(centred, studentise)
    return se, t_boot


def simulate_pvalues(
    sharpes: Sequence[float],
    monthly_vol: float,
    phi: float,
    n_paths: int,
    n_boot: int,
    seed: int,
    looks: Sequence[int] = LOOKS,
    studentise: str = STUDENTISE,
) -> FloatArray:
    """One-sided bootstrap p-values, array (n_sharpes, n_paths, n_looks).

    Each path is a zero-mean AR(1) noise series of max(looks) months. For a true annual Sharpe
    S the series is shifted by S * vol / sqrt(12), and the p-value at a look uses the first
    `look` months, p = (1 + #{t_boot >= t_obs}) / (n_boot + 1). All Sharpe levels share the
    paths and the bootstrap draws, so p-values fall as Sharpe rises and power is monotone.
    studentise is "hac" (registered for v2) or "iid" (first draft).
    """
    if n_paths < 1 or n_boot < 1 or not looks:
        raise StatsInputError("n_paths, n_boot and looks must be positive")
    rng = np.random.default_rng(seed)
    shifts = np.asarray(sharpes, dtype=float) * monthly_vol / math.sqrt(PERIODS)
    out = np.empty((len(shifts), n_paths, len(looks)))
    for i in range(n_paths):
        noise = simulate_pool(rng, max(looks), monthly_vol, phi, 0.0)
        for j, n in enumerate(looks):
            se, t_boot = bootstrap_null_t(noise[:n], n_boot, rng, studentise=studentise)
            t_obs = (noise[:n].mean() + shifts) / se
            count = (t_boot[:, None] >= t_obs[None, :]).sum(axis=0)
            out[:, i, j] = (1.0 + count) / (n_boot + 1.0)
    return out


def find_cutoffs(p_null: FloatArray, alphas: Sequence[float] = ALPHAS) -> FloatArray:
    """Per-look cutoffs c_k so that the share of null p-values below c_k is at most alpha_k.

    c_k is the (floor(alpha_k * N) + 1)-th smallest null p-value. The count of values strictly
    below it is then at most floor(alpha_k * N), and ties can only make the share smaller.
    """
    n_paths, n_looks = p_null.shape
    if n_looks != len(alphas):
        raise StatsInputError("one alpha per look is needed")
    sorted_p = np.sort(p_null, axis=0)
    pos = [min(math.floor(a * n_paths), n_paths - 1) for a in alphas]
    return np.asarray([sorted_p[pos[k], k] for k in range(n_looks)])


def cutoff_se(
    p_null: FloatArray, alphas: Sequence[float], n_rep: int = 200, seed: int = SEED
) -> FloatArray:
    """Monte Carlo standard error of each cutoff, from resampling the simulated paths."""
    rng = np.random.default_rng(seed)
    n = p_null.shape[0]
    draws = np.empty((n_rep, p_null.shape[1]))
    for r in range(n_rep):
        draws[r] = find_cutoffs(p_null[rng.integers(0, n, size=n)], alphas)
    out: FloatArray = draws.std(axis=0, ddof=1)
    return out


def reject_matrix(p: FloatArray, cutoffs: Sequence[float] | FloatArray) -> NDArray[np.bool_]:
    """Rejection at each look, p < cutoff, shape (n_paths, n_looks)."""
    out: NDArray[np.bool_] = p < np.asarray(cutoffs)
    return out


def _rate(v: float, n: int) -> tuple[float, float]:
    return v, math.sqrt(max(v * (1.0 - v), 0.0) / n)


def rejection_summary(rejects: NDArray[np.bool_], looks: Sequence[int] = LOOKS) -> dict[str, float]:
    """Overall (any look), marginal and first-rejection rates, each with a binomial SE."""
    n = rejects.shape[0]
    any_look = rejects.any(axis=1)
    first = np.where(any_look, rejects.argmax(axis=1), -1)
    out: dict[str, float] = {}

    def put(key: str, v: float) -> None:
        out[key], out[key + "_se"] = _rate(v, n)

    put("reject_any_look", float(any_look.mean()))
    for j, m in enumerate(looks):
        put(f"reject_marginal_{m}m", float(rejects[:, j].mean()))
    for j, m in enumerate(looks):
        put(f"first_reject_{m}m", float((first == j).mean()))
    return out


def analytic_mde(
    n_months: int, pool_vol: float, phi: float, alpha: float = MDE_LEVEL
) -> dict[str, float]:
    """One-sided normal MDE for 80% power at one look, for the pool.

    Monthly-mean MDE = (z_alpha + z_power) * vol / sqrt(n); the annual Sharpe is that over vol
    times sqrt(12), so it does not depend on vol. The AR(1) column inflates the variance of
    the mean by (1 + phi) / (1 - phi), a large-sample approximation.
    """
    z = float(sps.norm.ppf(1.0 - alpha) + sps.norm.ppf(POWER_TARGET))
    iid = z * math.sqrt(PERIODS / n_months)
    inflate = math.sqrt((1.0 + phi) / (1.0 - phi))
    return {
        "months": float(n_months),
        "alpha_one_sided": alpha,
        "power": POWER_TARGET,
        "pool_monthly_vol": pool_vol,
        "mde_monthly_mean_iid": z * pool_vol / math.sqrt(n_months),
        "mde_annual_sharpe_iid": iid,
        "mde_annual_sharpe_ar1": iid * inflate,
    }


def per_signal_sharpe(
    pool_sharpes: Sequence[float], pool_vol: float, mean_vol: float
) -> pd.DataFrame:
    """Per-signal annual Sharpe if every signal has the same Sharpe and the pool has S.

    The pool mean is the average of the signal means, mu_i = s * vol_i / sqrt(12), so
    S = s * mean(vol_i) / pool_vol and s = S * pool_vol / mean(vol_i). The factor is below 1
    when signals are not perfectly correlated: pooling diversifies the noise.
    """
    ratio = pool_vol / mean_vol
    return pd.DataFrame(
        {
            "pool_annual_sharpe": list(pool_sharpes),
            "per_signal_annual_sharpe": [s * ratio for s in pool_sharpes],
        }
    )


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def cutoff_row(
    pool: str,
    rule: str,
    params: dict[str, float | str],
    n_pool: int,
    cal: FloatArray,
    oos: FloatArray,
    args: argparse.Namespace,
    studentise: str = STUDENTISE,
) -> dict[str, float | str | int]:
    """One cutoffs row: cutoffs, their MC error, realised rates and size (in and out of sample)."""
    cut = find_cutoffs(cal)
    se = cutoff_se(cal, ALPHAS)
    in_sample = rejection_summary(reject_matrix(cal, cut))
    out_sample = rejection_summary(reject_matrix(oos, cut))
    naive = rejection_summary(reject_matrix(oos, ALPHAS))
    row: dict[str, float | str | int] = {
        "pool": pool,
        "studentise": studentise,
        "n_signals": n_pool,
        "calibration_rule": rule,
        "pool_monthly_vol": float(params["monthly_vol"]),
        "pool_lag1_autocorr": float(params["lag1_autocorr"]),
    }
    for k, m in enumerate(LOOKS):
        row[f"alpha_{m}m"] = ALPHAS[k]
        row[f"cutoff_{m}m"] = float(cut[k])
        row[f"cutoff_{m}m_se"] = float(se[k])
        row[f"marginal_rate_cal_{m}m"] = in_sample[f"reject_marginal_{m}m"]
        row[f"marginal_rate_cal_{m}m_se"] = in_sample[f"reject_marginal_{m}m_se"]
        row[f"marginal_rate_oos_{m}m"] = out_sample[f"reject_marginal_{m}m"]
        row[f"marginal_rate_oos_{m}m_se"] = out_sample[f"reject_marginal_{m}m_se"]
    row["size_cal"] = in_sample["reject_any_look"]
    row["size_cal_se"] = in_sample["reject_any_look_se"]
    row["size_oos"] = out_sample["reject_any_look"]
    row["size_oos_se"] = out_sample["reject_any_look_se"]
    row["size_uncalibrated_oos"] = naive["reject_any_look"]
    row["size_uncalibrated_oos_se"] = naive["reject_any_look_se"]
    row["n_paths_cal"] = cal.shape[0]
    row["n_paths_oos"] = oos.shape[0]
    row["n_boot"] = args.n_boot
    row["block_length"] = BLOCK_LENGTH
    row["seed_cal"] = SEED
    row["seed_oos"] = SEED + 1
    return row


def size_check_rows(
    pool: str,
    cut: FloatArray,
    scenarios: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    studentise: str = STUDENTISE,
) -> list[dict[str, float | str | int]]:
    """Size of the fixed cutoffs when the true noise differs from the calibrated one."""
    rows = []
    for k, (name, (vol, phi)) in enumerate(scenarios.items()):
        p = simulate_pvalues(
            [0.0], vol, phi, args.n_paths_sens, args.n_boot, SEED + 2 + k, studentise=studentise
        )[0]
        s = rejection_summary(reject_matrix(p, cut))
        rows.append(
            {
                "pool": pool,
                "studentise": studentise,
                "scenario": name,
                "true_monthly_vol": vol,
                "true_lag1_autocorr": phi,
                "size": s["reject_any_look"],
                "size_se": s["reject_any_look_se"],
                "marginal_12m": s["reject_marginal_12m"],
                "marginal_24m": s["reject_marginal_24m"],
                "marginal_36m": s["reject_marginal_36m"],
                "n_paths": args.n_paths_sens,
                "n_boot": args.n_boot,
                "seed": SEED + 2 + k,
            }
        )
    return rows


def size_scenarios(
    pool_rows: Sequence[dict[str, float | str]], rule: str
) -> dict[str, tuple[float, float]]:
    """(volatility, lag-1 autocorrelation) of the true noise in each size-check scenario.

    The estimated autocorrelation is wrong by about 1 / sqrt(n_months) (its standard error for
    white noise), so it is moved by plus and minus one standard error; the other pooling rule
    gives a second plausible noise; phi = PHI_HIGH (0.3) is a clearly stronger positive
    autocorrelation than either pool shows, to see how far the size can drift.
    """
    params = next(r for r in pool_rows if r["kind"] == rule)
    other = next(r for r in pool_rows if r["kind"] != rule)
    vol, phi = float(params["monthly_vol"]), float(params["lag1_autocorr"])
    se_phi = 1.0 / math.sqrt(float(params["n_months"]))
    return {
        "other_rule_noise": (float(other["monthly_vol"]), float(other["lag1_autocorr"])),
        "phi_plus_1se": (vol, min(phi + se_phi, 0.95)),
        "phi_minus_1se": (vol, max(phi - se_phi, -0.95)),
        "phi_plus_0.3": (vol, PHI_HIGH),
    }


def run_iid_sensitivity(out: Path, args: argparse.Namespace) -> pd.DataFrame:
    """Size of the iid-draft cutoffs (power_v2_cutoffs_iid.csv) under the same scenarios.

    Same scenarios, seeds and numbers of paths as the HAC table, so the two are comparable.
    """
    cuts = pd.read_csv(out / "power_v2_cutoffs_iid.csv").set_index("pool")
    rows: list[Row] = []
    for pool in POOLS:
        names = read_pool(out / f"v2_pool_{pool}.csv")
        pool_rows = calibrate(load_wide(names))[2]
        rule = choose_rule(pool_rows)
        cut = np.asarray([cuts.loc[pool, f"cutoff_{m}m"] for m in LOOKS], dtype=float)
        rows += size_check_rows(pool, cut, size_scenarios(pool_rows, rule), args, "iid")
    return pd.DataFrame(rows)


class PoolContext:
    """Everything one pool needs: names, noise parameters, the chosen rule and the noise series."""

    def __init__(self, pool: str, out: Path) -> None:
        self.pool = pool
        self.names = read_pool(out / f"v2_pool_{pool}.csv")
        wide = load_wide(self.names)
        self.per_signal, self.mean_corr, self.pool_rows = calibrate(wide)
        self.rule = choose_rule(self.pool_rows)
        self.params = next(r for r in self.pool_rows if r["kind"] == self.rule)
        self.vol = float(self.params["monthly_vol"])
        self.phi = float(self.params["lag1_autocorr"])
        self.series = pool_series(wide, self.rule)

    def calibration_rows(self) -> list[Row]:
        rows: list[Row] = [
            {"pool": self.pool, "kind": "signal", **{str(k): v for k, v in r.items()}}
            for r in self.per_signal.to_dict("records")
        ]
        for r in self.pool_rows:
            rows.append(
                {
                    "pool": self.pool,
                    "signal": "POOL",
                    **r,
                    "mean_pairwise_corr": self.mean_corr,
                    "used_for_simulation": r["kind"] == self.rule,
                }
            )
        return rows

    def mde_and_ratio(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        mde = pd.DataFrame(
            [{"pool": self.pool, **analytic_mde(n, self.vol, self.phi)} for n in LOOKS]
        )
        ratio = per_signal_sharpe(SHARPES, self.vol, float(self.params["mean_signal_vol"]))
        ratio.insert(0, "pool", self.pool)
        ratio["pool_monthly_vol"] = self.vol
        ratio["mean_signal_vol"] = float(self.params["mean_signal_vol"])
        return mde, ratio


def pool_series(wide: pd.DataFrame, rule: str) -> FloatArray:
    """The pool's monthly returns the null is built from: balanced months, or availability mean."""
    if rule == "pool_balanced":
        return wide.dropna().mean(axis=1).to_numpy(dtype=float)
    avail = wide.mean(axis=1).where(wide.notna().any(axis=1)).dropna()
    return avail.to_numpy(dtype=float)


def run_pool_ar1(
    pool: str, out: Path, args: argparse.Namespace
) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """Legacy Gaussian AR(1) calibration (cutoffs, size check, power), for the *_ar1 files."""
    ctx = PoolContext(pool, out)
    log.info("pool %s (ar1): rule %s, vol %.5f, phi %.4f", pool, ctx.rule, ctx.vol, ctx.phi)
    cal = simulate_pvalues([0.0], ctx.vol, ctx.phi, args.n_paths_cal, args.n_boot, SEED)[0]
    pw = simulate_pvalues(SHARPES, ctx.vol, ctx.phi, args.n_paths_ar1_power, args.n_boot, SEED + 1)
    cut_row = cutoff_row(pool, ctx.rule, ctx.params, len(ctx.names), cal, pw[0], args)
    cut = np.asarray([cut_row[f"cutoff_{m}m"] for m in LOOKS], dtype=float)
    check = size_check_rows(pool, cut, size_scenarios(ctx.pool_rows, ctx.rule), args)
    ratio = per_signal_sharpe(SHARPES, ctx.vol, float(ctx.params["mean_signal_vol"]))
    power: list[Row] = []
    for s_i, sharpe in enumerate(SHARPES):
        summ = rejection_summary(reject_matrix(pw[s_i], cut))
        power.append(
            {
                "pool": pool,
                "studentise": STUDENTISE,
                "annual_sharpe": sharpe,
                "per_signal_annual_sharpe": float(ratio["per_signal_annual_sharpe"].iloc[s_i]),
                "n_paths": args.n_paths_ar1_power,
                **summ,
                "n_boot": args.n_boot,
                "cutoff_12m": cut[0],
                "cutoff_24m": cut[1],
                "cutoff_36m": cut[2],
                "pool_monthly_vol": ctx.vol,
                "pool_lag1_autocorr": ctx.phi,
                "seed": SEED + 1,
            }
        )
    return [], [cut_row], check, power


def _excess_kurtosis(x: FloatArray) -> float:
    c = x - x.mean()
    return float((c**4).mean() / (c**2).mean() ** 2 - 3.0)


def _se(v: float, n: int) -> float:
    return math.sqrt(max(v * (1.0 - v), 0.0) / n)


def rule_rates(counts: IntArray, rule: CalibratedCutoffs) -> dict[str, float]:
    """Marginal, any-look and first-rejection rates of the registered rule on (n_paths, n_looks)."""
    thr = np.asarray(rule.max_count)
    rej = counts <= thr
    # the vectorised rule must be look_rejects; spot check the first path in every call
    assert all(look_rejects(int(counts[0, k]), k, rule) == bool(rej[0, k]) for k in range(len(thr)))
    return rejection_summary(rej, rule.looks)


def _cutoff_rows(
    pool: str,
    ctx: PoolContext,
    rule: CalibratedCutoffs,
    args: argparse.Namespace,
    robust: bool,
) -> list[Row]:
    """One row per look: the registered rule, with per-null detail when it is the robust rule."""
    rows: list[Row] = []
    for k, m in enumerate(LOOKS):
        a, anyl = rule.achieved_marginal[k], rule.achieved_any_look
        row: Row = {
            "pool": pool,
            "look_months": m,
            "alpha": ALPHAS[k],
            "max_count": rule.max_count[k],
            "equivalent_p": rule.max_count[k] / (args.n_boot + 1),
        }
        if robust:
            own = {d.null: d.max_count[k] for d in rule.per_null}
            for name, v in own.items():
                row[f"max_count_{name}"] = v
            row["binding_null"] = "+".join(n for n, v in own.items() if v == rule.max_count[k])
            for d in rule.per_null:
                row[f"achieved_marginal_{d.null}"] = d.robust_achieved_marginal[k]
                row[f"achieved_any_look_{d.null}"] = d.robust_achieved_any_look
        row.update(
            {
                "achieved_marginal": a,
                "achieved_marginal_se": _se(a, rule.n_paths),
                "achieved_any_look": anyl,
                "achieved_any_look_se": _se(anyl, rule.n_paths),
                "null": rule.null,
                "seed": SEED,
                "n_paths": rule.n_paths,
                "n_boot": args.n_boot,
                "block_length": BLOCK_LENGTH,
                "n_signals": len(ctx.names),
                "noise_months": ctx.series.size,
                "calibration_rule": ctx.rule,
                "pool_monthly_vol": ctx.vol,
                "pool_lag1_autocorr": ctx.phi,
                "pool_excess_kurtosis": _excess_kurtosis(ctx.series),
            }
        )
        rows.append(row)
    return rows


def _size_row(
    pool: str, null: str, rates: dict[str, float], rule: CalibratedCutoffs, args: argparse.Namespace
) -> Row:
    return {
        "pool": pool,
        "null": null,
        "size_any_look": rates["reject_any_look"],
        "size_any_look_se": rates["reject_any_look_se"],
        **{f"marginal_{m}m": rates[f"reject_marginal_{m}m"] for m in LOOKS},
        **{f"marginal_{m}m_se": rates[f"reject_marginal_{m}m_se"] for m in LOOKS},
        **{f"max_count_{m}m": rule.max_count[k] for k, m in enumerate(LOOKS)},
        "n_paths": args.n_paths_oos,
        "n_boot": args.n_boot,
        "seed": SEED_OOS,
    }


def _power_row(
    pool: str,
    null: str,
    sharpe: float,
    per_signal: float,
    rates: dict[str, float],
    rule: CalibratedCutoffs,
    ctx: PoolContext,
    args: argparse.Namespace,
) -> Row:
    return {
        "pool": pool,
        "null": null,
        "annual_sharpe": sharpe,
        "per_signal_annual_sharpe": per_signal,
        "n_paths": args.n_paths_power,
        **rates,
        "n_boot": args.n_boot,
        **{f"max_count_{m}m": rule.max_count[k] for k, m in enumerate(LOOKS)},
        "pool_monthly_vol": ctx.vol,
        "seed": SEED_POWER,
    }


def run_pool_v2(pool: str, out: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Robust (registered) and block-resample-only calibration, size, power, MDE, Sharpe table.

    The robust rule takes, at each look, the smallest max_count over the three nulls. The
    block-resample-only rule (the earlier choice) is kept for comparison. Both are evaluated on
    the same fresh paths.
    """
    ctx = PoolContext(pool, out)
    x = ctx.series
    log.info(
        "pool %s: %d signals, %d noise months, vol %.5f, phi %.4f",
        pool,
        len(ctx.names),
        x.size,
        ctx.vol,
        ctx.phi,
    )
    common = {
        "looks": LOOKS,
        "n_boot": args.n_boot,
        "block_length": BLOCK_LENGTH,
        "n_jobs": args.n_jobs,
    }

    t0 = time.perf_counter()
    robust = calibrate_robust_cutoffs(
        x, alphas=ALPHAS, n_paths=args.n_paths_cal, seed=SEED, nulls=SIZE_NULLS, **common
    )
    block = next(d for d in robust.per_null if d.null == "block_resample")
    resample = dataclasses.replace(
        robust,
        max_count=block.max_count,
        null="block_resample",
        achieved_marginal=block.own_achieved_marginal,
        achieved_any_look=block.own_achieved_any_look,
        per_null=(),
    )
    log.info(
        "pool %s calibration %.0fs, robust max_count %s",
        pool,
        time.perf_counter() - t0,
        robust.max_count,
    )

    size_rob: list[Row] = []
    size_res: list[Row] = []
    for null in SIZE_NULLS:
        t0 = time.perf_counter()
        c = null_counts(x, n_paths=args.n_paths_oos, seed=SEED_OOS, null=null, **common)[0]
        r_rob, r_res = rule_rates(c, robust), rule_rates(c, resample)
        log.info(
            "pool %s size under %s: robust %.4f, resample-only %.4f (%.0fs)",
            pool,
            null,
            r_rob["reject_any_look"],
            r_res["reject_any_look"],
            time.perf_counter() - t0,
        )
        size_rob.append(_size_row(pool, null, r_rob, robust, args))
        size_res.append(_size_row(pool, null, r_res, resample, args))

    mde, ratio = ctx.mde_and_ratio()
    power_rob: list[Row] = []
    power_res: list[Row] = []
    for null in SIZE_NULLS:
        t0 = time.perf_counter()
        pw = null_counts(
            x, n_paths=args.n_paths_power, seed=SEED_POWER, null=null, sharpes=SHARPES, **common
        )
        log.info("pool %s power under %s %.0fs", pool, null, time.perf_counter() - t0)
        for s_i, sharpe in enumerate(SHARPES):
            ps = float(ratio["per_signal_annual_sharpe"].iloc[s_i])
            power_rob.append(
                _power_row(pool, null, sharpe, ps, rule_rates(pw[s_i], robust), robust, ctx, args)
            )
            if null == "block_resample":
                power_res.append(
                    _power_row(
                        pool, null, sharpe, ps, rule_rates(pw[s_i], resample), resample, ctx, args
                    )
                )
    return {
        "calibration": ctx.calibration_rows(),
        "cutoffs": _cutoff_rows(pool, ctx, robust, args, True),
        "cutoffs_resample": _cutoff_rows(pool, ctx, resample, args, False),
        "size": size_rob,
        "size_resample": size_res,
        "power": power_rob,
        "power_resample": power_res,
        "mde": mde,
        "ratio": ratio,
    }


def net_descriptive(
    costs_path: Path = COSTS, family_path: Path = FAMILY, looks: Sequence[int] = LOOKS
) -> pd.DataFrame:
    """Half-width of a 95% interval on the net mean after 12, 24 and 36 forward months, in bps.

    Uses each signal's v1 post-publication net series (gross minus the v1 cost, months before
    2024 with a cost). The Newey-West standard error of that series is scaled to n forward
    months, se_n = se * sqrt(n_v1 / n), which assumes the forward net series is as noisy as v1.
    Half-widths use the normal 1.96 and the Student t with n - 1 degrees of freedom (the F2/F3
    reference). Only a rough guide to how informative a descriptive report can be.
    """
    wide = load_wide(list(NET_SIGNALS))
    net, _, _, _ = net_and_gross_wide(wide, read_costs(costs_path))
    rows: list[Row] = []
    for name in NET_SIGNALS:
        series = net[name].dropna()
        nw = newey_west_mean(series.to_numpy(), PERIODS)
        for n in looks:
            se_n = nw.se * math.sqrt(nw.n / n) * 1e4
            t_crit = float(sps.t.ppf(0.975, n - 1))
            rows.append(
                {
                    "signal": name,
                    "forward_months": n,
                    "v1_net_months": nw.n,
                    "v1_net_mean_bps": nw.mean * 1e4,
                    "v1_nw_se_bps": nw.se * 1e4,
                    "v1_nw_lags": nw.lags,
                    "scaled_se_bps": se_n,
                    "ci_halfwidth_bps_normal": Z_95 * se_n,
                    "ci_halfwidth_bps_t": t_crit * se_n,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-paths-cal", type=int, default=20_000)
    ap.add_argument("--n-paths-oos", type=int, default=10_000)
    ap.add_argument("--n-paths-power", type=int, default=10_000)
    ap.add_argument("--n-paths-sens", type=int, default=3_000)
    ap.add_argument("--n-paths-ar1-power", type=int, default=10_000)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    ap.add_argument(
        "--iid-sensitivity",
        action="store_true",
        help="only write power_v2_size_check_iid.csv from the iid cutoffs file",
    )
    ap.add_argument(
        "--legacy-ar1",
        action="store_true",
        help="only write the Gaussian AR(1) comparison files power_v2_*_ar1.csv",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out_dir)
    if args.iid_sensitivity:
        table = run_iid_sensitivity(out, args)
        table.to_csv(out / "power_v2_size_check_iid.csv", index=False)
        print(table.round(4).to_string(index=False))
        return 0
    if args.legacy_ar1:
        ar1 = [run_pool_ar1(p, out, args) for p in POOLS]
        pd.DataFrame([r for part in ar1 for r in part[1]]).to_csv(
            out / "power_v2_cutoffs_ar1.csv", index=False
        )
        pd.DataFrame([r for part in ar1 for r in part[2]]).to_csv(
            out / "power_v2_size_check_ar1.csv", index=False
        )
        pd.DataFrame([r for part in ar1 for r in part[3]]).to_csv(
            out / "power_v2_ar1.csv", index=False
        )
        return 0
    build_pool_files(out)

    start = time.perf_counter()
    parts = [run_pool_v2(p, out, args) for p in POOLS]

    def stack(key: str) -> pd.DataFrame:
        return pd.DataFrame([r for part in parts for r in part[key]])

    stack("calibration").to_csv(out / "power_v2_calibration.csv", index=False)
    cutoffs, size, power = stack("cutoffs"), stack("size"), stack("power")
    cutoffs.to_csv(out / "power_v2_cutoffs.csv", index=False)
    size.to_csv(out / "power_v2_size_check.csv", index=False)
    power.to_csv(out / "power_v2.csv", index=False)
    stack("cutoffs_resample").to_csv(out / "power_v2_cutoffs_resample.csv", index=False)
    stack("size_resample").to_csv(out / "power_v2_size_check_resample.csv", index=False)
    stack("power_resample").to_csv(out / "power_v2_resample.csv", index=False)
    pd.concat([part["mde"] for part in parts]).to_csv(out / "power_v2_mde.csv", index=False)
    pd.concat([part["ratio"] for part in parts]).to_csv(
        out / "power_v2_per_signal.csv", index=False
    )
    net = net_descriptive()
    net.to_csv(out / "power_v2_net_descriptive.csv", index=False)
    print(cutoffs.round(4).to_string(index=False))
    print(size.round(4).to_string(index=False))
    print(power.round(4).to_string(index=False))
    print(net.round(2).to_string(index=False))
    print(f"total {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
