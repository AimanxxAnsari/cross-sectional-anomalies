"""Power analysis for the v2 pre-registration primary test F1, on simulated data.

Run: uv run python scripts/power_v2.py [--n-paths 10000] [--n-boot 999]

F1 is the equal-weighted pool of 9 gross signals tested with a one-sided stationary block
bootstrap (mean block 3), looked at cumulatively after 12, 24 and 36 months with alpha spent
0.01, 0.02 and 0.02. Rejection at any look counts.

Only noise is taken from data: each signal's volatility, the correlation matrix and the pool's
volatility and lag-1 autocorrelation, all from post-publication months before 2024 read through
the locked loader. The in-sample means are written for context and never used as the effect.
The simulated pool is a single AR(1) series with the calibrated volatility and coefficient.

Inside the simulation the bootstrap uses fewer replications than the final run (default 999
instead of 10,000), so the smallest possible p-value is 0.001, still below the smallest alpha.
Every Sharpe level reuses the same seed, so the noise paths are shared and power is monotone.

Outputs: results/power_v2_calibration.csv, power_v2.csv, power_v2_mde.csv,
power_v2_per_signal.csv.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_registered import post_publication_wide, to_long, windows_for

from csa.data import load_returns
from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.stats import block_bootstrap_indices

log = logging.getLogger("power_v2")

SIGNALS = (
    "DivYieldST",
    "AnnouncementReturn",
    "AnalystRevision",
    "VolumeTrend",
    "ShortInterest",
    "STreversal",
    "EarningsSurprise",
    "ExchSwitch",
    "Tax",
)
LOOKS = (12, 24, 36)
ALPHAS = (0.01, 0.02, 0.02)
SHARPES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
BLOCK_LENGTH = 3
SEED = 20261225
PERIODS = 12
POWER_TARGET = 0.80
MDE_LEVEL = 0.05
RESULTS = REPO_ROOT / "results"
RETURNS = REPO_ROOT / "data" / "raw" / "PredictorPortsFull.parquet"
FAMILY = RESULTS / "family.csv"


def calibrate(wide: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    """Noise parameters from a months-by-signals panel of post-publication returns (decimals).

    Returns per-signal rows (volatility, in-sample mean, months), the correlation matrix on
    pairwise-overlapping months, and the pool: the equal-weighted mean over months where all
    signals are observed, with its monthly volatility and lag-1 autocorrelation. Means are
    context only. Raises StatsInputError if the panel is too short or has a flat column.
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
    pool = complete.mean(axis=1)
    phi = float(pool.autocorr(lag=1))
    per_signal = pd.DataFrame(
        {
            "signal": list(wide.columns),
            "n_months": wide.count().to_numpy(),
            "monthly_vol": vol.to_numpy(),
            "in_sample_monthly_mean": wide.mean().to_numpy(),
            "in_sample_annual_sharpe": (wide.mean() / vol * math.sqrt(PERIODS)).to_numpy(),
        }
    )
    pool_params = {
        "n_months": float(len(pool)),
        "monthly_vol": float(pool.std(ddof=1)),
        "lag1_autocorr": phi,
        "in_sample_monthly_mean": float(pool.mean()),
        "in_sample_annual_sharpe": float(pool.mean() / pool.std(ddof=1) * math.sqrt(PERIODS)),
        "mean_pairwise_corr": float((corr.sum() - len(corr)) / (len(corr) * (len(corr) - 1))),
        "mean_signal_vol": float(vol.mean()),
    }
    return per_signal, corr, pool_params


def simulate_pool(
    rng: np.random.Generator, n_months: int, monthly_vol: float, phi: float, monthly_mean: float
) -> np.ndarray:
    """One AR(1) path with stationary start. monthly_vol is the marginal volatility (decimal)."""
    if monthly_vol <= 0.0 or not -1.0 < phi < 1.0:
        raise StatsInputError(f"bad monthly_vol {monthly_vol} or phi {phi}")
    shocks = rng.standard_normal(n_months) * monthly_vol * math.sqrt(1.0 - phi * phi)
    x = np.empty(n_months)
    x[0] = rng.standard_normal() * monthly_vol
    for t in range(1, n_months):
        x[t] = phi * x[t - 1] + shocks[t]
    return x + monthly_mean


def bootstrap_p_greater(
    x: np.ndarray, n_boot: int, rng: np.random.Generator, block_length: int = BLOCK_LENGTH
) -> float:
    """One-sided stationary block bootstrap p-value of mean > 0, any n of at least 2.

    Same method as csa.stats.pooled_mean_bootstrap (re-centre, studentise by the iid standard
    error in the data and in each replication, p = (1 + count) / (B + 1)). It is repeated here
    because that function refuses fewer than 20 observations and the first v2 look has 12. A
    test checks that the two agree for n of 20 or more. v2 must either relax that limit in the
    registered code or register this function.
    """
    n = x.size
    sd = float(x.std(ddof=1))
    if sd <= 0.0:
        raise StatsInputError("returns have zero variance, the t-statistic is undefined")
    t_obs = float(x.mean()) / (sd / math.sqrt(n))
    idx = block_bootstrap_indices(n, n_boot, block_length, rng, "stationary")
    centred = (x - x.mean())[idx]
    sd_b = centred.std(axis=1, ddof=1)
    if np.any(sd_b <= 0.0):
        raise StatsInputError("a bootstrap replication had zero variance")
    t_boot = centred.mean(axis=1) / (sd_b / math.sqrt(n))
    return (1.0 + float((t_boot >= t_obs).sum())) / (n_boot + 1.0)


def cumulative_rule_pvalues(
    x: np.ndarray, looks: Sequence[int], n_boot: int, rng: np.random.Generator
) -> list[float]:
    """One-sided bootstrap p-value on the first `look` months, for each look."""
    return [bootstrap_p_greater(x[:n], n_boot, rng) for n in looks]


def simulate_rule(
    annual_sharpe: float,
    monthly_vol: float,
    phi: float,
    n_paths: int,
    n_boot: int,
    seed: int = SEED,
    looks: Sequence[int] = LOOKS,
    alphas: Sequence[float] = ALPHAS,
) -> dict[str, float]:
    """Rejection rates of the cumulative multi-look rule at one true annual Sharpe.

    Inputs: pool Sharpe (annualised), marginal monthly volatility (decimal), AR(1) phi, number
    of paths, bootstrap replications, seed. Output: overall rejection rate (any look), the
    marginal rate at each look, the share first rejected at each look, binomial MC standard
    errors. At Sharpe 0 the overall rate is the realised size.
    """
    if len(looks) != len(alphas) or n_paths < 1:
        raise StatsInputError("looks and alphas must match and n_paths must be positive")
    rng = np.random.default_rng(seed)
    mean = annual_sharpe * monthly_vol / math.sqrt(PERIODS)
    rejects = np.zeros((n_paths, len(looks)), dtype=bool)
    for i in range(n_paths):
        x = simulate_pool(rng, max(looks), monthly_vol, phi, mean)
        p = cumulative_rule_pvalues(x, looks, n_boot, rng)
        rejects[i] = np.asarray(p) < np.asarray(alphas)
    any_look = rejects.any(axis=1)
    first = np.where(any_look, rejects.argmax(axis=1), -1)
    out: dict[str, float] = {"annual_sharpe": annual_sharpe, "n_paths": float(n_paths)}

    def rate(k: str, v: float) -> None:
        out[k] = v
        out[k + "_se"] = math.sqrt(v * (1.0 - v) / n_paths)

    rate("reject_any_look", float(any_look.mean()))
    for j, n in enumerate(looks):
        rate(f"reject_marginal_{n}m", float(rejects[:, j].mean()))
    for j, n in enumerate(looks):
        rate(f"first_reject_{n}m", float((first == j).mean()))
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


def load_wide() -> pd.DataFrame:
    """Post-publication panel of the 9 signals, before 2024 only (locked loader)."""
    family = pd.read_csv(FAMILY)
    meta = family.loc[family["signalname"].isin(SIGNALS)].reset_index(drop=True)
    if len(meta) != len(SIGNALS):
        raise StatsInputError(f"family.csv is missing some of {SIGNALS}")
    names = list(SIGNALS)
    long = to_long(load_returns(RETURNS), names)
    return post_publication_wide(long, windows_for(names, meta))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-paths", type=int, default=10_000)
    ap.add_argument("--n-boot", type=int, default=999)
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    per_signal, corr, pool = calibrate(load_wide())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = per_signal.assign(kind="signal").to_dict("records")
    rows.append(
        {
            "signal": "POOL",
            "kind": "pool",
            **{k: v for k, v in pool.items() if k not in ("mean_pairwise_corr", "mean_signal_vol")},
        }
    )
    cal = pd.DataFrame(rows)
    cal["lag1_autocorr"] = cal.get("lag1_autocorr")
    cal["mean_pairwise_corr"] = np.where(cal["kind"] == "pool", pool["mean_pairwise_corr"], np.nan)
    corr_df = pd.DataFrame(corr, index=per_signal["signal"], columns=per_signal["signal"])
    for name in per_signal["signal"]:
        cal[f"corr_{name}"] = cal["signal"].map(corr_df[name]).astype(float)
    cal.to_csv(out / "power_v2_calibration.csv", index=False)

    vol, phi = pool["monthly_vol"], pool["lag1_autocorr"]
    sim = [simulate_rule(s, vol, phi, args.n_paths, args.n_boot) for s in SHARPES]
    frame = pd.DataFrame(sim)
    frame["n_boot"] = args.n_boot
    frame["pool_monthly_vol"] = vol
    frame["pool_lag1_autocorr"] = phi
    frame.to_csv(out / "power_v2.csv", index=False)

    mde = pd.DataFrame([analytic_mde(n, vol, phi) for n in LOOKS])
    mde.to_csv(out / "power_v2_mde.csv", index=False)
    per_signal_sharpe(SHARPES, vol, pool["mean_signal_vol"]).to_csv(
        out / "power_v2_per_signal.csv", index=False
    )
    print(frame.round(4).to_string(index=False))
    print(mde.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
