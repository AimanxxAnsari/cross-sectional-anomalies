"""E1: per-signal empirical Bayes predictive check on annualised Sharpe ratios.

This is a check, not part of the "strong evidence" rule (PREREGISTRATION_v2.md section 6).

Unit: annualised Sharpe ratio of the v1 gross post-publication return of a signal,
    SR = mean / sd * sqrt(12),   se(SR) = se_NW(mean) / sd * sqrt(12),
with mean, sd and se_NW in the same monthly unit (se_NW is the Newey-West standard error of the
mean, as in results/h2_gross.csv; sd is the sample standard deviation of the same months).
The prior is the normal-normal model of csa.stats.shrinkage, fitted by maximum likelihood on
all v1 gross families (208), with mu0 estimated (not fixed at zero) and tau2 floored at 0.

Predictive interval for the Sharpe ratio a signal will show when estimated from n forward months:

    posterior_mean +/- 1.96 * sqrt(posterior_sd^2 + forward_var),
    forward_var = (12 / n) * (1 + 0.5 * (posterior_mean / sqrt(12))^2)

forward_var is the Lo (2002) iid approximation, Var(SR_month_hat) = (1 + 0.5 SR_month^2) / n
for n months, times 12 to put it in annual units, with SR_month = SR_annual / sqrt(12) evaluated
at the posterior mean. The posterior_sd is conditional on the v1 sample only; the intervals
treat signals as independent (the module this builds on says so too).

The t(4)-prior sensitivity of section 6 is NOT implemented: csa.stats.shrinkage fits the normal
prior only, and nothing was added here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from csa.errors import StatsInputError
from csa.stats import ShrinkageResult, shrink

PERIODS = 12
Z95 = 1.959963984540054
LOOK_MONTHS = (12, 24, 36)


def sharpe_inputs(gross: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    """Annualised Sharpe ratio and its standard error per signal.

    Inputs: gross with columns signalname, mean, se (monthly decimals, as in
    results/h2_gross.csv); sd, the sample standard deviation per signal (monthly decimals,
    indexed by signalname, same months as the mean). Output: columns signalname, sharpe, se_sharpe.
    Raises StatsInputError for missing columns, signals without an sd, or a non-positive sd.
    """
    need = {"signalname", "mean", "se"}
    if need - set(gross.columns):
        raise StatsInputError(f"gross is missing columns {sorted(need - set(gross.columns))}")
    names = gross["signalname"].astype(str)
    if names.duplicated().any():
        raise StatsInputError("gross has duplicate signal names")
    absent = [n for n in names if n not in sd.index]
    if absent:
        raise StatsInputError(f"no sd for signals {absent[:5]}")
    s = sd.loc[names].to_numpy(dtype=float)
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise StatsInputError("sd must be positive and finite for every signal")
    root = math.sqrt(PERIODS)
    return pd.DataFrame(
        {
            "signalname": names.to_numpy(),
            "sharpe": gross["mean"].to_numpy(dtype=float) / s * root,
            "se_sharpe": gross["se"].to_numpy(dtype=float) / s * root,
        }
    )


def forward_var(posterior_mean: float, n_months: int) -> float:
    """Sampling variance of an annual Sharpe estimated from n_months iid months (Lo 2002).

    (12 / n) * (1 + 0.5 * (posterior_mean / sqrt(12))^2), in annual Sharpe units squared.
    """
    if n_months < 2:
        raise StatsInputError(f"n_months must be at least 2, got {n_months}")
    sr_month = posterior_mean / math.sqrt(PERIODS)
    return PERIODS / n_months * (1.0 + 0.5 * sr_month**2)


def predictive_interval(
    posterior_mean: float, posterior_sd: float, n_months: int, z: float = Z95
) -> tuple[float, float]:
    """95% interval for the annual Sharpe a signal shows in n_months forward months.

    posterior_mean +/- z * sqrt(posterior_sd^2 + forward_var(posterior_mean, n_months)).
    Output (low, high) in annual Sharpe units.
    """
    if posterior_sd < 0.0 or not math.isfinite(posterior_sd):
        raise StatsInputError(f"posterior_sd must be finite and non-negative, got {posterior_sd}")
    half = z * math.sqrt(posterior_sd**2 + forward_var(posterior_mean, n_months))
    return posterior_mean - half, posterior_mean + half


@dataclass(frozen=True)
class EbFit:
    """The family fit and its inputs: ``table`` has one row per signal (sharpe, se_sharpe,
    posterior_mean, posterior_sd, weight), ``shrinkage`` is the raw ShrinkageResult."""

    table: pd.DataFrame
    shrinkage: ShrinkageResult
    tau2_at_floor: bool


def fit_family(inputs: pd.DataFrame) -> EbFit:
    """Fit the normal prior on all rows of ``sharpe_inputs`` and attach each posterior."""
    res = shrink(inputs["sharpe"].to_numpy(), inputs["se_sharpe"].to_numpy())
    table = inputs.copy()
    table["posterior_mean"] = res.posterior_mean
    table["posterior_sd"] = res.posterior_sd
    table["weight"] = res.weight
    return EbFit(table=table, shrinkage=res, tau2_at_floor=res.tau2 <= 0.0)


def predictive_table(
    fit: EbFit, pool: Sequence[str], looks: Sequence[int] = LOOK_MONTHS
) -> pd.DataFrame:
    """Posterior and predictive intervals of the pool signals, one column pair per look.

    Output columns: signalname, v1_sharpe, se_sharpe, posterior_mean, posterior_sd, weight, mu0,
    tau, tau2_at_floor, n_family, then pi_low_<n> and pi_high_<n> for each n in ``looks``.
    Raises StatsInputError if a pool signal is not in the family.
    """
    tab = fit.table.set_index("signalname")
    recs = {
        str(k): {str(c): float(v) for c, v in row.items()}
        for k, row in tab.to_dict("index").items()
    }
    absent = [s for s in pool if s not in recs]
    if absent:
        raise StatsInputError(f"pool signals not in the family: {absent}")
    rows = []
    for name in pool:
        r = recs[name]
        row: dict[str, object] = {
            "signalname": name,
            "v1_sharpe": r["sharpe"],
            "se_sharpe": r["se_sharpe"],
            "posterior_mean": r["posterior_mean"],
            "posterior_sd": r["posterior_sd"],
            "weight": r["weight"],
            "mu0": fit.shrinkage.mu0,
            "tau": fit.shrinkage.tau,
            "tau2_at_floor": fit.tau2_at_floor,
            "n_family": len(recs),
        }
        for n in looks:
            lo, hi = predictive_interval(r["posterior_mean"], r["posterior_sd"], n)
            row[f"pi_low_{n}"] = lo
            row[f"pi_high_{n}"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def forward_sharpes(months: pd.DataFrame) -> pd.Series:
    """Annual Sharpe per column of a months-by-signals frame (decimals): mean / sd * sqrt(12)."""
    if len(months) < 2:
        raise StatsInputError("need at least 2 months")
    sd = months.std(ddof=1)
    if (sd <= 0.0).any():
        raise StatsInputError("a signal has zero variance")
    out: pd.Series = months.mean() / sd * math.sqrt(PERIODS)
    return out


def score_predictions(
    predictions: pd.DataFrame, forward: Mapping[str, float] | pd.Series, n_months: int
) -> tuple[pd.DataFrame, int, int]:
    """Score committed intervals against forward Sharpe ratios at one look.

    Inputs: the predictive_table output, forward Sharpe per signal, the look's n_months (which
    picks the pi_low_<n> and pi_high_<n> columns). Output: (table, n_inside, n_total). The table
    has signalname, forward_sharpe, pi_low, pi_high, inside, and closer_to_eb (the forward
    Sharpe is nearer the posterior mean than the raw v1 Sharpe). A signal without a forward
    value is an error, never skipped.
    """
    lo_col, hi_col = f"pi_low_{n_months}", f"pi_high_{n_months}"
    if lo_col not in predictions.columns:
        raise StatsInputError(f"predictions have no intervals for n_months={n_months}")
    fwd = pd.Series(dict(forward)) if not isinstance(forward, pd.Series) else forward
    absent = [s for s in predictions["signalname"] if s not in fwd.index]
    if absent:
        raise StatsInputError(f"no forward Sharpe for {absent}")
    out = predictions[["signalname"]].copy()
    out["forward_sharpe"] = fwd.loc[predictions["signalname"]].to_numpy(dtype=float)
    out["pi_low"] = predictions[lo_col].to_numpy()
    out["pi_high"] = predictions[hi_col].to_numpy()
    out["inside"] = (out["forward_sharpe"] >= out["pi_low"]) & (
        out["forward_sharpe"] <= out["pi_high"]
    )
    d_eb = (out["forward_sharpe"] - predictions["posterior_mean"].to_numpy()).abs()
    d_raw = (out["forward_sharpe"] - predictions["v1_sharpe"].to_numpy()).abs()
    out["closer_to_eb"] = d_eb < d_raw
    return out, int(out["inside"].sum()), len(out)
