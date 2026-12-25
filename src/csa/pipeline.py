"""The registered tests, wired to the estimators with every setting taken from REGISTERED.

This module is the only place the analysis calls the estimators, so the tests that are run are
the tests that were pre-registered. Inputs are monthly decimal returns; outputs are tidy frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.registered import REGISTERED, RegisteredSpec
from csa.stats import (
    DecayResult,
    PooledMeanBootstrap,
    adjust_pvalues,
    estimate_decay,
    newey_west_mean,
    pooled_mean_bootstrap,
    romano_wolf,
)


def mean_tests(returns: pd.DataFrame, spec: RegisteredSpec = REGISTERED) -> pd.DataFrame:
    """H2/H3: one-sided Newey-West test of each column's mean, then BY, BH and Holm.

    `returns` is wide (months x anomalies), NaN where an anomaly has no return. Each anomaly uses
    only its own non-missing months.
    """
    if returns.shape[1] == 0:
        raise StatsInputError("no anomalies to test")
    rows = {}
    for name, col in returns.items():
        res = newey_west_mean(
            col.dropna().to_numpy(),
            periods_per_year=spec.periods_per_year,
            alternative=spec.alternative,
            distribution=spec.distribution,
        )
        rows[name] = {
            "mean": res.mean,
            "se": res.se,
            "t": res.t,
            "p": res.p_value,
            "lags": res.lags,
            "n_months": res.n,
        }
    out = pd.DataFrame(rows).T
    pvals = out["p"].to_numpy(dtype=float)
    for method in ("by", "bh", "holm"):
        adj = adjust_pvalues(pvals, q=spec.fdr_q, method=method)
        out[f"p_{method}"] = adj.adjusted
        out[f"reject_{method}"] = adj.reject
    out["survives"] = out[f"reject_{spec.primary_correction}"]
    out["approximate"] = out["n_months"] < spec.approximate_below_months
    return out


def romano_wolf_family(returns: pd.DataFrame, spec: RegisteredSpec = REGISTERED) -> pd.DataFrame:
    """Secondary H2/H3 correction: one-sided, HAC-studentised Romano-Wolf stepdown."""
    res = romano_wolf(
        returns.to_numpy(dtype=float),
        alpha=spec.fdr_q,
        n_boot=spec.romano_wolf_n_boot,
        rng=spec.seed,
        alternative=spec.alternative,
        studentisation="hac",
    )
    return pd.DataFrame(
        {"t": res.t_stats, "p_rw": res.pvalues_adjusted, "reject_rw": res.reject},
        index=returns.columns,
    )


def decay_test(
    panel: pd.DataFrame, windows: pd.DataFrame, spec: RegisteredSpec = REGISTERED
) -> DecayResult:
    """H1: pooled post-publication decay, one-sided (coefficient below zero), clustered by month."""
    return estimate_decay(
        panel,
        windows,
        min_obs=spec.decay_min_obs,
        alternative="less",
        distribution=spec.distribution,
        pooled_clustering="month",
    )


def cost_decay_regression(
    decay_bps: pd.Series, half_spread: pd.Series, spec: RegisteredSpec = REGISTERED
) -> dict[str, float]:
    """H4: cross-anomaly OLS of decay (bps a month) on average leg half-spread.

    The registered direction is a negative slope (cheaper anomalies decay more), so the p-value
    is one-sided for slope < 0, from a t on the residual degrees of freedom.
    """
    df = pd.concat({"decay": decay_bps, "spread": half_spread}, axis=1).dropna()
    if len(df) < 3:
        raise StatsInputError("need at least 3 anomalies with both decay and spread")
    fit = sm.OLS(df["decay"], sm.add_constant(df["spread"])).fit(cov_type=spec.h4_cov_type)
    slope, se = float(fit.params["spread"]), float(fit.bse["spread"])
    t = slope / se
    p = float(sps.t.cdf(t, df=fit.df_resid))
    return {"slope": slope, "se": se, "t": t, "p_less": p, "n": float(len(df))}


def holdout_pooled_test(
    returns: pd.Series, spec: RegisteredSpec = REGISTERED
) -> PooledMeanBootstrap:
    """H5: one-sided stationary block bootstrap of the pooled holdout mean."""
    x = returns.dropna().to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise StatsInputError("holdout returns contain inf")
    return pooled_mean_bootstrap(
        x,
        block_length=spec.holdout_block_length,
        n_boot=spec.holdout_n_boot,
        rng=spec.seed,
        alternative=spec.alternative,
    )
