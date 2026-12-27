"""W3 helpers (post-registration): H4 controls, cost status, signal check, power formulas.

Nothing here changes a registered function. Returns come in as arguments, read elsewhere
through the locked loader, so no month from 2024 on is ever seen. Units: returns and
spreads in bps a month unless a name says otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.stats import pooled_mean_bootstrap

COV_TYPE = REGISTERED.h4_cov_type


# ---------------------------------------------------------------------------------------------
# H4 with controls
# ---------------------------------------------------------------------------------------------


def h4_ols_rows(
    data: pd.DataFrame, regressors: Sequence[str], label: str, sample: str
) -> list[dict[str, object]]:
    """OLS of decay_bps on the named columns with the registered HC3 errors.

    data needs columns decay_bps plus the regressors. Each non-constant term is returned with
    estimate, se, t, a one-sided p for a negative slope (p_less, the registered direction) and
    a two-sided p, from a t on the residual degrees of freedom.
    """
    df = data[["decay_bps", *regressors]].dropna()
    if len(df) < len(regressors) + 3:
        raise StatsInputError(f"{label}: only {len(df)} rows for {len(regressors)} regressors")
    fit = sm.OLS(df["decay_bps"], sm.add_constant(df[list(regressors)].astype(float))).fit(
        cov_type=COV_TYPE
    )
    rows: list[dict[str, object]] = []
    for term in regressors:
        t = float(fit.params[term] / fit.bse[term])
        rows.append(
            {
                "model": label,
                "sample": sample,
                "term": term,
                "estimate": float(fit.params[term]),
                "se": float(fit.bse[term]),
                "t": t,
                "p_less": float(sps.t.cdf(t, df=fit.df_resid)),
                "p_two_sided": float(2 * sps.t.sf(abs(t), df=fit.df_resid)),
                "n": float(len(df)),
                "cov_type": COV_TYPE,
            }
        )
    return rows


def cost_status(
    survivors: Sequence[str], validation: pd.DataFrame, costs_signals: set[str]
) -> pd.DataFrame:
    """Cost status of each gross survivor.

    validated: turnover check passed. unvalidated: rebuilt but the check failed. no_cost: no
    rebuild is possible (unsupported rule), so no cost is available.
    """
    v = validation.set_index("signalname")
    rows = []
    for name in survivors:
        status = str(v.loc[name, "status"]) if name in v.index else "missing"
        label = {"pass": "validated", "fail": "unvalidated"}.get(status, "no_cost")
        rows.append(
            {
                "signalname": name,
                "validation_status": status,
                "cost_status": label,
                "reason": v.loc[name, "reason"] if name in v.index else "",
                "share_within_5pct": v.loc[name, "share_within_5pct"]
                if name in v.index
                else np.nan,
                "has_cost_series": name in costs_signals,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Signal check
# ---------------------------------------------------------------------------------------------


def leg_signal_means(panel: pd.DataFrame, members: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Average unsigned signal of each leg by holding month, using the signal ``lag`` months back.

    panel: permno, yyyymm (int), value. members: permno, month (running month number), leg
    (+1 long, -1 short), from csa.costs.membership.build_membership. Output columns: month
    (running month number), mean_long, mean_short.
    """
    p = panel.dropna(subset=["value"]).copy()
    ym = p["yyyymm"].astype("int64")
    p["sig_month"] = (ym // 100) * 12 + (ym % 100) - 1
    m = members.assign(sig_month=members["month"] - lag)
    j = m.merge(p[["permno", "sig_month", "value"]], on=["permno", "sig_month"], how="inner")
    out = j.groupby(["month", "leg"])["value"].mean().unstack("leg")  # noqa: PD010
    out = out.reindex(columns=[1, -1]).rename(columns={1: "mean_long", -1: "mean_short"})
    return out.reset_index()


def compare_to_published(
    rebuilt: pd.DataFrame,
    published: pd.DataFrame,
    sign: int,
    top_port: str,
    convention: str = "signed",
) -> dict[str, float | bool]:
    """Compare rebuilt leg average signals with the published ``signallag`` of the end portfolios.

    rebuilt: month (running number), mean_long, mean_short, the average UNSIGNED signal of each
    rebuilt leg. published: month (running number), port, signallag for the quantile portfolios.
    Convention "signed" (the one that fits the published file): the ports run low to high in the
    signed signal, so the long leg is the highest port ``top_port``, the short leg is port "01",
    and rebuilt averages are multiplied by ``sign``. Convention "unsigned" (a first guess that
    turned out wrong, kept so the miss is on record): ports run low to high in the raw signal, so
    the long leg is ``top_port`` if sign is +1 and "01" otherwise, with no sign applied.
    Infinite published values are treated as missing.

    sign_match: each leg's average has the same sign as the published one. direction_match: the
    long minus short gap is positive in both. Also returned: the median relative difference of
    each leg's average to the published one, over the months both exist.
    """
    pub = published.pivot_table(index="month", columns="port", values="signallag", aggfunc="first")
    pub = pub.replace([np.inf, -np.inf], np.nan)
    if convention not in ("signed", "unsigned"):
        raise StatsInputError(f"unknown convention {convention!r}")
    long_port, short_port = (top_port, "01")
    scale = sign
    if convention == "unsigned":
        long_port, short_port = (top_port, "01") if sign > 0 else ("01", top_port)
        scale = 1
    j = rebuilt.set_index("month").join(
        pub[[long_port, short_port]].rename(
            columns={long_port: "pub_long", short_port: "pub_short"}
        ),
        how="inner",
    )
    j["mean_long"] = j["mean_long"] * scale
    j["mean_short"] = j["mean_short"] * scale
    j = j.dropna()
    if j.empty:
        return {"months_compared": 0.0, "sign_match": False, "direction_match": False}
    mean = j.mean()
    sign_match = bool(
        np.sign(mean["mean_long"]) == np.sign(mean["pub_long"])
        and np.sign(mean["mean_short"]) == np.sign(mean["pub_short"])
    )
    gap_r = mean["mean_long"] - mean["mean_short"]
    gap_p = mean["pub_long"] - mean["pub_short"]
    direction_match = bool(gap_r > 0 and gap_p > 0)
    rel_long = (j["mean_long"] - j["pub_long"]).abs() / j["pub_long"].abs().replace(0, np.nan)
    rel_short = (j["mean_short"] - j["pub_short"]).abs() / j["pub_short"].abs().replace(0, np.nan)
    return {
        "months_compared": float(len(j)),
        "rebuilt_signed_mean_long": float(mean["mean_long"]),
        "published_mean_long": float(mean["pub_long"]),
        "rebuilt_signed_mean_short": float(mean["mean_short"]),
        "published_mean_short": float(mean["pub_short"]),
        "median_rel_diff_long": float(rel_long.median()),
        "median_rel_diff_short": float(rel_short.median()),
        "sign_match": sign_match,
        "direction_match": direction_match,
    }


# ---------------------------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------------------------


def normal_power(effect: float, se: float, alpha: float = 0.05) -> float:
    """Power of a one-sided z test of H0: effect = 0 against effect > 0, true effect given.

    power = Phi(effect / se - z_{1 - alpha}). Inputs share one unit (for example % a year).
    """
    if se <= 0:
        raise StatsInputError("se must be positive")
    return float(sps.norm.cdf(effect / se - sps.norm.ppf(1.0 - alpha)))


def min_detectable_effect(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true effect a one-sided z test detects with the given power.

    mde = (z_{1 - alpha} + z_{power}) * se. Same unit as se.
    """
    if se <= 0:
        raise StatsInputError("se must be positive")
    return float((sps.norm.ppf(1.0 - alpha) + sps.norm.ppf(power)) * se)


def normal_interval(estimate: float, se: float, level: float = 0.95) -> tuple[float, float]:
    """Two-sided normal confidence interval estimate +/- z * se."""
    z = float(sps.norm.ppf(0.5 + level / 2.0))
    return estimate - z * se, estimate + z * se


def simulate_holdout_power(
    mean: float,
    sd: float,
    *,
    n_months: int,
    n_paths: int,
    n_boot: int,
    block_length: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Rejection rate of the registered H5 bootstrap on simulated normal paths.

    Each path draws n_months iid normal returns (decimals a month) with the given mean and
    sd, then runs ``pooled_mean_bootstrap`` (one-sided, stationary blocks of mean length
    ``block_length``, iid studentisation) and rejects if p < alpha. Paths and bootstraps use
    child streams of one seeded SeedSequence. Returns the rejection rate and its Monte Carlo
    standard error.
    """
    if n_paths < 1 or sd <= 0:
        raise StatsInputError("need n_paths >= 1 and sd > 0")
    children = np.random.SeedSequence(seed).spawn(n_paths)
    rejects = 0
    for child in children:
        rng = np.random.default_rng(child)
        x = rng.normal(mean, sd, size=n_months)
        res = pooled_mean_bootstrap(
            x,
            block_length=block_length,
            n_boot=n_boot,
            rng=rng,
            alternative=REGISTERED.alternative,
        )
        rejects += int(res.p_value < alpha)
    rate = rejects / n_paths
    return {
        "rejection_rate": rate,
        "mc_se": math.sqrt(rate * (1.0 - rate) / n_paths),
        "n_paths": float(n_paths),
        "n_boot": float(n_boot),
    }
