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


# ---------------------------------------------------------------------------------------------
# Membership agreement (rebuilt leg average signal against the published signallag)
# ---------------------------------------------------------------------------------------------

AGREE_TOL = 0.05  # a leg-month agrees if the rebuilt average is within 5% of the published one
AGREE_SHARE = 0.96  # a signal agrees if both legs reach this share of comparable months
ZERO_ABS_TOL = 1e-12  # used only when the published average is exactly zero


def _leg_counts(
    rebuilt: pd.Series, published: pd.Series, pub_cut: int, tol: float
) -> dict[str, float]:
    """Counts for one leg. ``published`` has one row per month of the published series.

    Both series are indexed by running month number; published keeps inf and NaN as they are.
    Each published month is put in one class, in this order: published infinite, published
    missing (NaN), rebuilt missing or non-finite, comparable. pub_cut is the last month before
    publication; later months count as post-publication.
    """
    months = published.index
    p = published.to_numpy(dtype=float)
    r = rebuilt.reindex(months).to_numpy(dtype=float)
    is_inf = np.isinf(p)
    is_nan = np.isnan(p)
    reb_bad = ~np.isfinite(r)
    comparable = ~is_inf & ~is_nan & ~reb_bad
    within = np.zeros(len(months), dtype=bool)
    diff = np.abs(r[comparable] - p[comparable])
    scale = np.abs(p[comparable])
    within[comparable] = np.where(scale > 0, diff <= tol * scale, diff <= ZERO_ABS_TOL)
    post = np.asarray(months > pub_cut)
    n_cmp = float(comparable.sum())
    return {
        "published_months": float(len(months)),
        "published_months_post": float(post.sum()),
        "published_months_pre": float((~post).sum()),
        "published_infinite": float(is_inf.sum()),
        "published_missing": float(is_nan.sum()),
        "rebuilt_missing": float((reb_bad & ~is_inf & ~is_nan).sum()),
        "comparable": n_cmp,
        "within": float(within.sum()),
        "share": float(within.sum() / n_cmp) if n_cmp else float("nan"),
    }


def leg_agreement(
    rebuilt: pd.DataFrame,
    published: pd.DataFrame,
    sign: int,
    top_port: str,
    pub_cut: int,
    tol: float = AGREE_TOL,
    min_share: float = AGREE_SHARE,
) -> dict[str, float | bool]:
    """Share of comparable months where a rebuilt leg is within ``tol`` of the published signallag.

    rebuilt: month (running number), mean_long, mean_short, the average UNSIGNED signal of each
    rebuilt leg. published: month, port, signallag of the quantile portfolios (inf kept as is).
    Signed convention: long = port ``top_port``, short = port "01", rebuilt averages times
    ``sign``. pub_cut: last running month before publication, to split months into pre and post.

    Every month with a published row for a leg is put in one class: published infinite,
    published missing, rebuilt missing, or comparable. Share = within / comparable, per leg.
    The signal agrees if both shares are at least ``min_share``. Counts use each leg's own months.
    """
    if sign not in (-1, 1):
        raise StatsInputError("sign must be +1 or -1")
    reb = rebuilt.set_index("month")
    out: dict[str, float | bool] = {}
    shares = []
    for leg, port, col in (("long", top_port, "mean_long"), ("short", "01", "mean_short")):
        rows = published.loc[published["port"] == port]
        pub = rows.groupby("month")["signallag"].first().sort_index()
        counts = _leg_counts(reb[col] * sign, pub, pub_cut, tol)
        out.update({f"{k}_{leg}": v for k, v in counts.items()})
        shares.append(counts["share"])
    out["agree"] = bool(all(s >= min_share for s in shares))
    return out


# ---------------------------------------------------------------------------------------------
# Holdout months needed
# ---------------------------------------------------------------------------------------------


def months_needed(effect: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Months for a one-sided z test of a mean to reach ``power``, by normal approximation.

    n = ((z_{1 - alpha} + z_{power}) * sd / effect)^2. effect and sd share one unit (a month's
    return); the result is a fractional number of months (round up for a sample size).
    """
    if effect <= 0 or sd <= 0:
        raise StatsInputError("effect and sd must be positive")
    return float(((sps.norm.ppf(1.0 - alpha) + sps.norm.ppf(power)) * sd / effect) ** 2)


# ---------------------------------------------------------------------------------------------
# Momentum factor from a daily French file
# ---------------------------------------------------------------------------------------------


def parse_daily_factor(text: str, last_yyyymmdd: int) -> pd.Series:
    """Daily factor returns (decimals) from a French daily CSV, keeping dates up to the cutoff.

    Rows are ``YYYYMMDD, value`` with values in percent. Later rows are dropped as they are
    read, so no return after the cutoff leaves this function.
    """
    vals: dict[pd.Timestamp, float] = {}
    for ln in text.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or len(parts[0]) != 8 or not parts[0].isdigit():
            continue
        if int(parts[0]) > last_yyyymmdd:
            continue
        vals[pd.to_datetime(parts[0], format="%Y%m%d")] = float(parts[1]) / 100.0
    if not vals:
        raise StatsInputError("no daily rows found")
    return pd.Series(vals).sort_index()


def daily_to_monthly(daily: pd.Series, how: str = "compound") -> pd.Series:
    """Monthly return from daily decimals: compounded (prod of 1 + r, minus 1) or summed."""
    grp = daily.groupby(pd.DatetimeIndex(daily.index).to_period("M"))
    if how == "compound":
        return grp.apply(lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0))
    if how == "sum":
        return grp.sum()
    raise StatsInputError(f"unknown how {how!r}")


def annual_from_monthly(monthly: pd.Series) -> dict[str, float]:
    """Simple mean x 12 and the compounded annual return of a monthly decimal series, in percent."""
    n = len(monthly)
    if n == 0:
        raise StatsInputError("empty series")
    growth = float(np.prod(1.0 + monthly.to_numpy()))
    return {
        "simple_mean_x12_pct": float(monthly.mean() * 12 * 100.0),
        "compounded_annual_pct": float((growth ** (12.0 / n) - 1.0) * 100.0),
    }
