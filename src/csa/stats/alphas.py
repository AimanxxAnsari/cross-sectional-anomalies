"""Time-series factor regression alpha with Newey-West standard errors.

Model: r_t = alpha + sum_k beta_k f_{k,t} + e_t, estimated by OLS, with Bartlett-kernel HAC
(Newey-West) standard errors. Returns and factors are simple periodic returns in decimals, in
the same units (for monthly data, excess of the risk-free rate if the factors are excess).
The annualised alpha is alpha * periods_per_year (arithmetic).

P-values: for alpha and each beta, from the HAC t-statistic against a normal (default) or a
Student-t with n - k - 1 degrees of freedom (n observations, k factors), with an explicit
alternative ('two-sided', 'greater' for coefficient > 0, 'less'). The result records both.

Alignment policy: the return and factor indexes must be unique. Rows are matched on index
labels (dates). Dates present in the returns but missing from the factors, and rows with NaN in
either, are dropped only if they make up at most max_drop_fraction of the return dates
(default 0.0, so any mismatch raises). Dates present only in the factors are ignored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from csa.errors import StatsInputError
from csa.stats._checks import (
    Alternative,
    Distribution,
    check_periods_per_year,
    check_test_options,
    p_value_from_t,
)
from csa.stats.newey_west import default_lags

logger = logging.getLogger(__name__)

MIN_OBS = 24


@dataclass(frozen=True)
class FactorAlpha:
    """Regression output. alpha and alpha_se are per period; betas follow factor_names."""

    alpha: float
    alpha_se: float
    alpha_t: float
    alpha_p_value: float
    annualised_alpha: float
    factor_names: tuple[str, ...]
    betas: tuple[float, ...]
    beta_ses: tuple[float, ...]
    beta_ts: tuple[float, ...]
    beta_p_values: tuple[float, ...]
    r_squared: float
    n: int
    n_dropped: int
    lags: int
    alternative: str
    distribution: str

    def beta(self, name: str) -> float:
        """Loading on the named factor."""
        return self.betas[self.factor_names.index(name)]


def _align(
    returns: pd.Series, factors: pd.DataFrame, max_drop_fraction: float
) -> tuple[pd.Series, pd.DataFrame, int]:
    if not isinstance(returns, pd.Series) or not isinstance(factors, pd.DataFrame):
        raise StatsInputError("returns must be a pandas Series and factors a pandas DataFrame")
    if returns.empty or factors.empty:
        raise StatsInputError("returns and factors must not be empty")
    if not returns.index.is_unique or not factors.index.is_unique:
        raise StatsInputError("returns and factors indexes must be unique")
    if not 0.0 <= max_drop_fraction < 1.0:
        raise StatsInputError(f"max_drop_fraction must be in [0, 1), got {max_drop_fraction}")
    joined = pd.concat([returns.rename("__y__"), factors], axis=1, join="inner")
    valid = joined.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = len(returns) - len(valid)
    if dropped > max_drop_fraction * len(returns) + 1e-12:
        raise StatsInputError(
            f"{dropped} of {len(returns)} return dates are missing or NaN after alignment, "
            f"more than max_drop_fraction={max_drop_fraction}"
        )
    if dropped:
        logger.warning("factor_alpha dropped %d of %d dates", dropped, len(returns))
    if len(valid) < MIN_OBS:
        raise StatsInputError(f"only {len(valid)} aligned observations, need at least {MIN_OBS}")
    return valid["__y__"], valid.drop(columns="__y__"), dropped


def factor_alpha(
    returns: pd.Series,
    factors: pd.DataFrame,
    periods_per_year: float,
    lags: int | None = None,
    max_drop_fraction: float = 0.0,
    alternative: Alternative = "two-sided",
    distribution: Distribution = "normal",
) -> FactorAlpha:
    """Regress returns on factors and report alpha and loadings with Newey-West t-statistics.

    Inputs: returns (Series indexed by date), factors (DataFrame indexed by date, one column per
    factor, unique column names), periods_per_year (12 for monthly), lags (Bartlett lags or None
    for floor(4 (T/100)^(2/9))), max_drop_fraction (see module docstring), alternative and
    distribution for the p-values (see module docstring). Output: FactorAlpha.
    """
    ppy = check_periods_per_year(periods_per_year)
    check_test_options(alternative, distribution)
    y, x, dropped = _align(returns, factors, max_drop_fraction)
    if x.columns.has_duplicates or "const" in x.columns:
        raise StatsInputError("factor names must be unique and must not be called 'const'")
    n = len(y)
    if n <= x.shape[1] + 2:
        raise StatsInputError(f"{n} observations is too few for {x.shape[1]} factors")
    n_lags = default_lags(n) if lags is None else lags
    if not isinstance(n_lags, int | np.integer) or n_lags < 0 or n_lags >= n:
        raise StatsInputError(f"lags must be an integer in [0, {n - 1}], got {lags!r}")
    design = sm.add_constant(x.astype(float), has_constant="add")
    fit = sm.OLS(y.astype(float), design).fit(cov_type="HAC", cov_kwds={"maxlags": int(n_lags)})
    names = tuple(str(c) for c in x.columns)
    df = n - x.shape[1] - 1

    def p_of(t: float) -> float:
        return p_value_from_t(float(t), alternative, distribution, df)

    alpha = float(fit.params["const"])
    return FactorAlpha(
        alpha=alpha,
        alpha_se=float(fit.bse["const"]),
        alpha_t=float(fit.tvalues["const"]),
        alpha_p_value=p_of(fit.tvalues["const"]),
        annualised_alpha=alpha * ppy,
        factor_names=names,
        betas=tuple(float(fit.params[c]) for c in x.columns),
        beta_ses=tuple(float(fit.bse[c]) for c in x.columns),
        beta_ts=tuple(float(fit.tvalues[c]) for c in x.columns),
        beta_p_values=tuple(p_of(fit.tvalues[c]) for c in x.columns),
        r_squared=float(fit.rsquared),
        n=n,
        n_dropped=dropped,
        lags=int(n_lags),
        alternative=alternative,
        distribution=distribution,
    )
