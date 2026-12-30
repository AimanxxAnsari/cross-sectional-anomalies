"""Family-wide mean and alpha tests for the revision round, on the registered settings.

Thin wrappers around ``csa.stats``: one-sided Newey-West tests with the registered lag rule and
a Student t reference, then BY, BH and Holm at 5%. Nothing here changes how the registered
functions behave.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.stats import adjust_pvalues, factor_alpha, newey_west_mean

BPS = 1e4
CORRECTIONS: tuple[Literal["by", "bh", "holm"], ...] = ("by", "bh", "holm")
MIN_MONTHS = 60


def add_corrections(table: pd.DataFrame, q: float = REGISTERED.fdr_q) -> pd.DataFrame:
    """Add p_by, p_bh, p_holm and reject_* columns, computed over every row of ``table``."""
    if table.empty:
        raise StatsInputError("no rows to correct")
    out = table.copy()
    p = out["p"].to_numpy(dtype=float)
    for method in CORRECTIONS:
        adj = adjust_pvalues(p, q=q, method=method)
        out[f"p_{method}"] = adj.adjusted
        out[f"reject_{method}"] = adj.reject
    return out


def mean_row(series: pd.Series, *, lags: int | None = None) -> dict[str, float]:
    """One-sided (greater) Newey-West test of a monthly decimal series' mean.

    lags: Bartlett lag count; None uses the registered rule floor(4 (T/100)^(2/9)).
    """
    res = newey_west_mean(
        series.dropna().to_numpy(dtype=float),
        lags=lags,
        periods_per_year=REGISTERED.periods_per_year,
        alternative=REGISTERED.alternative,
        distribution=REGISTERED.distribution,
    )
    return {
        "estimate_bps": res.mean * BPS,
        "se_bps": res.se * BPS,
        "t": res.t,
        "p": res.p_value,
        "n_months": float(res.n),
    }


def alpha_row(
    series: pd.Series, factors: pd.DataFrame, *, lags: int | None = None
) -> dict[str, float]:
    """One-sided (greater) Newey-West test of the alpha of a monthly series on ``factors``.

    series and factors are indexed by monthly Period; months missing in either are dropped.
    lags: Bartlett lag count; None uses the registered rule.
    """
    joined = pd.concat([series.rename("y"), factors], axis=1, join="inner").dropna()
    fit = factor_alpha(
        joined["y"],
        joined[list(factors.columns)],
        lags=lags,
        periods_per_year=REGISTERED.periods_per_year,
        alternative=REGISTERED.alternative,
        distribution=REGISTERED.distribution,
    )
    return {
        "estimate_bps": fit.alpha * BPS,
        "se_bps": fit.alpha_se * BPS,
        "t": fit.alpha_t,
        "p": fit.alpha_p_value,
        "n_months": float(fit.n),
    }


def family_table(
    wide: pd.DataFrame,
    test: Callable[[pd.Series], dict[str, float]] = mean_row,
    *,
    min_months: int = MIN_MONTHS,
) -> pd.DataFrame:
    """Test every column of a months x anomalies frame, then correct over the family.

    Columns with fewer than min_months observations are left out and listed in the
    ``excluded`` attribute of the result (the registered minimum is 60).
    """
    rows: dict[str, dict[str, float]] = {}
    excluded: list[str] = []
    for name, col in wide.items():
        if int(col.notna().sum()) < min_months:
            excluded.append(str(name))
            continue
        rows[str(name)] = test(col)
    if not rows:
        raise StatsInputError("no anomaly has enough months")
    table = pd.DataFrame(rows).T
    table.index.name = "signalname"
    out = add_corrections(table)
    out["n_months"] = out["n_months"].astype(int)
    out.attrs["excluded"] = excluded
    return out.reset_index()


def survivors(table: pd.DataFrame, method: str = "by") -> list[str]:
    """Names that reject under the given correction, in table order."""
    col = f"reject_{method}"
    if col not in table:
        raise StatsInputError(f"no column {col}")
    return [str(s) for s in table.loc[table[col].astype(bool), "signalname"]]


def nan_row() -> dict[str, float]:
    """A row of NaNs, for a specification that cannot be estimated (reported, not dropped)."""
    return {k: np.nan for k in ("estimate_bps", "se_bps", "t", "p", "n_months")}
