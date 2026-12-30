"""R8 specification curve: the fixed grid of analyst choices and what survives in each cell.

Gross post-publication returns of the 208-anomaly family, one-sided Newey-West tests, 5% level.
The grid is the full product of return measure, weighting file, publication shift, sample start,
Newey-West lag setting and correction. Every cell is reported, none dropped. The cells overlap
heavily, so the curve describes sensitivity. It is not a joint test and shares are not
probabilities. Returns are monthly decimals; nothing here reads a month after 2023-12.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.revision.factors import CAPM, SIX
from csa.revision.inference import CORRECTIONS, MIN_MONTHS, alpha_row, family_table, mean_row
from csa.stats.newey_west import default_lags

MEASURES = ("raw", "capm", "six")
# (label, file name). "original" is the registered main file.
WEIGHTINGS: tuple[tuple[str, str], ...] = (
    ("original", "PredictorPortsFull.parquet"),
    ("vw_deciles", "PredictorAltPorts_DecilesVW.parquet"),
    ("me_nyse20", "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"),
    ("price5", "PredictorAltPorts_LiqScreen_Price_gt_5.parquet"),
    ("nyse_only", "PredictorAltPorts_LiqScreen_NYSEonly.parquet"),
    ("vw_force", "PredictorAltPorts_LiqScreen_VWforce.parquet"),
)
SHIFTS = (0, 1, 2, 3)
STARTS = ("all", "2006-01", "2014-01")
LAG_SETTINGS = ("0", "registered", "12")
CORRECTION_NAMES = tuple(CORRECTIONS)
LABEL = "post-registration"
REGISTERED_CHOICE = {
    "measure": "raw",
    "weighting": "original",
    "publication_shift_years": 0,
    "sample_start": "all",
    "lag_setting": "registered",
    "correction": "by",
}
CHOICES = tuple(REGISTERED_CHOICE)
GRID_SIZE = 3 * 6 * 4 * 3 * 3 * 3


def lags_from_setting(setting: str) -> int | None:
    """Newey-West lag count for a lag setting; None means the registered rule."""
    if setting == "registered":
        return None
    if setting in ("0", "12"):
        return int(setting)
    raise StatsInputError(f"unknown lag setting {setting!r}")


def build_grid() -> pd.DataFrame:
    """All 1,944 combinations, with the registered one flagged. One row per spec_id."""
    rows: list[dict[str, object]] = []
    for combo in itertools.product(
        MEASURES,
        [w for w, _ in WEIGHTINGS],
        SHIFTS,
        STARTS,
        LAG_SETTINGS,
        CORRECTION_NAMES,
    ):
        row: dict[str, object] = dict(zip(CHOICES, combo, strict=True))
        row["spec_id"] = (
            "{measure}|{weighting}|s{publication_shift_years}|{sample_start}|l{lag_setting}|{correction}".format(
                **row
            )
        )
        rows.append(row)
    grid = pd.DataFrame(rows)
    grid["is_registered"] = np.all([grid[k] == v for k, v in REGISTERED_CHOICE.items()], axis=0)
    return grid[["spec_id", *CHOICES, "is_registered"]]


def restrict(wide: pd.DataFrame, start: str) -> pd.DataFrame:
    """Keep months from ``start`` on; "all" keeps every month."""
    if start == "all":
        return wide
    return wide.loc[wide.index >= pd.Period(start, freq="M")]


def make_test(
    measure: str, factors: pd.DataFrame | None, lags: int | None
) -> Callable[[pd.Series], dict[str, float]]:
    """The reference one-sided test for a measure and lag count (mean_row or alpha_row)."""
    if measure == "raw":
        return lambda s: mean_row(s, lags=lags)
    cols = {"capm": CAPM, "six": SIX}.get(measure)
    if cols is None or factors is None:
        raise StatsInputError(f"unknown measure {measure!r} or no factors given")
    fac = factors[list(cols)]
    return lambda s: alpha_row(s, fac, lags=lags)


def family_cell(
    wide: pd.DataFrame,
    measure: str,
    factors: pd.DataFrame | None,
    lag_setting: str,
    *,
    min_months: int = MIN_MONTHS,
) -> pd.DataFrame | None:
    """Family table (all three corrections) for one measure and lag setting, or None.

    None means no signal has enough months, which is reported as n_tested 0.
    """
    test = make_test(measure, factors, lags_from_setting(lag_setting))
    try:
        return family_table(wide, test, min_months=min_months)
    except StatsInputError:
        return None


def hac_mean_fast(y: np.ndarray, lags: int | None) -> tuple[float, float, float, float]:
    """Mean, se, t and one-sided p of a series with Bartlett HAC se (Student t, df n-1).

    A direct implementation of the Newey-West variance (no small-sample correction) for an
    intercept-only regression. Used to check the reference implementation, not to replace it.
    """
    from scipy import stats as sps

    n = len(y)
    k = default_lags(n) if lags is None else lags
    e = y - y.mean()
    s = float(e @ e) / n
    for j in range(1, k + 1):
        w = 1.0 - j / (k + 1.0)
        s += 2.0 * w * float(e[j:] @ e[:-j]) / n
    var = s / n  # the registered routine applies no small-sample correction
    se = float(np.sqrt(var))
    t = float(y.mean()) / se
    return float(y.mean()), se, t, float(sps.t.sf(t, n - 1))


def ols_hac_reference(y: np.ndarray, lags: int) -> tuple[float, float]:
    """statsmodels intercept-only HAC mean and se, for comparing with ``hac_mean_fast``."""
    fit = sm.OLS(y, np.ones(len(y))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )
    return float(fit.params[0]), float(fit.bse[0])


@dataclass(frozen=True)
class CellResult:
    """Survivors for one (cell, correction): tested names and the names that reject."""

    tested: tuple[str, ...]
    survivors: tuple[str, ...]
    n_excluded: int


def cell_result(table: pd.DataFrame | None, correction: str, n_family: int) -> CellResult:
    """Tested and surviving names for one correction from a family table."""
    if table is None:
        return CellResult((), (), n_family)
    tested = tuple(str(s) for s in table["signalname"])
    surv = tuple(
        str(s) for s in table.loc[table[f"reject_{correction}"].astype(bool), "signalname"]
    )
    return CellResult(tested, surv, n_family - len(tested))


def summarise_curve(
    grid: pd.DataFrame,
    results: Mapping[str, CellResult],
    registered: Sequence[str],
    family_names: Sequence[str],
) -> pd.DataFrame:
    """The per-combination table in its output layout, from the grid and each cell's result."""
    reg = set(registered)
    rows = []
    for rec in grid.to_dict("records"):
        res = results[str(rec["spec_id"])]
        tested = set(res.tested)
        surv = set(res.survivors)
        order = [n for n in family_names if n in surv]
        rows.append(
            {
                **rec,
                "n_tested": len(tested),
                "n_excluded": res.n_excluded,
                "n_survivors": len(surv),
                "n_registered_tested": len(reg & tested),
                "n_registered_survive": len(reg & surv),
                "survivors": ";".join(order),
                "label": LABEL,
            }
        )
    cols = [
        "spec_id",
        "measure",
        "weighting",
        "publication_shift_years",
        "sample_start",
        "lag_setting",
        "correction",
        "n_tested",
        "n_excluded",
        "n_survivors",
        "n_registered_tested",
        "n_registered_survive",
        "is_registered",
        "survivors",
        "label",
    ]
    return pd.DataFrame(rows)[cols]


def by_signal_table(
    results: Mapping[str, CellResult],
    grid: pd.DataFrame,
    registered: Sequence[str],
    family_names: Sequence[str],
) -> pd.DataFrame:
    """Survival share of each signal over the combinations in which it was tested."""
    is_by = dict(zip(grid["spec_id"], grid["correction"] == "by", strict=True))
    tested = dict.fromkeys(family_names, 0)
    surv = dict.fromkeys(family_names, 0)
    tested_by = dict.fromkeys(family_names, 0)
    surv_by = dict.fromkeys(family_names, 0)
    for sid, res in results.items():
        by = is_by[sid]
        for n in res.tested:
            tested[n] += 1
            tested_by[n] += int(by)
        for n in res.survivors:
            surv[n] += 1
            surv_by[n] += int(by)
    reg = set(registered)
    out = pd.DataFrame(
        {
            "signalname": list(family_names),
            "registered_survivor": [n in reg for n in family_names],
            "n_specs_tested": [tested[n] for n in family_names],
            "n_specs_survive": [surv[n] for n in family_names],
            "n_specs_tested_by": [tested_by[n] for n in family_names],
            "n_specs_survive_by": [surv_by[n] for n in family_names],
        }
    )
    out["share_survive"] = out["n_specs_survive"] / out["n_specs_tested"].replace(0, np.nan)
    out["share_survive_by"] = out["n_specs_survive_by"] / out["n_specs_tested_by"].replace(
        0, np.nan
    )
    cols = [
        "signalname",
        "registered_survivor",
        "n_specs_tested",
        "n_specs_survive",
        "share_survive",
        "n_specs_tested_by",
        "n_specs_survive_by",
        "share_survive_by",
    ]
    return (
        out[cols]
        .sort_values(["share_survive", "signalname"], ascending=[False, True], na_position="last")
        .reset_index(drop=True)
    )


def by_choice_table(curve: pd.DataFrame) -> pd.DataFrame:
    """Median and range of n_survivors for each value of each choice, plus one-at-a-time rows.

    The one-at-a-time block holds the single combination that differs from the registered one
    only in that choice (n_specs 1, so median, quartiles, min and max all equal its count).
    """
    rows = []
    for choice in CHOICES:
        for value, grp in curve.groupby(choice, sort=False):
            g = grp["n_survivors"]
            is_reg = str(value) == str(REGISTERED_CHOICE[choice])
            rows.append(_choice_row("marginal", choice, value, is_reg, g))
            others = {k: v for k, v in REGISTERED_CHOICE.items() if k != choice}
            mask = np.all([curve[k] == v for k, v in others.items()], axis=0) & (
                curve[choice] == value
            )
            one = curve.loc[mask, "n_survivors"]
            if len(one) != 1:
                raise StatsInputError("one-at-a-time cell not unique")
            rows.append(_choice_row("one_at_a_time", choice, value, is_reg, one))
    return pd.DataFrame(rows)


def _choice_row(
    block: str, choice: str, value: object, is_reg: bool, g: pd.Series
) -> dict[str, object]:
    return {
        "block": block,
        "choice": choice,
        "value": value,
        "is_registered_value": is_reg,
        "n_specs": len(g),
        "median": float(g.median()),
        "p25": float(g.quantile(0.25)),
        "p75": float(g.quantile(0.75)),
        "min": int(g.min()),
        "max": int(g.max()),
    }


def summary_table(curve: pd.DataFrame, by_signal: pd.DataFrame, registered_n: int) -> pd.DataFrame:
    """Headline items of the curve as an (item, value) table."""
    n = curve["n_survivors"].to_numpy(dtype=float)
    nb = curve.loc[curve["correction"] == "by", "n_survivors"].to_numpy(dtype=float)
    items: list[tuple[str, float]] = [
        ("n_specs", float(len(curve))),
        ("registered_n_survivors", float(registered_n)),
    ]
    for tag, arr in (("", n), ("by_only_", nb)):
        items += [
            (f"{tag}median", float(np.median(arr))),
            (f"{tag}p25", float(np.quantile(arr, 0.25))),
            (f"{tag}p75", float(np.quantile(arr, 0.75))),
            (f"{tag}min", float(arr.min())),
            (f"{tag}max", float(arr.max())),
            (f"{tag}share_fewer_than_registered", float((arr < registered_n).mean())),
            (f"{tag}share_equal_to_registered", float((arr == registered_n).mean())),
            (f"{tag}share_more_than_registered", float((arr > registered_n).mean())),
            (f"{tag}n_specs_zero_survivors", float((arr == 0).sum())),
        ]
    share = by_signal["share_survive"]
    for pct in (50, 75, 90, 100):
        items.append(
            (f"n_signals_survive_ge_{pct}pct_of_specs", float((share >= pct / 100 - 1e-12).sum()))
        )
    items.append(
        (
            "n_signals_never_survive",
            float(((by_signal["n_specs_tested"] > 0) & (by_signal["n_specs_survive"] == 0)).sum()),
        )
    )
    items.append(("n_signals_never_tested", float((by_signal["n_specs_tested"] == 0).sum())))
    items.append(("registered_percentile_rank_le", float((n <= registered_n).mean() * 100)))
    items.append(("registered_percentile_rank_lt", float((n < registered_n).mean() * 100)))
    return pd.DataFrame(items, columns=["item", "value"])


def registered_check(
    results: Mapping[str, CellResult], grid: pd.DataFrame, registered: Sequence[str]
) -> bool:
    """True when the registered combination's survivors are exactly the registered names."""
    sid = str(grid.loc[grid["is_registered"], "spec_id"].iloc[0])
    return set(results[sid].survivors) == set(registered) and len(results[sid].survivors) == len(
        registered
    )


__all__ = [
    "CHOICES",
    "GRID_SIZE",
    "LABEL",
    "LAG_SETTINGS",
    "MEASURES",
    "REGISTERED",
    "SHIFTS",
    "STARTS",
    "WEIGHTINGS",
    "CellResult",
    "build_grid",
    "by_choice_table",
    "by_signal_table",
    "cell_result",
    "family_cell",
    "hac_mean_fast",
    "lags_from_setting",
    "make_test",
    "ols_hac_reference",
    "registered_check",
    "restrict",
    "summarise_curve",
    "summary_table",
]
