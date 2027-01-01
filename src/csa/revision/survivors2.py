"""Supporting survivor checks for revision round 2, section 6 (B1 to B6). Post-registration.

Everything here either reads results CSVs that earlier runs wrote, or runs the paired
difference-in-means test of B4 on returns read through ``csa.revision.panel``. Nothing here
changes a registered function. Returns are monthly decimals. Estimates are reported in basis
points (bps) a month unless a column says otherwise. The sign of a B4 difference is
original minus alternative, so a positive value means the original portfolio earned more.

The Benjamini-Yekutieli (BY) family is always named in the calling code and in the output
table. Where a family has signals missing from a file, the BY table either drops them (family
of tested signals) or sets their p-value to one (family of all eleven), and both are reported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.stats import adjust_pvalues
from csa.stats.newey_west import default_lags, newey_west_mean

BPS = 1e4
MIN_OVERLAP = 60  # the registered minimum number of months for a test
SIGNAL = "signalname"
LABEL = "post-registration"
ALPHA = 0.05
POWER = 0.8


@dataclass(frozen=True)
class DiffResult:
    """Paired mean difference (original minus alternative) on the months both series observe.

    estimate_bps and se_bps are in bps a month. ci_low_bps and ci_high_bps are the 95% interval
    from a Student t with n - 1 degrees of freedom. p_two_sided is the two-sided p-value on the
    same reference. internal_gaps counts months between the first and last common month that
    are missing from one or both series; Newey-West treats the common months as consecutive.
    """

    n_common: int
    first_month: str
    last_month: str
    internal_gaps: int
    lags_used: int
    estimate_bps: float
    se_bps: float
    t: float
    p_two_sided: float
    ci_low_bps: float
    ci_high_bps: float


def read_result(path: Path, required: Sequence[str]) -> pd.DataFrame:
    """Read a results CSV and check that the columns the caller needs are present.

    Inputs: path to the CSV, required column names. Output: the table. Raises StatsInputError
    when the file is missing or a column is absent, so a renamed file cannot pass silently.
    """
    if not path.is_file():
        raise StatsInputError(f"results file not found: {path}")
    frame = pd.read_csv(path)
    absent = [c for c in required if c not in frame.columns]
    if absent:
        raise StatsInputError(f"{path.name} has no column(s) {absent}")
    return frame


def diff_in_means(
    original: pd.Series,
    alternative: pd.Series,
    *,
    lags: int | None = None,
    min_months: int = MIN_OVERLAP,
) -> DiffResult:
    """Two-sided test that the mean of original minus alternative is zero, on common months.

    Inputs: two monthly decimal series indexed by monthly Period (they may cover different
    months). lags: Bartlett lag count, or None for the registered rule floor(4 (T/100)^(2/9))
    applied to the common months. min_months: fewer common months raise StatsInputError.
    Output: a DiffResult in bps a month. The test uses Newey-West errors and a Student t with
    T - 1 degrees of freedom, as the registered tests do, but two-sided.
    """
    both = pd.concat([original.rename("o"), alternative.rename("a")], axis=1, join="inner").dropna()
    n = len(both)
    if n < min_months:
        raise StatsInputError(f"only {n} common months, need at least {min_months}")
    diff = (both["o"] - both["a"]).to_numpy(dtype=float)
    res = newey_west_mean(
        diff,
        periods_per_year=REGISTERED.periods_per_year,
        lags=lags,
        alternative="two-sided",
        distribution="t",
    )
    crit = float(sps.t.ppf(0.975, n - 1))
    first, last = both.index.min(), both.index.max()
    span = int((last - first).n) + 1
    return DiffResult(
        n_common=n,
        first_month=str(first),
        last_month=str(last),
        internal_gaps=span - n,
        lags_used=int(res.lags),
        estimate_bps=res.mean * BPS,
        se_bps=res.se * BPS,
        t=res.t,
        p_two_sided=res.p_value,
        ci_low_bps=(res.mean - crit * res.se) * BPS,
        ci_high_bps=(res.mean + crit * res.se) * BPS,
    )


def registered_lags(n: int) -> int:
    """The registered Newey-West lag count for n common months, as used by the test."""
    return min(default_lags(n), n - 1)


def by_adjust(p: Sequence[float | None], *, missing_as_one: bool) -> list[float]:
    """BY-adjusted p-values over a family, in input order.

    p: one entry per signal in the family; None means the signal was not tested. If
    missing_as_one is True the untested entries count as p = 1 in the family size, so the
    family is the full list. If False they are left out and the output is NaN for them.
    """
    arr = np.array([np.nan if v is None else float(v) for v in p], dtype=float)
    keep = ~np.isnan(arr) if not missing_as_one else np.ones(arr.size, dtype=bool)
    work = np.where(np.isnan(arr), 1.0, arr)[keep]
    if work.size == 0:
        raise StatsInputError("BY family is empty")
    adj = adjust_pvalues(work, q=REGISTERED.fdr_q, method="by").adjusted
    out = np.full(arr.size, np.nan)
    out[np.flatnonzero(keep)] = adj
    if missing_as_one:
        out[np.isnan(arr)] = np.nan
    return [float(x) for x in out]


def two_sided_mde_bps(se_bps: float) -> float:
    """Smallest true mean detectable with 80% power by a two-sided 5% test, in bps a month.

    Uses (z_{1 - alpha/2} + z_{power}) times the standard error, which is 2.80 for the
    defaults. The one-sided version is in ``one_sided_mde_bps``.
    """
    if se_bps <= 0:
        raise StatsInputError("se must be positive")
    return float((sps.norm.ppf(1 - ALPHA / 2) + sps.norm.ppf(POWER)) * se_bps)


def one_sided_mde_bps(se_bps: float) -> float:
    """Smallest true mean detectable with 80% power by a one-sided 5% test, in bps a month.

    Uses (z_{1 - alpha} + z_{power}) times the standard error, which is 2.49 for the defaults.
    """
    if se_bps <= 0:
        raise StatsInputError("se must be positive")
    return float((sps.norm.ppf(1 - ALPHA) + sps.norm.ppf(POWER)) * se_bps)


def weighting_table(
    original: pd.DataFrame,
    alternatives: Mapping[str, pd.DataFrame],
    names: Sequence[str],
    *,
    source_by_file: Mapping[str, str],
) -> pd.DataFrame:
    """B4 rows: the difference in means for each signal in each alternative file.

    original: months x signals wide frame of post-publication returns, original portfolio.
    alternatives: file name to the same kind of frame for that alternative file. names: the
    eleven gross survivors. source_by_file gives the source column text for each file. Each
    file gets its own BY over the tested signals (n_family_by) and over all eleven with missing
    p set to one (m11). Signals not in a file, or with too little overlap, are kept as rows with
    the reason, so none is dropped silently.
    """
    rows: list[dict[str, object]] = []
    for file, alt in alternatives.items():
        part: list[dict[str, object]] = []
        for name in names:
            part.append(_one_weighting_row(file, name, original, alt, source_by_file[file]))
        frame = pd.DataFrame(part)
        p_tested = [None if pd.isna(v) else float(v) for v in frame["p_two_sided"]]
        frame["p_by_tested_family"] = by_adjust(p_tested, missing_as_one=False)
        frame["p_by_m11"] = by_adjust(p_tested, missing_as_one=True)
        frame["n_family_by"] = int(sum(v is not None for v in p_tested))
        rows.extend({str(k): v for k, v in rec.items()} for rec in frame.to_dict("records"))
    return pd.DataFrame(rows)


def _one_weighting_row(
    file: str, name: str, original: pd.DataFrame, alt: pd.DataFrame, source: str
) -> dict[str, object]:
    """One signal in one alternative file: the test, or the reason it cannot be run."""
    base: dict[str, object] = {"file": file, "signalname": name, "source_file": source}
    if name not in alt.columns:
        return {**base, "status": "missing", "reason": "signal not in file", "p_two_sided": np.nan}
    if name not in original.columns:
        raise StatsInputError(f"{name} not in the original portfolio frame")
    try:
        res = diff_in_means(original[name], alt[name])
    except StatsInputError as err:
        return {**base, "status": "not tested", "reason": str(err), "p_two_sided": np.nan}
    return {
        **base,
        "status": "tested",
        "reason": "",
        "n_common": res.n_common,
        "first_common_month": res.first_month,
        "last_common_month": res.last_month,
        "internal_gaps": res.internal_gaps,
        "lags_used": res.lags_used,
        "diff_mean_bps": res.estimate_bps,
        "se_newey_west_bps": res.se_bps,
        "t": res.t,
        "p_two_sided": res.p_two_sided,
        "ci95_low_bps": res.ci_low_bps,
        "ci95_high_bps": res.ci_high_bps,
    }


def spec_grid(spec: pd.DataFrame) -> pd.DataFrame:
    """B3: median, quartiles, range, zero count and count >= 11 by measure and correction.

    spec: the 1,944-row specification curve (needs measure, correction, n_survivors). Rows with
    correction "pooled" pool the three corrections (BY, BH, Holm) for each measure, which is the
    basis of the plan's medians of 2, 13 and 10. The other rows are one correction only.
    """
    frames = []
    for corr in ("by", "bh", "holm", "pooled"):
        sub = spec if corr == "pooled" else spec.loc[spec["correction"] == corr]
        for measure, grp in sub.groupby("measure", sort=True):
            x = grp["n_survivors"].astype(float)
            frames.append(
                {
                    "measure": measure,
                    "correction": corr,
                    "n_specs": int(x.size),
                    "median": float(x.median()),
                    "q25": float(x.quantile(0.25)),
                    "q75": float(x.quantile(0.75)),
                    "min": float(x.min()),
                    "max": float(x.max()),
                    "n_zero": int((x == 0).sum()),
                    "n_ge_11": int((x >= 11).sum()),
                }
            )
    return pd.DataFrame(frames)


def zero_by_start(spec: pd.DataFrame) -> pd.DataFrame:
    """B3: specifications with zero survivors, by sample start and correction.

    Also counts specifications that could not be tested (n_tested of zero), so an empty
    specification is shown rather than hidden. Corrections are listed separately and pooled.
    """
    zero = spec.loc[spec["n_survivors"] == 0]
    out = []
    for corr in ("by", "bh", "holm", "pooled"):
        sub = zero if corr == "pooled" else zero.loc[zero["correction"] == corr]
        for start, grp in sub.groupby("sample_start", sort=True):
            out.append(
                {
                    "correction": corr,
                    "sample_start": str(start),
                    "n_zero_specs": int(grp.shape[0]),
                    "n_specs_in_group": int(
                        spec.shape[0] if corr == "pooled" else (spec["correction"] == corr).sum()
                    ),
                }
            )
    out.append(
        {
            "correction": "all",
            "sample_start": "not testable (n_tested 0)",
            "n_zero_specs": int((spec["n_tested"] == 0).sum()),
            "n_specs_in_group": int(spec.shape[0]),
        }
    )
    return pd.DataFrame(out)
