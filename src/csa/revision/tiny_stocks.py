"""W4 (post-registration): gross tests and decay models on value-weighted and screened files.

The five alternative OSAP portfolio files all use the same layout as the main file (port "LS"
is the long-short return, ret is in percent). Returns are read only through
``csa.revision.load_long`` (so 2024 onward is cut on read). Nothing here is a registered test.

Units: monthly decimals inside, basis points a month in the outputs (marked by name).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy import stats as sps

from csa import pipeline
from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.revision import family_table, post_publication_wide, windows_for
from csa.stats import label_windows

BPS = 1e4
ALT_DIR = "Portfolios/Full Sets Alt"
# (file name, role). The main file is run too, only as a reproduction check of the pipeline.
FILES: tuple[tuple[str, str], ...] = (
    ("PredictorAltPorts_DecilesVW.parquet", "primary"),
    ("PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet", "primary"),
    ("PredictorAltPorts_LiqScreen_Price_gt_5.parquet", "secondary"),
    ("PredictorAltPorts_LiqScreen_NYSEonly.parquet", "secondary"),
    ("PredictorAltPorts_LiqScreen_VWforce.parquet", "secondary"),
    ("PredictorPortsFull.parquet", "reference_main"),
)
BREAK_YEARS = (2001, 2003, 2005)
# R7 additions: a break after every year 1995 to 2010. The three above are already in the
# first-round rows and are not repeated.
ALL_BREAK_YEARS = tuple(range(1995, 2011))
EXTRA_BREAK_YEARS = tuple(y for y in ALL_BREAK_YEARS if y not in BREAK_YEARS)
LAST_MONTH = pd.Period("2023-12", freq="M")


def file_layout(path: Path) -> dict[str, object]:
    """Layout facts from the parquet file itself (columns and the set of ports), no returns."""
    cols = pq.ParquetFile(path).schema_arrow.names
    ports = pq.read_table(path, columns=["port"]).column("port").unique().to_pylist()
    return {
        "columns": ";".join(cols),
        "n_ports": len(ports),
        "has_LS": "LS" in ports,
    }


def h1_sample(
    long: pd.DataFrame, windows: pd.DataFrame, min_obs: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Keep anomalies with at least min_obs in-sample and post-publication months (the H1 filter).

    Returns (long, windows, names dropped).
    """
    lab = label_windows(long, windows)
    grp = lab.groupby("anomaly")
    n_post = grp["post_publication"].sum()
    n_in = grp.size() - n_post - grp["post_sample"].sum()
    keep = set(n_post.index[(n_post >= min_obs) & (n_in >= min_obs)])
    dropped = sorted(set(windows["anomaly"]) - keep)
    return (
        long[long["anomaly"].isin(keep)].reset_index(drop=True),
        windows[windows["anomaly"].isin(keep)].reset_index(drop=True),
        dropped,
    )


def gross_tests(
    long: pd.DataFrame, family: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Gross post-publication mean tests with BY within the file's own set of signals.

    Returns (table, signals missing from the file, signals with fewer than 60 months).
    """
    names = family["signalname"].tolist()
    present = set(long["anomaly"])
    missing = [n for n in names if n not in present]
    have = [n for n in names if n in present]
    windows = windows_for(have, family)
    wide = post_publication_wide(long, windows)
    table = family_table(wide)
    return table, missing, list(table.attrs["excluded"])


def survivor_status(
    table: pd.DataFrame, missing: Sequence[str], short: Sequence[str], registered: Sequence[str]
) -> pd.DataFrame:
    """Per registered survivor: yes, no, missing (not in file) or too_short (under 60 months)."""
    rejected = set(table.loc[table["reject_by"].astype(bool), "signalname"])
    tested = set(table["signalname"])
    rows = []
    for name in registered:
        if name in set(missing):
            status = "missing"
        elif name in set(short) or name not in tested:
            status = "too_short"
        else:
            status = "yes" if name in rejected else "no"
        rows.append({"signalname": name, "status": status})
    return pd.DataFrame(rows)


def _absorb(
    values: np.ndarray, codes: Sequence[np.ndarray], tol: float = 1e-10, max_iter: int = 500
) -> np.ndarray:
    """Remove group means for several factors by alternating projections (columns of values)."""
    x = values.astype(float).copy()
    sizes = [int(c.max()) + 1 for c in codes]
    counts = [np.bincount(c, minlength=s).astype(float) for c, s in zip(codes, sizes, strict=True)]
    for _ in range(max_iter):
        change = 0.0
        for c, s, n in zip(codes, sizes, counts, strict=True):
            for j in range(x.shape[1]):
                mean = np.bincount(c, weights=x[:, j], minlength=s) / n
                x[:, j] -= mean[c]
                change = max(change, float(np.abs(mean).max()))
        if change < tol:
            return x
    raise StatsInputError("fixed-effect demeaning did not converge")


def pooled_fit(
    lab: pd.DataFrame,
    *,
    break_year: int | None = None,
    fixed_effects: str = "none",
    clustering: str = "month",
) -> dict[str, float]:
    """Pooled decay regression of ret on post_sample, post_publication (and a break dummy).

    lab: output of label_windows (anomaly, month, ret, post_sample, post_publication).
    fixed_effects: "none" (one constant, as registered), "both" (anomaly and month effects,
    removed by alternating projections, so no constant), "anomaly" (anomaly effects only,
    no constant). clustering: "month" or "two-way"
    (month and anomaly). p-values are one-sided for the post_publication coefficient below zero
    from a Student t with clusters minus one degrees of freedom. Coefficients in decimals.
    """
    if fixed_effects not in ("none", "anomaly", "both"):
        raise StatsInputError(f"unknown fixed_effects {fixed_effects!r}")
    cols = ["post_sample", "post_publication"]
    x = lab[cols].astype(float)
    if break_year is not None:
        x["calendar_break"] = (lab["month"] > pd.Period(f"{break_year}-12", freq="M")).astype(float)
    months = pd.factorize(lab["month"])[0]
    anomalies = pd.factorize(lab["anomaly"])[0]
    y = lab["ret"].to_numpy(dtype=float)
    if fixed_effects in ("both", "anomaly"):
        groups_fe = [months, anomalies] if fixed_effects == "both" else [anomalies]
        stacked = _absorb(np.column_stack([y, x.to_numpy()]), groups_fe)
        y = stacked[:, 0]
        if np.linalg.matrix_rank(stacked[:, 1:], tol=1e-8) < stacked.shape[1] - 1:
            raise StatsInputError("regressors are collinear with the fixed effects")
        x = pd.DataFrame(stacked[:, 1:], columns=list(x.columns))
        design = x
    else:
        design = sm.add_constant(x, has_constant="add")
    groups: np.ndarray = months
    n_clusters = int(months.max()) + 1
    if clustering == "two-way":
        groups = np.column_stack([months, anomalies])
        n_clusters = min(n_clusters, int(anomalies.max()) + 1)
    elif clustering != "month":
        raise StatsInputError(f"unknown clustering {clustering!r}")
    fit = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": groups})
    out: dict[str, float] = {"n_obs": float(len(y)), "n_clusters": float(n_clusters)}
    for name in design.columns:
        if name == "const":
            continue
        t = float(fit.tvalues[name])
        out[f"{name}_coef"] = float(fit.params[name])
        out[f"{name}_se"] = float(fit.bse[name])
        out[f"{name}_t"] = t
        out[f"{name}_p_less"] = float(sps.t.cdf(t, df=n_clusters - 1))
    return out


def _row(
    file: str,
    model: str,
    clustering: str,
    fit: dict[str, float],
    n_anom: int,
    break_year: int | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "file": file,
        "model": model,
        "break_year": break_year if break_year is not None else "",
        "clustering": clustering,
        "post_publication_bps": fit["post_publication_coef"] * BPS,
        "se_bps": fit["post_publication_se"] * BPS,
        "t": fit["post_publication_t"],
        "p_less": fit["post_publication_p_less"],
        "n_obs": int(fit["n_obs"]),
        "n_clusters": int(fit["n_clusters"]),
        "n_anomalies": n_anom,
    }
    brk = "calendar_break"
    row["break_coef_bps"] = fit[f"{brk}_coef"] * BPS if f"{brk}_coef" in fit else np.nan
    row["break_t"] = fit.get(f"{brk}_t", np.nan)
    return row


def decay_models(file: str, long: pd.DataFrame, family: pd.DataFrame) -> pd.DataFrame:
    """Model 1, model 3 (both fixed effects) and the 2001, 2003, 2005 breaks on one file.

    The H1 filter (12 months in-sample and post-publication) is applied within the file.
    Model 1 comes from csa.pipeline.decay_test; model_1_check re-estimates it with pooled_fit
    to show the two routes agree.
    """
    have = [n for n in family["signalname"] if n in set(long["anomaly"])]
    windows = windows_for(have, family)
    long = long[long["anomaly"].isin(have)]
    long, windows, _ = h1_sample(long, windows, REGISTERED.decay_min_obs)
    n_anom = int(windows.shape[0])
    lab = label_windows(long, windows)
    rows = []
    res = pipeline.decay_test(long, windows, REGISTERED).pooled
    rows.append(
        {
            "file": file,
            "model": "1_registered",
            "break_year": "",
            "clustering": "month",
            "post_publication_bps": res.post_publication * BPS,
            "se_bps": res.post_publication_se * BPS,
            "t": res.post_publication_t,
            "p_less": res.post_publication_p,
            "n_obs": res.n_obs,
            "n_clusters": int(res.df) + 1,
            "n_anomalies": n_anom,
            "break_coef_bps": np.nan,
            "break_t": np.nan,
        }
    )
    rows.append(_row(file, "1_check_pooled_fit", "month", pooled_fit(lab), n_anom))
    for clustering in ("month", "two-way"):
        fit = pooled_fit(lab, fixed_effects="both", clustering=clustering)
        rows.append(_row(file, "3_both_fixed_effects", clustering, fit, n_anom))
    for year in BREAK_YEARS:
        rows.append(
            _row(file, "4_calendar_break", "month", pooled_fit(lab, break_year=year), n_anom, year)
        )
    rows += _extra_rows(file, lab, n_anom)
    return pd.DataFrame(rows)


def _extra_rows(file: str, lab: pd.DataFrame, n_anom: int) -> list[dict[str, object]]:
    """R7 additions: anomaly fixed effects (both clusterings) and the remaining break years."""
    rows = []
    for clustering in ("month", "two-way"):
        fit = pooled_fit(lab, fixed_effects="anomaly", clustering=clustering)
        rows.append(_row(file, "3a_anomaly_fixed_effects", clustering, fit, n_anom))
    for year in EXTRA_BREAK_YEARS:
        rows.append(
            _row(file, "4_calendar_break", "month", pooled_fit(lab, break_year=year), n_anom, year)
        )
    return rows


_NEW_COLS = [
    "file",
    "role",
    "signalname",
    "estimate_bps",
    "t",
    "p_by",
    "registered_estimate_bps",
    "registered_t",
    "registered_p_by",
]


def new_survivors(
    table: pd.DataFrame, h2: pd.DataFrame, registered: Sequence[str], file: str, role: str
) -> pd.DataFrame:
    """BY survivors in this file that are not among the registered survivors, by name.

    table: output of gross_tests (estimate_bps, t, p_by, reject_by). h2: results/h2_gross.csv
    (mean_bps, t, p_by per signal). Returns one row per new survivor with the file's numbers and
    the same signal's registered numbers. Basis points a month.
    """
    is_new = table["reject_by"].astype(bool) & ~table["signalname"].isin(set(registered))
    hit = table.loc[is_new.to_numpy()]
    reg = h2.set_index("signalname")[["mean_bps", "t", "p_by"]].to_dict("index")
    rows = []
    for r in hit.itertuples():
        base = reg.get(r.signalname)
        rows.append(
            {
                "file": file,
                "role": role,
                "signalname": r.signalname,
                "estimate_bps": r.estimate_bps,
                "t": r.t,
                "p_by": r.p_by,
                "registered_estimate_bps": np.nan if base is None else base["mean_bps"],
                "registered_t": np.nan if base is None else base["t"],
                "registered_p_by": np.nan if base is None else base["p_by"],
            }
        )
    return pd.DataFrame(rows, columns=_NEW_COLS).sort_values("signalname", ignore_index=True)


def count_row(
    file: str,
    role: str,
    table: pd.DataFrame,
    missing: Sequence[str],
    short: Sequence[str],
    registered: Sequence[str],
) -> dict[str, object]:
    """One row of counts. Missing and too-short signals are kept apart from tested-not-rejected."""
    status = survivor_status(table, missing, short, registered)["status"]
    survivors = set(table.loc[table["reject_by"].astype(bool), "signalname"])
    return {
        "file": file,
        "role": role,
        "n_tested": len(table),
        "n_by_survivors": len(survivors),
        "n_registered": len(registered),
        "registered_testable": int(status.isin(["yes", "no"]).sum()),
        "registered_survive": int((status == "yes").sum()),
        "registered_tested_not_rejected": int((status == "no").sum()),
        "registered_missing": int((status == "missing").sum()),
        "registered_too_short": int((status == "too_short").sum()),
        "n_new_survivors": len(survivors - set(registered)),
    }


def check_cut(long: pd.DataFrame) -> str:
    """Last month in the data, which must be 2023-12 or earlier. Raises if later."""
    last = long["month"].max()
    if last > LAST_MONTH:
        raise StatsInputError(f"data run past 2023-12: {last}")
    return str(last)
