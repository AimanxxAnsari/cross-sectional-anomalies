"""International check I1 and I2 on Jensen-Kelly-Pedersen (JKP) factor returns.

Derived tables must carry the attribution "derived from JKP Global Factor Data, CC BY-NC 4.0,
Jensen, Kelly and Pedersen (2023)". JKP files are never committed.

Assumed JKP file layout (the documented one; every column name is a config field, so a real
file that differs fails loudly with a SchemaError instead of a quiet wrong number): columns
location, name, freq, weighting, direction, n_countries, date, ret (checked against the real
world_ex_us monthly vw_cap file downloaded 2026-12-26). ``ret`` is a
monthly long-short factor return in decimals (USD), already oriented by ``direction``, so a
positive mean means the factor earned what the original paper found. ``date`` is a month date.

Window: the loader returns months up to 2025-12 only (rows later than that are removed before
return, after a line is written to logs/jkp_access.jsonl). Per signal the I1 window runs from
max(January after the US publication year, the signal's first JKP month) to 2025-12.

I1: gate first. The equal-weighted pool of the signals over their balanced window months gets a
one-sided Newey-West t-test (lags floor(4 (T/100)^(2/9)), Bartlett kernel, Student t with T - 1
df) at 5%. Only if the gate rejects, Holm over the per-signal one-sided Newey-West tests at 5%
counts as a rejection. Everything is reported either way.
I2 (descriptive): per signal, mean monthly return before publication (months after the original
sample end year up to the publication year) minus the mean after, ex-US, in basis points.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from csa.data.config import DataConfig
from csa.data.manifest import sha256_file
from csa.errors import DataError, MissingSignalError, SchemaError, StatsInputError
from csa.stats import holm, newey_west_mean
from csa.v2.forward_data import append_audit_log, base_record, check_reason, log_path

logger = logging.getLogger(__name__)

JKP_END = pd.Period("2025-12", "M")
JKP_LOG_NAME = "jkp_access.jsonl"
JKP_MAP: dict[str, str] = {
    "STreversal": "ret_1_0",
    "EarningsSurprise": "niq_su",
    "Tax": "pi_nix",
    "DivYieldST": "div12m_me",
}
ATTRIBUTION = "derived from JKP Global Factor Data, CC BY-NC 4.0, Jensen, Kelly and Pedersen (2023)"
PERIODS = 12
BPS = 1e4
MIN_PRE_MONTHS = 24
ALPHA = 0.05


@dataclass(frozen=True)
class JkpSchema:
    """Column names of a JKP factor file. Change a field if the real file differs.

    freq_value, when not None, keeps only rows whose freq column equals it. n_countries is a
    required column but unused in the analysis.
    """

    location_col: str = "location"
    name_col: str = "name"
    freq_col: str = "freq"
    weighting_col: str = "weighting"
    direction_col: str = "direction"
    count_col: str = "n_countries"
    date_col: str = "date"
    ret_col: str = "ret"
    freq_value: str | None = None

    def required(self) -> tuple[str, ...]:
        """All column names a file must have."""
        return (
            self.location_col,
            self.name_col,
            self.freq_col,
            self.weighting_col,
            self.direction_col,
            self.count_col,
            self.date_col,
            self.ret_col,
        )


def _read_jkp(path: Path, sch: JkpSchema) -> pd.DataFrame:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            frame = pd.read_csv(path)
        elif suffix == ".parquet":
            frame = pq.read_table(path).to_pandas(date_as_object=False)
        else:
            raise DataError(f"unsupported file type {suffix!r}, use .csv or .parquet")
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    missing = [c for c in sch.required() if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"{path.name} is missing JKP columns {missing}; found {list(frame.columns)}. "
            "Set the names in JkpSchema if the file layout changed."
        )
    return frame


def _clean_jkp(frame: pd.DataFrame, sch: JkpSchema, region: str, weighting: str) -> pd.DataFrame:
    sel = (frame[sch.location_col].astype(str) == region) & (
        frame[sch.weighting_col].astype(str) == weighting
    )
    if sch.freq_value is not None:
        sel &= frame[sch.freq_col].astype(str) == sch.freq_value
    df = frame.loc[sel].copy()
    if df.empty:
        raise SchemaError(f"no rows for location {region!r}, weighting {weighting!r}")
    try:
        dates = pd.to_datetime(df[sch.date_col])
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"column '{sch.date_col}' is not parseable as dates: {exc}") from exc
    df[sch.date_col] = dates.dt.normalize() + pd.offsets.MonthEnd(0)
    if not pd.api.types.is_numeric_dtype(df[sch.ret_col]):
        raise SchemaError(f"column '{sch.ret_col}' must be numeric, got {df[sch.ret_col].dtype}")
    df[sch.ret_col] = df[sch.ret_col].astype(float)
    if np.isinf(df[sch.ret_col].to_numpy()).any():
        raise SchemaError(f"column '{sch.ret_col}' contains inf")
    dup = df.duplicated([sch.name_col, sch.date_col], keep=False)
    if dup.any():
        first = df.loc[dup].iloc[0]
        raise SchemaError(
            f"duplicate ({sch.name_col}, {sch.date_col}) rows, e.g. "
            f"{first[sch.name_col]} {first[sch.date_col]:%Y-%m-%d}"
        )
    return df


def load_jkp_factor(
    path: Path,
    *,
    factors: Sequence[str],
    region: str = "world_ex_us",
    weighting: str = "vw_cap",
    reason: str,
    data_config: DataConfig | None = None,
    schema: JkpSchema | None = None,
) -> pd.DataFrame:
    """Monthly factor returns for ``factors`` up to 2025-12 only, as decimals (USD).

    Inputs: path to a JKP file (.csv or .parquet), JKP factor names, the region (location
    column, default world_ex_us), the weighting (default vw_cap), a non-empty reason.
    Output: a long frame with columns name, date (month end), ret, direction,
    n_countries, sorted by name and date. Rows after 2025-12 are removed before return. A line
    (UTC time, reason, git commit, dirty flag, file sha256, factors, region, weighting, months)
    is written to logs/jkp_access.jsonl first. Raises SchemaError (layout), MissingSignalError
    (a factor is absent), AccessLogError.
    """
    why = check_reason(reason)
    sch = schema or JkpSchema()
    cfg = data_config or DataConfig()
    names = list(factors)
    if not names or len(set(names)) != len(names):
        raise MissingSignalError("factors must be a non-empty list without duplicates")
    df = _clean_jkp(_read_jkp(path, sch), sch, region, weighting)
    absent = [f for f in names if f not in set(df[sch.name_col])]
    if absent:
        raise MissingSignalError(f"factors not in {path.name} for {region}/{weighting}: {absent}")
    months = df[sch.date_col].dt.to_period("M")
    keep = df[sch.name_col].isin(names) & (months <= JKP_END) & df[sch.ret_col].notna()
    cols = [
        sch.name_col,
        sch.date_col,
        sch.ret_col,
        sch.direction_col,
        sch.count_col,
    ]
    out: pd.DataFrame = (
        df.loc[keep, cols].sort_values([sch.name_col, sch.date_col]).reset_index(drop=True)
    )
    out.columns = ["name", "date", "ret", "direction", "n_countries"]
    if out.empty:
        raise MissingSignalError("no months up to 2025-12 for the listed factors")
    labels = sorted({str(m) for m in out["date"].dt.to_period("M")})
    record = base_record(cfg, why, sha256_file(path))
    record.update(
        {
            "factors": names,
            "region": region,
            "weighting": weighting,
            "months_first": labels[0],
            "months_last": labels[-1],
            "n_months": len(labels),
        }
    )
    append_audit_log(log_path(cfg, JKP_LOG_NAME), record)
    logger.warning("JKP data opened: %s", why)
    return out


def wide_by_osap(returns: pd.DataFrame, mapping: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Months by OSAP-signal wide frame from load_jkp_factor output, columns in mapping order."""
    mp = dict(JKP_MAP if mapping is None else mapping)
    wide = returns.pivot_table(
        index="date", columns="name", values="ret", aggfunc="first", dropna=False
    )
    absent = [j for j in mp.values() if j not in wide.columns]
    if absent:
        raise MissingSignalError(f"JKP factors missing from the returns: {absent}")
    out: pd.DataFrame = wide[list(mp.values())].copy()
    out.columns = pd.Index(list(mp.keys()))
    return out.sort_index()


def i1_window(first_jkp_month: pd.Period, publication_year: int) -> tuple[pd.Period, pd.Period]:
    """(start, end) of a signal's I1 window: max(January after publication, first JKP month)."""
    start = max(pd.Period(f"{int(publication_year) + 1}-01", "M"), first_jkp_month)
    return start, JKP_END


def _window(series: pd.Series, start: pd.Period, end: pd.Period) -> pd.Series:
    s = series.dropna()
    idx = pd.DatetimeIndex(s.index).to_period("M")
    return s.loc[(idx >= start) & (idx <= end)]


def _nw_greater(x: np.ndarray) -> tuple[float, float, float, int, int]:
    nw = newey_west_mean(x, PERIODS, alternative="greater", distribution="t")
    return nw.mean, nw.t, nw.p_value, nw.lags, nw.n


@dataclass(frozen=True)
class I1Result:
    """I1 outcome. ``signals`` has one row per signal, ``pool`` the equal-weighted pool.

    signals columns: signal, window_start, window_end, n_months, mean_bps, nw_t, p, lags,
    p_holm (Holm-adjusted over the signals), holm_significant (adjusted p <= alpha),
    reject (gate passed AND holm_significant). pool columns: n_months, mean_bps, nw_t, p, lags.
    gate_reject is the pool test at alpha. n_positive counts signals with a positive mean.
    """

    signals: pd.DataFrame
    pool: Mapping[str, float]
    gate_reject: bool
    n_reject: int
    n_positive: int
    alpha: float = ALPHA
    note: str = field(default=ATTRIBUTION)


def run_i1(
    returns: pd.DataFrame, publication_year: Mapping[str, int], *, alpha: float = ALPHA
) -> I1Result:
    """Gate-then-Holm I1 test on a months-by-signal frame of ex-US returns (decimals).

    Inputs: returns (month-end Timestamp index, one column per OSAP signal, NaN where missing),
    publication_year per signal (from SignalDoc Year via results/family.csv), alpha (default
    0.05). Output: an I1Result. Raises StatsInputError if a window has fewer than 8 months.
    """
    rows = []
    windowed: dict[str, pd.Series] = {}
    for name in returns.columns:
        col = returns[name].dropna()
        if col.empty:
            raise StatsInputError(f"{name} has no ex-US returns")
        first = pd.DatetimeIndex(col.index).to_period("M").min()
        start, end = i1_window(first, publication_year[name])
        w = _window(col, start, end)
        windowed[name] = w
        mean, t, p, lags, n = _nw_greater(w.to_numpy())
        rows.append(
            {
                "signal": name,
                "window_start": str(start),
                "window_end": str(end),
                "n_months": n,
                "mean_bps": mean * BPS,
                "nw_t": t,
                "p": p,
                "lags": lags,
            }
        )
    sig = pd.DataFrame(rows)
    panel = pd.concat(windowed, axis=1, sort=True).dropna(how="any")
    pmean, pt, pp, plags, pn = _nw_greater(panel.mean(axis=1).to_numpy())
    pool = {"n_months": pn, "mean_bps": pmean * BPS, "nw_t": pt, "p": pp, "lags": plags}
    gate = bool(pp <= alpha)
    adj = holm(sig["p"].to_numpy(), q=alpha)
    sig["p_holm"] = adj.adjusted
    sig["holm_significant"] = adj.reject
    sig["reject"] = sig["holm_significant"] & gate
    return I1Result(
        signals=sig,
        pool=pool,
        gate_reject=gate,
        n_reject=int(sig["reject"].sum()),
        n_positive=int((sig["mean_bps"] > 0).sum()),
        alpha=alpha,
    )


def run_i2(
    returns: pd.DataFrame,
    publication_year: Mapping[str, int],
    sample_end_year: Mapping[str, int],
    us_table: pd.DataFrame,
    *,
    min_pre_months: int = MIN_PRE_MONTHS,
) -> pd.DataFrame:
    """Descriptive I2: ex-US mean before publication minus after, beside the US figures.

    Inputs: ex-US months-by-signal returns (decimals), publication and sample end years per
    signal, and the v1 table results/h1_decay_per_anomaly.csv (columns signalname,
    in_sample_mean, post_sample, post_publication, in decimals). In that table post_sample and
    post_publication are regression coefficients, the change from the in-sample mean, so the US
    window means are in_sample_mean plus each coefficient. Output columns: signal, n_pre, n_post,
    exus_pre_bps, exus_post_bps, exus_diff_bps (pre minus post, NaN with exus_reason when the
    pre window has fewer than min_pre_months months), us_pre_bps, us_post_bps, us_diff_bps,
    source. No test is run.
    """
    # Only these numeric columns are needed; the v1 table also has text columns.
    us_cols = us_table.set_index("signalname")[
        ["in_sample_mean", "post_sample", "post_publication"]
    ]
    us_rec = {
        str(k): {str(c): float(v) for c, v in row.items()}
        for k, row in us_cols.to_dict("index").items()
    }
    rows = []
    for name in returns.columns:
        col = returns[name].dropna()
        idx = pd.DatetimeIndex(col.index).to_period("M")
        pre = col.loc[
            (idx >= pd.Period(f"{int(sample_end_year[name]) + 1}-01", "M"))
            & (idx <= pd.Period(f"{int(publication_year[name])}-12", "M"))
        ]
        post = col.loc[
            (idx >= pd.Period(f"{int(publication_year[name]) + 1}-01", "M")) & (idx <= JKP_END)
        ]
        ok = len(pre) >= min_pre_months and len(post) > 0
        reason = (
            "" if ok else f"ex-US pre-publication window has {len(pre)} months (< {min_pre_months})"
        )
        if len(pre) >= min_pre_months and len(post) == 0:
            reason = "no ex-US post-publication months"
        pre_bps = float(pre.mean()) * BPS if len(pre) else np.nan
        post_bps = float(post.mean()) * BPS if len(post) else np.nan
        us_pre = us_post = np.nan
        if name in us_rec:
            rec = us_rec[name]
            # Coefficients are changes from the in-sample mean, not means themselves.
            us_pre = (rec["in_sample_mean"] + rec["post_sample"]) * BPS
            us_post = (rec["in_sample_mean"] + rec["post_publication"]) * BPS
        rows.append(
            {
                "signal": name,
                "n_pre": len(pre),
                "n_post": len(post),
                "exus_pre_bps": pre_bps,
                "exus_post_bps": post_bps,
                "exus_diff_bps": pre_bps - post_bps if ok else np.nan,
                "exus_reason": reason,
                "us_pre_bps": us_pre,
                "us_post_bps": us_post,
                "us_diff_bps": us_pre - us_post,
                "source": ATTRIBUTION,
            }
        )
    return pd.DataFrame(rows)
