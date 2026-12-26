"""Test-family construction from metadata only (SignalDoc plus month dates, never returns).

Windows follow PREREGISTRATION.md section 4: in-sample up to December of the sample end year,
post-sample up to December of the publication year, post-publication from the next January to
December 2023. Months are counted from the dates that actually exist for each signal, so a
gap in the data is not counted as a month. SignalDoc's Return and T-Stat columns are never read.
"""

from __future__ import annotations

import pandas as pd

from csa.data.holdout import HOLDOUT
from csa.errors import DataError
from csa.stats import windows_from_years

MIN_POST_PUB_MONTHS = 60
APPROX_BELOW_MONTHS = 120
NET_EXCLUDED_SIGNALS = ("Price", "Size", "STreversal")
SIGNALDOC_COLUMNS = {
    "Acronym": "signalname",
    "Predictability in OP": "predictability",
    "Year": "year",
    "SampleStartYear": "sample_start_year",
    "SampleEndYear": "sample_end_year",
    "Stock Weight": "stock_weight",
    "LS Quantile": "ls_quantile",
    "Quantile Filter": "quantile_filter",
    "Portfolio Period": "portfolio_period",
    "Filter": "filter",
    "Cat.Form": "cat_form",
}


def read_signaldoc_predictors(path: object, signal_type: str = "Predictor") -> pd.DataFrame:
    """Read the metadata columns of SignalDoc.csv for one ``Cat.Signal`` type.

    Return and T-Stat columns are deliberately not read (usecols). Raises DataError if a
    needed column is missing or signal names repeat.
    """
    cols = ["Cat.Signal", *SIGNALDOC_COLUMNS]
    try:
        raw = pd.read_csv(path, usecols=cols)  # type: ignore[call-overload]
    except (OSError, ValueError) as exc:
        raise DataError(f"cannot read SignalDoc {path}: {exc}") from exc
    sel = raw.loc[raw["Cat.Signal"] == signal_type].drop(columns="Cat.Signal")
    out: pd.DataFrame = sel.rename(columns=SIGNALDOC_COLUMNS).reset_index(drop=True)
    if out["signalname"].duplicated().any():
        raise DataError("SignalDoc has duplicate signal names")
    return out


def window_month_counts(
    dates: pd.Series, sample_end_year: int, publication_year: int
) -> tuple[int, int, int]:
    """Count (in_sample, post_sample, post_publication) months before the holdout.

    ``dates`` are month-end Timestamps of one signal (unique or not; duplicates count once).
    Months from January 2024 on are ignored. Raises StatsInputError if the sample ends after
    the publication year.
    """
    sample_end, pub_date = windows_from_years(sample_end_year, publication_year)
    months = pd.PeriodIndex(pd.to_datetime(dates).unique(), freq="M")
    months = months[months < HOLDOUT.first_month]
    in_sample = int((months <= sample_end.to_period("M")).sum())
    post_sample = int(
        ((months > sample_end.to_period("M")) & (months <= pub_date.to_period("M"))).sum()
    )
    post_pub = int((months > pub_date.to_period("M")).sum())
    return in_sample, post_sample, post_pub


def build_family(doc: pd.DataFrame, extent: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """One row per documented predictor with window counts and inclusion flags.

    ``doc`` comes from read_signaldoc_predictors, ``extent`` from read_signal_extent and
    ``dates`` is a (signalname, date) frame of pre-holdout LS months. Signals missing from the
    LS file get zero months and are excluded later with a reason.
    """
    ext = extent.rename(columns={"signal": "signalname"})
    out = doc.merge(
        ext[["signalname", "first_month", "last_month_pre_holdout", "n_holdout_months"]],
        on="signalname",
        how="left",
    ).rename(columns={"last_month_pre_holdout": "last_month"})
    out["in_ls_file"] = out["first_month"].notna() | out["n_holdout_months"].notna()
    out["n_holdout_months"] = out["n_holdout_months"].fillna(0).astype(int)
    out["has_holdout_months"] = out["n_holdout_months"] > 0
    by_signal = {str(k): g["date"] for k, g in dates.groupby("signalname")}
    counts = [_counts_for(r, by_signal.get(str(r.signalname))) for r in out.itertuples(index=False)]
    out[["n_in_sample_months", "n_post_sample_months", "n_post_publication_months"]] = counts
    n_post = out["n_post_publication_months"]
    out["included_h2"] = n_post >= MIN_POST_PUB_MONTHS
    out["included_net_candidate"] = (
        out["included_h2"]
        & (out["stock_weight"] == "EW")
        & ~out["signalname"].isin(NET_EXCLUDED_SIGNALS)
    )
    out["flag_approximate"] = out["included_h2"] & (n_post < APPROX_BELOW_MONTHS)
    return out


def _counts_for(row: object, dates: pd.Series | None) -> tuple[int, int, int]:
    if dates is None:
        return 0, 0, 0
    return window_month_counts(dates, int(row.sample_end_year), int(row.year))  # type: ignore[attr-defined]


def exclusion_reasons(family: pd.DataFrame) -> pd.DataFrame:
    """Rows not in the H2 family with one reason each (signalname, reason)."""
    reason = pd.Series("", index=family.index, dtype=object)
    reason[family["n_post_publication_months"] < MIN_POST_PUB_MONTHS] = (
        f"fewer than {MIN_POST_PUB_MONTHS} post-publication months before 2024"
    )
    reason[~family["in_ls_file"]] = "not in the LS portfolio file"
    bad = reason != ""
    return pd.DataFrame(
        {
            "signalname": family.loc[bad, "signalname"],
            "reason": reason[bad],
            "n_post_publication_months": family.loc[bad, "n_post_publication_months"],
        }
    ).reset_index(drop=True)
