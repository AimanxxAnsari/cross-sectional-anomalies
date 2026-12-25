"""Validation and metadata-only coverage for the long monthly anomaly-return table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csa.data.config import TableSchema
from csa.errors import SchemaError


def validate_returns_table(df: pd.DataFrame, schema: TableSchema | None = None) -> None:
    """Raise SchemaError unless ``df`` is a clean long monthly return table.

    Checks: required columns, string signal names, datetime64 month-end dates with no time part,
    float returns, no inf (and no NaN unless allowed), no duplicate (signal, date) rows.
    Returns are decimal fractions per month; this function never changes the data.
    """
    sch = schema or TableSchema()
    missing = [c for c in (sch.signal_col, sch.date_col, sch.ret_col) if c not in df.columns]
    if missing:
        raise SchemaError(f"missing required columns: {missing}")
    if df.empty:
        raise SchemaError("returns table is empty")
    _check_signal(df[sch.signal_col], sch.signal_col)
    _check_dates(df[sch.date_col], sch.date_col)
    _check_returns(df[sch.ret_col], sch)
    if df.duplicated([sch.signal_col, sch.date_col]).any():
        dup = df.loc[df.duplicated([sch.signal_col, sch.date_col], keep=False)]
        first = dup.iloc[0]
        raise SchemaError(
            f"duplicate ({sch.signal_col}, {sch.date_col}) rows, e.g. "
            f"{first[sch.signal_col]} {first[sch.date_col]:%Y-%m-%d}"
        )


def _check_signal(col: pd.Series, name: str) -> None:
    if col.isna().any():
        raise SchemaError(f"column '{name}' has missing values")
    if not (pd.api.types.is_string_dtype(col) or col.dtype == object):
        raise SchemaError(f"column '{name}' must hold strings, got {col.dtype}")


def _check_dates(col: pd.Series, name: str) -> None:
    if not pd.api.types.is_datetime64_any_dtype(col):
        raise SchemaError(f"column '{name}' must be datetime64, got {col.dtype}")
    if col.isna().any():
        raise SchemaError(f"column '{name}' has missing dates")
    if (col != col.dt.normalize()).any():
        raise SchemaError(f"column '{name}' has dates with a time component")
    bad = col[col != col + pd.offsets.MonthEnd(0)]
    if not bad.empty:
        raise SchemaError(
            f"column '{name}' must be month-end dates; {len(bad)} are not, first: "
            f"{bad.iloc[0]:%Y-%m-%d}"
        )


def _check_returns(col: pd.Series, sch: TableSchema) -> None:
    if not pd.api.types.is_float_dtype(col):
        raise SchemaError(f"column '{sch.ret_col}' must be float, got {col.dtype}")
    if np.isinf(col.to_numpy()).any():
        raise SchemaError(f"column '{sch.ret_col}' contains inf")
    if not sch.allow_nan_ret and col.isna().any():
        raise SchemaError(f"column '{sch.ret_col}' contains NaN")


def describe_coverage(df: pd.DataFrame, schema: TableSchema | None = None) -> pd.DataFrame:
    """Per-signal coverage metadata: first month, last month, months present, months missing.

    Metadata only. The return column is never read, so this cannot leak performance. Missing
    months are gaps between a signal's first and last date. Validates the table first.
    """
    sch = schema or TableSchema()
    validate_returns_table(df, sch)
    keys = df[[sch.signal_col, sch.date_col]]  # deliberately excludes the return column
    grouped = keys.groupby(sch.signal_col)[sch.date_col]
    out = pd.DataFrame(
        {
            "first_date": grouped.min(),
            "last_date": grouped.max(),
            "n_months": grouped.nunique(),
        }
    )
    span = (
        (out["last_date"].dt.year - out["first_date"].dt.year) * 12
        + (out["last_date"].dt.month - out["first_date"].dt.month)
        + 1
    )
    out["n_missing_months"] = (span - out["n_months"]).astype(int)
    return out.reset_index()
