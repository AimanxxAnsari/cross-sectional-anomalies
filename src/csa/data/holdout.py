"""The sealed holdout: which months are locked, and the only two doors to the return data.

Design notes (see docs/conventions.md for the project conventions):

* The holdout is January 2024 to December 2025 inclusive (24 months).
* The seal is procedural, not cryptographic. The underlying data is public, so anyone can
  download it and look. The lock exists to stop us from peeking by accident and to leave a
  written trail of every deliberate look. It cannot stop a determined person.
* 24 months has very little power for any single anomaly, so holdout tests must be pooled
  across signals. Do not read holdout results one signal at a time.
* The lock is fixed in code: the loaders take no holdout parameter, so a caller cannot move
  the boundary. To change the holdout, change HOLDOUT in this file and the conventions doc.
* Months after December 2025 are treated as part of the locked region (anything from
  2024-01 onward is locked). They are never returned by either loader. They are post-holdout
  and are dropped, with a log message, so they cannot be used as extra tuning data either.

Filtering happens inside the loaders before a DataFrame is returned, so a caller cannot see
locked rows by forgetting to check a flag.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from csa.data.config import DataConfig, TableSchema
from csa.data.manifest import sha256_file
from csa.data.schema import check_date_column, select_port, validate_returns_table
from csa.errors import DataError, HoldoutLockedError, SchemaError

logger = logging.getLogger(__name__)

GIT_TIMEOUT_SECONDS = 5
META_EXTRA_COLUMNS = ("Nlong", "Nshort")
PERCENT_PER_UNIT = 100.0


@dataclass(frozen=True)
class HoldoutConfig:
    """First and last sealed months, inclusive, as monthly periods."""

    first_month: pd.Period = pd.Period("2024-01", "M")  # noqa: RUF009
    last_month: pd.Period = pd.Period("2025-12", "M")  # noqa: RUF009


# One fixed constant. Loaders deliberately do not accept another HoldoutConfig.
HOLDOUT = HoldoutConfig()


def _read_table_raw(
    path: Path, schema: TableSchema, columns: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Read a CSV or parquet file, optionally only some columns. Private: no lock applied.

    Parquet uses column projection and CSV uses ``usecols``, so unrequested columns are never
    loaded. Raises DataError.
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            usecols = None if columns is None else list(columns)
            return pd.read_csv(path, usecols=usecols, parse_dates=[schema.date_col])
        if suffix == ".parquet":
            # OSAP stores dates as date32; date_as_object=False gives datetime64 instead of
            # python date objects, which the schema checks would reject.
            frame: pd.DataFrame = pq.read_table(
                path, columns=None if columns is None else list(columns)
            ).to_pandas(date_as_object=False)
            return frame
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    raise DataError(f"unsupported file type {suffix!r}, use .csv or .parquet")


def _read_table(
    path: Path, schema: TableSchema, columns: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Read a table (see _read_table_raw) and snap dates to calendar month ends if configured."""
    df = _read_table_raw(path, schema, columns)
    col = schema.date_col
    if (
        schema.snap_to_month_end
        and col in df.columns
        and pd.api.types.is_datetime64_any_dtype(df[col])
    ):
        df[col] = df[col].dt.normalize() + pd.offsets.MonthEnd(0)
    return df


def _prepare(path: Path, schema: TableSchema) -> pd.DataFrame:
    """Read, filter to one port, validate, and convert returns to decimals."""
    raw = _read_table(path, schema)
    df = select_port(raw, schema).copy()
    validate_returns_table(df, schema)
    if schema.ret_unit == "percent":
        df[schema.ret_col] = df[schema.ret_col] / PERCENT_PER_UNIT
    return df


def _months(df: pd.DataFrame, schema: TableSchema) -> pd.Series:
    months: pd.Series = df[schema.date_col].dt.to_period("M")
    return months


def load_returns(
    path: Path,
    *,
    schema: TableSchema | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Load monthly returns strictly before the holdout, as decimals for one portfolio.

    ``start`` and ``end`` are optional months like "2010-01" (inclusive). With no ``end`` the
    result is silently cut at the month before the holdout and the number of dropped rows is
    logged. An explicit ``start`` or ``end`` inside or after the holdout raises
    HoldoutLockedError. The schema's port filter (default "LS") and percent-to-decimal
    conversion are applied here; uniqueness is checked after the port filter.
    """
    sch = schema or TableSchema()
    for label, value in (("start", start), ("end", end)):
        if value is not None and pd.Period(value, "M") >= HOLDOUT.first_month:
            raise HoldoutLockedError(
                f"{label}={value} reaches the sealed holdout ({HOLDOUT.first_month} onward); "
                "use load_holdout_returns(reason=...) for a logged unlock"
            )
    df = _prepare(path, sch)
    months = _months(df, sch)
    dropped = int((months >= HOLDOUT.first_month).sum())
    if dropped:
        logger.info("dropped %d rows from %s onward (holdout lock)", dropped, HOLDOUT.first_month)
    keep = months < HOLDOUT.first_month
    if start is not None:
        keep &= months >= pd.Period(start, "M")
    if end is not None:
        keep &= months <= pd.Period(end, "M")
    return df.loc[keep].reset_index(drop=True)


def read_ports_meta(
    path: Path,
    *,
    schema: TableSchema | None = None,
    columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Read portfolio metadata (default signalname, port, date, Nlong, Nshort), never returns.

    Only the requested columns are read from disk (parquet projection, CSV usecols), so the
    return column is never loaded; asking for it raises SchemaError. Rows from the holdout
    start onward are dropped. No port filter is applied: all ports are returned.
    """
    sch = schema or TableSchema()
    base = (sch.signal_col, *((sch.port_col,) if sch.port_col else ()), sch.date_col)
    cols = columns if columns is not None else (*base, *META_EXTRA_COLUMNS)
    if sch.ret_col in cols:
        raise SchemaError(f"read_ports_meta cannot return the '{sch.ret_col}' column")
    if sch.date_col not in cols:
        raise SchemaError(f"columns must include the date column '{sch.date_col}'")
    df = _read_table(path, sch, cols)
    check_date_column(df[sch.date_col], sch.date_col)
    return df.loc[_months(df, sch) < HOLDOUT.first_month].reset_index(drop=True)


def read_signal_extent(path: Path, *, schema: TableSchema | None = None) -> pd.DataFrame:
    """Per-signal month counts for one portfolio, including how many months sit in the holdout.

    Reads only the signal, port and date columns (parquet projection), so no return value is
    loaded and no holdout row is returned. Output columns: signal, ``first_month``,
    ``last_month_pre_holdout`` (both month-end Timestamps, pre-holdout months only), ``n_months``
    (pre-holdout months), ``n_holdout_months`` (months in 2024-01 to 2025-12, a count only) and
    ``has_holdout_months``. A signal with only holdout months has NaT for the first two.
    """
    sch = schema or TableSchema()
    cols = (sch.signal_col, *((sch.port_col,) if sch.port_col else ()), sch.date_col)
    df = _read_table(path, sch, cols)
    check_date_column(df[sch.date_col], sch.date_col)
    df = select_port(df, sch)
    months = _months(df, sch)
    pre = df.loc[months < HOLDOUT.first_month]
    held = df.loc[(months >= HOLDOUT.first_month) & (months <= HOLDOUT.last_month)]
    grouped = pre.groupby(sch.signal_col)[sch.date_col]
    out = pd.DataFrame(
        {
            "first_month": grouped.min(),
            "last_month_pre_holdout": grouped.max(),
            "n_months": grouped.nunique(),
        }
    )
    counts = held.groupby(sch.signal_col)[sch.date_col].nunique()
    out = out.join(counts.rename("n_holdout_months"), how="outer")
    out["n_months"] = out["n_months"].fillna(0).astype(int)
    out["n_holdout_months"] = out["n_holdout_months"].fillna(0).astype(int)
    out["has_holdout_months"] = out["n_holdout_months"] > 0
    out.index.name = "signal"
    return out.reset_index()


def load_holdout_returns(
    path: Path,
    *,
    reason: str,
    schema: TableSchema | None = None,
    data_config: DataConfig | None = None,
) -> pd.DataFrame:
    """Unlock and return ONLY the holdout months (2024-01 to 2025-12), as decimals.

    ``reason`` must be a non-empty string. One JSON line (reason, months, git commit, dirty
    flag, sha256 of the file) is appended to the unlock log before any data is returned; if the
    log write fails this raises and returns nothing. A file with no holdout months is refused.
    Rows after the holdout end are dropped and never returned. Raises HoldoutLockedError.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise HoldoutLockedError("unlocking the holdout needs a non-empty reason string")
    sch = schema or TableSchema()
    cfg = data_config or DataConfig()
    df = _prepare(path, sch)
    months = _months(df, sch)
    out = df.loc[(months >= HOLDOUT.first_month) & (months <= HOLDOUT.last_month)]
    out = out.reset_index(drop=True)
    if out.empty:
        raise HoldoutLockedError(f"{path} has no months in the holdout; nothing to unlock")
    returned = sorted({str(m) for m in _months(out, sch)})
    _append_unlock_log(cfg, reason.strip(), returned, sha256_file(path))
    return out


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def _git_commit(repo_root: Path) -> str | None:
    out = _git(repo_root, "rev-parse", "HEAD")
    return (out.strip() or None) if out is not None else None


def _git_dirty(repo_root: Path) -> bool | None:
    """True if the working tree has uncommitted changes, None if git cannot say."""
    out = _git(repo_root, "status", "--porcelain")
    return None if out is None else bool(out.strip())


def _append_unlock_log(cfg: DataConfig, reason: str, months: list[str], file_sha256: str) -> None:
    """Append one JSON line (fsynced). Any failure becomes HoldoutLockedError."""
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "git_commit": _git_commit(cfg.repo_root),
        "git_dirty": _git_dirty(cfg.repo_root),
        "file_sha256": file_sha256,
        "months": months,
    }
    line = json.dumps(record, sort_keys=True) + "\n"
    try:
        cfg.holdout_log_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg.holdout_log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise HoldoutLockedError(
            f"holdout unlock refused: could not write the audit log {cfg.holdout_log_path}: {exc}"
        ) from exc
    logger.warning("holdout unlocked: %s", reason)
