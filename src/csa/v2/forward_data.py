"""Locked loaders for a new OSAP release: the revision window and the forward months.

Two doors, both logged before any data is returned (the same pattern as csa.data.holdout):

* load_revision_window: months up to 2025-12 only, used to compare a new release with the
  2026.10 vintage (PREREGISTRATION_v2.md section 4.3, step 2). Rows from 2026-01 on are removed
  inside the function, so a caller cannot see them by forgetting a flag.
* load_forward_months: exactly the first n balanced months from 2026-01 (n is 12, 24 or 36, one
  per look). A month is balanced when every listed signal has a return in it. Months after the
  n-th balanced month are never returned, and months before 2026-01 are never returned here.

The seal is procedural, as in v1: the data are public, the lock leaves a written trail.
If a look cannot run (too few balanced months) the loader raises before it writes the log, so a
look that cannot run burns nothing.

``read_forward_extent`` gives per-signal month counts from 2026-01 without reading any return
value, so the pool can be fixed before the forward months are opened.

Returns are decimals per month (OSAP stores percent; the v1 schema handling converts).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from csa.data.config import DataConfig, TableSchema
from csa.data.holdout import _git_commit, _git_dirty, _prepare, _read_table
from csa.data.manifest import sha256_file
from csa.data.schema import check_date_column, select_port
from csa.errors import AccessLogError, InsufficientForwardMonthsError, MissingSignalError

logger = logging.getLogger(__name__)

FORWARD_START = pd.Period("2026-01", "M")
REVISION_END = pd.Period("2025-12", "M")
LOOK_MONTHS = (12, 24, 36)
REVISION_LOG_NAME = "v2_revision_checks.jsonl"
FORWARD_LOG_NAME = "forward_unlocks.jsonl"


def log_path(cfg: DataConfig, name: str) -> Path:
    """Path of a v2 audit log, always under ``<repo_root>/logs``."""
    return cfg.repo_root / "logs" / name


def append_audit_log(path: Path, record: Mapping[str, Any]) -> None:
    """Append one sorted-key JSON line to ``path`` and fsync it. Any failure raises AccessLogError.

    The caller builds the record first and calls this before returning data, so a failed write
    means the data is never handed out.
    """
    line = json.dumps(dict(record), sort_keys=True) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise AccessLogError(
            f"access refused: could not write the audit log {path}: {exc}"
        ) from exc


def base_record(cfg: DataConfig, reason: str, file_sha256: str) -> dict[str, Any]:
    """Fields every audit line carries: UTC time, reason, git commit, dirty flag, file hash."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "git_commit": _git_commit(cfg.repo_root),
        "git_dirty": _git_dirty(cfg.repo_root),
        "file_sha256": file_sha256,
    }


def check_reason(reason: str) -> str:
    """Return the stripped reason or raise AccessLogError if it is empty or not a string."""
    if not isinstance(reason, str) or not reason.strip():
        raise AccessLogError("opening locked data needs a non-empty reason string")
    return reason.strip()


def _check_signals(signals: Sequence[str], available: set[str], path: Path) -> list[str]:
    names = list(signals)
    if not names:
        raise MissingSignalError("signals is empty")
    if len(set(names)) != len(names):
        raise MissingSignalError("signals has duplicates")
    missing = [s for s in names if s not in available]
    if missing:
        raise MissingSignalError(f"signals not in {path.name}: {missing}")
    return names


def _month_labels(months: pd.Series) -> list[str]:
    return sorted({str(m) for m in months})


def load_revision_window(
    path: Path,
    *,
    signals: Sequence[str],
    reason: str,
    data_config: DataConfig | None = None,
    schema: TableSchema | None = None,
) -> pd.DataFrame:
    """Long-short rows of ``signals`` for months up to 2025-12 only, as decimals.

    Inputs: path to a new release file (.csv or .parquet), the signal names, a non-empty reason.
    Output: a long frame (signal, date, ret columns as in the schema) with every month from
    2026-01 on removed before it is returned. A line (UTC time, reason, git commit, dirty flag,
    file sha256, signals, first and last month, month count) is appended to
    logs/v2_revision_checks.jsonl first; if that write fails nothing is returned.
    Raises MissingSignalError, AccessLogError, SchemaError, DataError.
    """
    why = check_reason(reason)
    sch = schema or TableSchema()
    cfg = data_config or DataConfig()
    df = _prepare(path, sch)
    names = _check_signals(signals, set(df[sch.signal_col]), path)
    months = df[sch.date_col].dt.to_period("M")
    keep = df[sch.signal_col].isin(names) & (months <= REVISION_END)
    out: pd.DataFrame = df.loc[keep].reset_index(drop=True)
    if out.empty:
        raise MissingSignalError(f"no months up to {REVISION_END} for the listed signals")
    labels = _month_labels(out[sch.date_col].dt.to_period("M"))
    record = base_record(cfg, why, sha256_file(path))
    record.update(
        {
            "signals": names,
            "months_first": labels[0],
            "months_last": labels[-1],
            "n_months": len(labels),
        }
    )
    append_audit_log(log_path(cfg, REVISION_LOG_NAME), record)
    logger.warning("revision window opened: %s", why)
    return out


def _read_dates(path: Path, sch: TableSchema) -> pd.DataFrame:
    """Signal, port and date columns only, long-short rows. No return value is read."""
    cols = (sch.signal_col, *((sch.port_col,) if sch.port_col else ()), sch.date_col)
    df = _read_table(path, sch, cols)
    check_date_column(df[sch.date_col], sch.date_col)
    return select_port(df, sch)


def _check_names(signals: Sequence[str]) -> list[str]:
    names = list(signals)
    if not names:
        raise MissingSignalError("signals is empty")
    if len(set(names)) != len(names):
        raise MissingSignalError("signals has duplicates")
    return names


def read_forward_extent(
    path: Path, *, signals: Sequence[str], schema: TableSchema | None = None
) -> pd.DataFrame:
    """Per-signal count of months from 2026-01 on, from dates only. No return value is read.

    Output columns: signal, n_forward_months, last_month (month-end Timestamp or NaT when the
    signal has no month from 2026-01), present (False when the release does not list the
    signal at all, for example renamed or dropped). An absent signal does not raise: it comes
    back with n_forward_months 0, last_month NaT and present False, so the pool rule can drop
    it with a reason. Used to fix pool membership before the forward months are opened.
    """
    sch = schema or TableSchema()
    df = _read_dates(path, sch)
    names = _check_names(signals)
    listed = set(df[sch.signal_col])
    months = df[sch.date_col].dt.to_period("M")
    fwd = df.loc[(months >= FORWARD_START) & df[sch.signal_col].isin(names)]
    grouped = fwd.groupby(sch.signal_col)[sch.date_col]
    out = pd.DataFrame({"n_forward_months": grouped.nunique(), "last_month": grouped.max()})
    out = out.reindex(names)
    out["n_forward_months"] = out["n_forward_months"].fillna(0).astype(int)
    out["last_month"] = pd.to_datetime(out["last_month"])
    out["present"] = [n in listed for n in names]
    out.index.name = "signal"
    result: pd.DataFrame = out.reset_index()
    return result


def release_last_month(path: Path, *, schema: TableSchema | None = None) -> pd.Period:
    """Last month (monthly Period) of any signal in the release, from dates only.

    Used as the reference for the "discontinued" rule. Any month counts, also before 2026-01.
    """
    sch = schema or TableSchema()
    df = _read_dates(path, sch)
    last: pd.Period = pd.Period(df[sch.date_col].max(), freq="M")
    return last


def balanced_month_count(
    path: Path, *, signals: Sequence[str], schema: TableSchema | None = None
) -> int:
    """Number of balanced months from 2026-01, from dates only.

    A month is balanced when every listed signal has a row in it. Months need not be
    consecutive. This is the number the look trigger of section 4.3 compares with 12, 24, 36.
    Raises MissingSignalError for an empty or duplicated list or a signal the release lacks.
    """
    sch = schema or TableSchema()
    df = _read_dates(path, sch)
    names = _check_signals(signals, set(df[sch.signal_col]), path)
    months = df[sch.date_col].dt.to_period("M")
    fwd = df.loc[(months >= FORWARD_START) & df[sch.signal_col].isin(names)]
    per_month = fwd.groupby(fwd[sch.date_col].dt.to_period("M"))[sch.signal_col].nunique()
    return int((per_month == len(names)).sum())


def balanced_forward_months(
    wide: pd.DataFrame,
) -> pd.DatetimeIndex:
    """Months (from 2026-01) in which every column of the wide panel has a return, ascending."""
    ok = wide.notna().all(axis=1)
    idx = wide.index[ok]
    return pd.DatetimeIndex(sorted(idx))


def load_forward_months(
    path: Path,
    *,
    signals: Sequence[str],
    n_months: int,
    reason: str,
    data_config: DataConfig | None = None,
    schema: TableSchema | None = None,
) -> pd.DataFrame:
    """The first ``n_months`` balanced months from 2026-01, as decimals, one column per signal.

    Inputs: path to the release, signal names (column order is kept), n_months in (12, 24, 36)
    (look 1, 2, 3), a non-empty reason. Output: a wide frame, month-end Timestamp index,
    exactly n_months rows, no NaN. A month is balanced when every listed signal has a return.
    Months before 2026-01 and months after the n-th balanced month are never returned.
    If the file has fewer than n_months balanced months, InsufficientForwardMonthsError is
    raised BEFORE anything is logged. Otherwise one line (UTC time, reason, git commit, dirty
    flag, file sha256, signals, n_months, look id, the months) is appended to
    logs/forward_unlocks.jsonl before the data is returned.
    """
    why = check_reason(reason)
    if n_months not in LOOK_MONTHS:
        raise InsufficientForwardMonthsError(
            f"n_months must be one of {LOOK_MONTHS} (look 1, 2, 3), got {n_months!r}"
        )
    sch = schema or TableSchema()
    cfg = data_config or DataConfig()
    df = _prepare(path, sch)
    names = _check_signals(signals, set(df[sch.signal_col]), path)
    months = df[sch.date_col].dt.to_period("M")
    fwd = df.loc[df[sch.signal_col].isin(names) & (months >= FORWARD_START)]
    wide = fwd.pivot_table(
        index=sch.date_col,
        columns=sch.signal_col,
        values=sch.ret_col,
        aggfunc="first",
        dropna=False,
    )
    wide = wide.reindex(columns=names).sort_index()
    good = balanced_forward_months(wide)
    if len(good) < n_months:
        raise InsufficientForwardMonthsError(
            f"look needs {n_months} balanced months from {FORWARD_START}, the file has "
            f"{len(good)}; nothing was logged and nothing was opened"
        )
    out: pd.DataFrame = wide.loc[good[:n_months]].copy()
    out.index.name = sch.date_col
    record = base_record(cfg, why, sha256_file(path))
    record.update(
        {
            "signals": names,
            "n_months": n_months,
            "look": LOOK_MONTHS.index(n_months) + 1,
            "months": [str(m.to_period("M")) for m in out.index],
        }
    )
    append_audit_log(log_path(cfg, FORWARD_LOG_NAME), record)
    logger.warning("forward months opened: %s", why)
    return out
