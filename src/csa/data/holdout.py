"""The sealed holdout: which months are locked, and the only two doors to the return data.

Design notes (see docs/conventions.md for the project conventions):

* The holdout is January 2024 to December 2025 inclusive (24 months).
* The seal is procedural, not cryptographic. The underlying data is public, so anyone can
  download it and look. The lock exists to stop us from peeking by accident and to leave a
  written trail of every deliberate look. It cannot stop a determined person.
* 24 months has very little power for any single anomaly, so holdout tests must be pooled
  across signals. Do not read holdout results one signal at a time.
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

from csa.data.config import DataConfig, TableSchema
from csa.data.schema import validate_returns_table
from csa.errors import DataError, HoldoutLockedError

logger = logging.getLogger(__name__)

GIT_TIMEOUT_SECONDS = 5


HOLDOUT_FIRST = pd.Period("2024-01", "M")
HOLDOUT_LAST = pd.Period("2025-12", "M")


@dataclass(frozen=True)
class HoldoutConfig:
    """First and last sealed months, inclusive, as monthly periods."""

    first_month: pd.Period = HOLDOUT_FIRST
    last_month: pd.Period = HOLDOUT_LAST


def read_table(path: Path, schema: TableSchema) -> pd.DataFrame:
    """Read a CSV or parquet file into a validated long table. Raises DataError/SchemaError."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, parse_dates=[schema.date_col])
        elif suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise DataError(f"unsupported file type {suffix!r}, use .csv or .parquet")
    except (OSError, ValueError) as exc:
        if isinstance(exc, DataError):
            raise
        raise DataError(f"cannot read {path}: {exc}") from exc
    validate_returns_table(df, schema)
    return df


def _months(df: pd.DataFrame, schema: TableSchema) -> pd.Series:
    months: pd.Series = df[schema.date_col].dt.to_period("M")
    return months


def load_returns(
    path: Path,
    *,
    schema: TableSchema | None = None,
    holdout: HoldoutConfig | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Load monthly returns strictly before the holdout.

    ``start`` and ``end`` are optional months like "2010-01" (inclusive). With no ``end`` the
    result is silently cut at the month before the holdout and the number of dropped rows is
    logged. An explicit ``start`` or ``end`` inside or after the holdout raises
    HoldoutLockedError. Returns are simple monthly decimals.
    """
    sch = schema or TableSchema()
    hold = holdout or HoldoutConfig()
    for label, value in (("start", start), ("end", end)):
        if value is not None and pd.Period(value, "M") >= hold.first_month:
            raise HoldoutLockedError(
                f"{label}={value} reaches the sealed holdout ({hold.first_month} onward); "
                "use load_holdout_returns(reason=...) for a logged unlock"
            )
    df = read_table(path, sch)
    months = _months(df, sch)
    dropped = int((months >= hold.first_month).sum())
    if dropped:
        logger.info("dropped %d rows from %s onward (holdout lock)", dropped, hold.first_month)
    keep = months < hold.first_month
    if start is not None:
        keep &= months >= pd.Period(start, "M")
    if end is not None:
        keep &= months <= pd.Period(end, "M")
    return df.loc[keep].reset_index(drop=True)


def load_holdout_returns(
    path: Path,
    *,
    reason: str,
    schema: TableSchema | None = None,
    holdout: HoldoutConfig | None = None,
    data_config: DataConfig | None = None,
) -> pd.DataFrame:
    """Unlock and return ONLY the holdout months (2024-01 to 2025-12).

    ``reason`` must be a non-empty string. One JSON line is appended to the unlock log before
    any data is returned; if the log write fails this raises and returns nothing. Rows after the
    holdout end are dropped and never returned. Raises HoldoutLockedError.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise HoldoutLockedError("unlocking the holdout needs a non-empty reason string")
    sch = schema or TableSchema()
    hold = holdout or HoldoutConfig()
    cfg = data_config or DataConfig()
    df = read_table(path, sch)
    months = _months(df, sch)
    out = df.loc[(months >= hold.first_month) & (months <= hold.last_month)]
    out = out.reset_index(drop=True)
    returned = sorted({str(m) for m in _months(out, sch)})
    _append_unlock_log(cfg, reason.strip(), returned)
    return out


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _append_unlock_log(cfg: DataConfig, reason: str, months: list[str]) -> None:
    """Append one JSON line (fsynced). Any failure becomes HoldoutLockedError."""
    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "git_commit": _git_commit(cfg.repo_root),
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
