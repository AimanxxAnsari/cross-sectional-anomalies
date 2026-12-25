"""Paths and table layout for the data layer, kept in frozen dataclasses (no hard-coded paths)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# src/csa/data/config.py -> repo root is three levels above the package folder.
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DataConfig:
    """Where files live. All paths default to locations under the repo root."""

    raw_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "raw")
    manifest_path: Path = field(default_factory=lambda: REPO_ROOT / "data" / "manifest.json")
    holdout_log_path: Path = field(
        default_factory=lambda: REPO_ROOT / "logs" / "holdout_unlocks.jsonl"
    )
    repo_root: Path = REPO_ROOT


@dataclass(frozen=True)
class TableSchema:
    """Column names and units of a long monthly anomaly-return table.

    One row per (signal, port, month) in the OSAP portfolio files. ``date`` is the month end.
    ``ret_unit`` says how ``ret`` is stored: "percent" (OSAP, 1.0 is one percent) or "decimal"
    (0.01 is one percent). The locked loaders convert to decimal before returning.
    ``port_col`` and ``port`` pick one portfolio, by default the long-short "LS". Set
    ``port_col=None`` for tables that have no portfolio column.
    ``snap_to_month_end`` moves each date to its calendar month end when a file is read. OSAP
    stamps rows with the last trading day (for example 1951-09-28), so without this the month-end
    check rejects the real files. Two dates in one month then collide and fail the duplicate check.
    """

    signal_col: str = "signalname"
    date_col: str = "date"
    ret_col: str = "ret"
    port_col: str | None = "port"
    port: str = "LS"
    ret_unit: Literal["percent", "decimal"] = "percent"
    allow_nan_ret: bool = False
    snap_to_month_end: bool = True
