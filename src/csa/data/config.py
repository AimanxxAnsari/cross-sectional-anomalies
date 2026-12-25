"""Paths and table layout for the data layer, kept in frozen dataclasses (no hard-coded paths)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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
    """Column names of a long monthly anomaly-return table.

    One row per (signal, month). ``date`` is the month end, ``ret`` is the simple monthly
    long-short return as a decimal fraction (0.01 is one percent).
    """

    signal_col: str = "signalname"
    date_col: str = "date"
    ret_col: str = "ret"
    allow_nan_ret: bool = False
