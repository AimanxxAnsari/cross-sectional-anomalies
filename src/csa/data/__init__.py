"""Data layer: pinned downloads, table validation, and the sealed holdout loaders."""

from csa.data.config import DataConfig, TableSchema
from csa.data.holdout import (
    HoldoutConfig,
    load_holdout_returns,
    load_returns,
    read_ports_meta,
    read_signal_extent,
)
from csa.data.manifest import (
    Manifest,
    ManifestEntry,
    fetch,
    load_manifest,
    save_manifest,
    sha256_file,
    verify_file,
)
from csa.data.schema import describe_coverage, validate_returns_table

__all__ = [
    "DataConfig",
    "HoldoutConfig",
    "Manifest",
    "ManifestEntry",
    "TableSchema",
    "describe_coverage",
    "fetch",
    "load_holdout_returns",
    "load_manifest",
    "load_returns",
    "read_ports_meta",
    "read_signal_extent",
    "save_manifest",
    "sha256_file",
    "validate_returns_table",
    "verify_file",
]
