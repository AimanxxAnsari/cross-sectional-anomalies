"""Download every file pinned in data/manifest.json and verify its sha256.

The files are public (Open Source Asset Pricing, CC BY 4.0) and are never committed.
Predictors.parquet is about 1.9 GB, so the first run takes a few minutes. Files already
present and matching their checksum are not downloaded again.
"""

from __future__ import annotations

import logging

from csa.data import DataConfig, fetch, load_manifest


def main() -> int:
    """Fetch and verify each manifest entry, printing one line per file."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = DataConfig()
    man = load_manifest(cfg.manifest_path)
    for entry in man.files:
        path = fetch(entry.name, manifest=man, config=cfg)
        print(f"ok  {entry.name}  ->  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
