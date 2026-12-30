"""Download the Fama-French five-factor and momentum files and pin their checksums.

Run: uv run python scripts/revision_download_french.py

The files go to data/raw/french/ (git-ignored, never committed). The first run writes their
sha256, size and download time to data/manifest_french.json. Later runs check the files
against that manifest and stop with an error if a hash differs, because French updates the
files every month and the revision results depend on this exact vintage.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from csa.data.config import REPO_ROOT
from csa.data.manifest import sha256_file
from csa.errors import ChecksumMismatchError
from csa.revision.factors import FF5_FILE, FRENCH_DIR, MOM_FILE

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
MANIFEST = REPO_ROOT / "data" / "manifest_french.json"


def download(name: str, directory: Path) -> Path:
    """Fetch one zip into directory and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with urllib.request.urlopen(BASE + name, timeout=60) as resp:
        path.write_bytes(resp.read())
    return path


def main(argv: list[str] | None = None) -> int:
    """Download if missing, then pin (first run) or verify (later runs) the checksums."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=FRENCH_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args(argv)
    pinned = json.loads(args.manifest.read_text())["files"] if args.manifest.exists() else None
    entries = []
    for name in (FF5_FILE, MOM_FILE):
        path = args.dir / name
        if not path.exists():
            download(name, args.dir)
        digest = sha256_file(path)
        if pinned is not None:
            want = next(e["sha256"] for e in pinned if e["name"] == name)
            if digest != want:
                raise ChecksumMismatchError(
                    f"{name}: sha256 {digest} does not match the pinned {want}; French has "
                    "probably updated the file, so this vintage is no longer available"
                )
        entries.append(
            {
                "name": name,
                "url": BASE + name,
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "retrieved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        print(f"{name}  {digest}")
    if pinned is None:
        manifest = {
            "source": "Kenneth R. French data library",
            "note": "Files are never committed. French updates them monthly.",
            "files": entries,
        }
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"pinned in {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
