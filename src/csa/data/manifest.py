"""Pinned data files: a JSON manifest, streaming checksums, and a cache-then-verify fetch.

Raw files live in ``data/raw/`` (git-ignored) and are never committed. The manifest pins each
file by sha256 and size so a re-download that changed upstream fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import requests

from csa.data.config import DataConfig
from csa.errors import ChecksumMismatchError, DataError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
CHUNK_BYTES = 1 << 20  # 1 MiB reads keep memory flat for large files
HTTP_TIMEOUT_SECONDS = 60

# A transport takes a URL and yields the response body as byte chunks.
Transport = Callable[[str], Iterable[bytes]]


@dataclass(frozen=True)
class ManifestEntry:
    """One pinned file. ``size_bytes`` is bytes.

    ``retrieved_at`` is an ISO 8601 UTC string, or None until the file has been downloaded.
    """

    name: str
    url: str
    sha256: str
    size_bytes: int
    release: str
    retrieved_at: str | None
    licence: str


@dataclass(frozen=True)
class Manifest:
    """The full manifest: a schema version and the pinned files."""

    schema_version: int = SCHEMA_VERSION
    files: tuple[ManifestEntry, ...] = field(default_factory=tuple)

    def entry(self, name: str) -> ManifestEntry:
        """Return the entry called ``name`` or raise DataError."""
        for item in self.files:
            if item.name == name:
                return item
        raise DataError(f"'{name}' is not listed in the manifest")


def load_manifest(path: Path) -> Manifest:
    """Read a manifest JSON file. Raises DataError if it is unreadable or malformed."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        version = int(raw["schema_version"])
        entries = tuple(ManifestEntry(**item) for item in raw["files"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataError(f"cannot read manifest {path}: {exc}") from exc
    if version != SCHEMA_VERSION:
        raise DataError(f"manifest schema_version {version} is not supported (expected 1)")
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise DataError("manifest has duplicate file names")
    return Manifest(schema_version=version, files=entries)


def save_manifest(manifest: Manifest, path: Path) -> None:
    """Write the manifest as indented JSON."""
    payload = {
        "schema_version": manifest.schema_version,
        "files": [asdict(e) for e in manifest.files],
    }
    # Write beside the target then rename, so a crash never leaves a half-written manifest.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(json.dumps(payload, indent=2) + "\n")
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, entry: ManifestEntry) -> None:
    """Check a file against its manifest entry.

    Raises ChecksumMismatchError (expected vs actual) on a wrong hash or size, and DataError if
    the file is missing.
    """
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != entry.size_bytes:
        raise ChecksumMismatchError(
            f"{entry.name}: size mismatch, expected {entry.size_bytes} bytes, got {actual_size}"
        )
    actual = sha256_file(path)
    if actual != entry.sha256.lower():
        raise ChecksumMismatchError(
            f"{entry.name}: sha256 mismatch, expected {entry.sha256}, got {actual}"
        )


def http_transport(url: str) -> Iterable[bytes]:
    """Default transport: stream a URL over HTTPS. Never used in tests."""
    response = requests.get(url, stream=True, timeout=HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.iter_content(chunk_size=CHUNK_BYTES)


def fetch(
    name: str,
    *,
    manifest: Manifest | None = None,
    config: DataConfig | None = None,
    transport: Transport = http_transport,
) -> Path:
    """Return the verified local path of a manifest file, downloading it only if missing.

    A cached file is verified, not trusted. A fresh download goes to a temporary ``.part`` file
    and is moved into place only after it passes verification, so a bad download never sits in
    ``data/raw/`` looking like good data. Raises ChecksumMismatchError on any mismatch.
    """
    cfg = config or DataConfig()
    man = manifest or load_manifest(cfg.manifest_path)
    entry = man.entry(name)
    if Path(entry.name).name != entry.name or entry.name in {"", ".", ".."}:
        raise DataError(f"unsafe file name in manifest: {entry.name!r}")
    if urlparse(entry.url).scheme != "https":
        raise DataError(f"{entry.name}: only https urls are allowed, got {entry.url!r}")
    target = cfg.raw_dir / entry.name
    if target.exists():
        logger.info("using cached file %s", target)
        verify_file(target, entry)
        return target
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    logger.info("downloading %s", entry.url)
    try:
        with part.open("wb") as handle:
            for chunk in transport(entry.url):
                handle.write(chunk)
        verify_file(part, entry)
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return target
