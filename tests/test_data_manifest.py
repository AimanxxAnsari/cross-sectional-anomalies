"""Manifest, checksum and fetch tests. The transport is injected, so nothing touches the network."""

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest

from csa.data import DataConfig, Manifest, ManifestEntry, fetch, sha256_file, verify_file
from csa.data.manifest import load_manifest, save_manifest
from csa.errors import ChecksumMismatchError, DataError

PINNED_COMMIT = "dd1054254c4501776432caa6d7ce5ecd9586f6a9"
PAYLOAD = b"signalname,date,ret\nA,2020-01-31,0.01\n" * 50


def _entry(payload: bytes = PAYLOAD, name: str = "x.csv") -> ManifestEntry:
    return ManifestEntry(
        name=name,
        url="https://example.invalid/x.csv",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        release="test-1",
        retrieved_at="2026-01-01T00:00:00Z",
        licence="synthetic",
    )


def _cfg(tmp_path: Path) -> DataConfig:
    return DataConfig(raw_dir=tmp_path / "raw", manifest_path=tmp_path / "m.json")


class FakeTransport:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        mid = len(self.payload) // 2
        yield self.payload[:mid]
        yield self.payload[mid:]


def test_checksum_match(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_bytes(PAYLOAD)
    assert sha256_file(f) == hashlib.sha256(PAYLOAD).hexdigest()
    verify_file(f, _entry())


def test_checksum_mismatch_reports_expected_and_actual(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    tampered = PAYLOAD[:-1] + b"X"
    f.write_bytes(tampered)
    with pytest.raises(ChecksumMismatchError) as err:
        verify_file(f, _entry())
    assert hashlib.sha256(PAYLOAD).hexdigest() in str(err.value)
    assert hashlib.sha256(tampered).hexdigest() in str(err.value)


def test_size_mismatch(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_bytes(PAYLOAD + b"extra")
    with pytest.raises(ChecksumMismatchError, match="size"):
        verify_file(f, _entry())


def test_fetch_downloads_with_injected_transport_and_verifies(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    transport = FakeTransport(PAYLOAD)
    path = fetch("x.csv", manifest=Manifest(files=(_entry(),)), config=cfg, transport=transport)
    assert path == cfg.raw_dir / "x.csv"
    assert path.read_bytes() == PAYLOAD
    assert transport.calls == ["https://example.invalid/x.csv"]
    assert not list(cfg.raw_dir.glob("*.part"))


def test_fetch_skips_download_when_file_exists(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.raw_dir.mkdir()
    (cfg.raw_dir / "x.csv").write_bytes(PAYLOAD)
    transport = FakeTransport(b"never used")
    fetch("x.csv", manifest=Manifest(files=(_entry(),)), config=cfg, transport=transport)
    assert transport.calls == []


def test_fetch_verifies_existing_file(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.raw_dir.mkdir()
    (cfg.raw_dir / "x.csv").write_bytes(b"corrupt")
    with pytest.raises(ChecksumMismatchError):
        fetch(
            "x.csv", manifest=Manifest(files=(_entry(),)), config=cfg, transport=FakeTransport(b"")
        )


def test_bad_download_is_not_left_in_cache(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ChecksumMismatchError):
        fetch(
            "x.csv",
            manifest=Manifest(files=(_entry(),)),
            config=cfg,
            transport=FakeTransport(b"y" * len(PAYLOAD)),
        )
    assert list(cfg.raw_dir.iterdir()) == []


def test_unknown_name_and_unsafe_name(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(DataError, match="not listed"):
        fetch("nope.csv", manifest=Manifest(), config=cfg, transport=FakeTransport(b""))
    bad = _entry(name="../evil.csv")
    with pytest.raises(DataError, match="unsafe"):
        fetch(
            "../evil.csv", manifest=Manifest(files=(bad,)), config=cfg, transport=FakeTransport(b"")
        )


def test_manifest_round_trip_and_repo_manifest_loads(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    save_manifest(Manifest(files=(_entry(),)), path)
    assert load_manifest(path).entry("x.csv") == _entry()
    repo_manifest = load_manifest(DataConfig().manifest_path)
    assert repo_manifest.schema_version == 1


def test_malformed_manifest_raises(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(DataError):
        load_manifest(path)


def test_committed_manifest_is_well_formed() -> None:
    man = load_manifest(DataConfig().manifest_path)
    assert {e.name for e in man.files} >= {"PredictorPortsFull.parquet", "SignalDoc.csv"}
    for e in man.files:
        assert re.fullmatch(r"[0-9a-f]{64}", e.sha256), e.name
        assert e.size_bytes > 0
        parsed = urlparse(e.url)
        assert parsed.scheme == "https" and parsed.netloc == "huggingface.co"
        assert PINNED_COMMIT in parsed.path
        assert " " not in e.url
        assert e.release == "2026.10"


def test_fetch_rejects_non_https(tmp_path: Path) -> None:
    bad = ManifestEntry(**{**_entry().__dict__, "url": "http://example.invalid/x.csv"})
    with pytest.raises(DataError, match="https"):
        fetch(
            "x.csv",
            manifest=Manifest(files=(bad,)),
            config=_cfg(tmp_path),
            transport=FakeTransport(b""),
        )


def test_save_manifest_leaves_no_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    save_manifest(Manifest(files=(_entry(),)), path)
    save_manifest(Manifest(), path)
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]
    assert load_manifest(path).files == ()
