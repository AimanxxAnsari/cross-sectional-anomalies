"""Manifest, checksum and fetch tests. The transport is injected, so nothing touches the network."""

import hashlib
from pathlib import Path

import pytest

from csa.data import DataConfig, Manifest, ManifestEntry, fetch, sha256_file, verify_file
from csa.data.manifest import load_manifest, save_manifest
from csa.errors import ChecksumMismatchError, DataError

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
    assert repo_manifest.files == ()


def test_malformed_manifest_raises(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(DataError):
        load_manifest(path)
