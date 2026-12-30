"""paper/claims.csv: structure, wording rules and that each Part 2 claim points at a real file."""

import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "claim_id",
    "part",
    "registration",
    "claim",
    "value",
    "source_file",
    "code_path",
    "commit",
    "caveat",
    "status",
]


@pytest.fixture(scope="module")
def rows() -> list[dict[str, str]]:
    with (ROOT / "paper" / "claims.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_columns_and_registration_labels(rows: list[dict[str, str]]) -> None:
    with (ROOT / "paper" / "claims.csv").open(newline="") as f:
        assert csv.DictReader(f).fieldnames == COLUMNS
    assert {r["registration"] for r in rows} == {"registered", "post-registration"}
    ids = [r["claim_id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_post_registration_rows_come_from_revision_files(rows: list[dict[str, str]]) -> None:
    # a registered row may add a post-registration interval from a revision file (P1-03, X-01),
    # but a post-registration row must rest on revision results alone
    for r in rows:
        if r["registration"] == "post-registration":
            assert all("revision_" in s for s in r["source_file"].split(";")), r["claim_id"]


def test_part2_source_files_exist(rows: list[dict[str, str]]) -> None:
    for r in rows:
        for src in r["source_file"].split(";"):
            src = src.strip()
            if src.startswith("cross-sectional-anomalies/"):
                path = ROOT / src.removeprefix("cross-sectional-anomalies/")
                assert path.exists(), (r["claim_id"], src)


def test_merged_work_is_not_called_unmerged(rows: list[dict[str, str]]) -> None:
    for r in rows:
        if r["registration"] == "registered" and not r["claim_id"].startswith("P2-I1"):
            assert "not merged" not in r["status"], r["claim_id"]
            assert "merged to main" in r["status"], r["claim_id"]


def test_international_rows_are_present(rows: list[dict[str, str]]) -> None:
    ids = {r["claim_id"] for r in rows}
    assert {"P2-I1-01", "P2-I1-02", "P2-I1-03"} <= ids
    label = next(r for r in rows if r["claim_id"] == "P2-I1-02")
    assert "strong" in label["value"] and "2 of 4" in label["value"]
    assert "approximate" in label["value"]


def test_no_premium_detected_wording(rows: list[dict[str, str]]) -> None:
    by_id = {r["claim_id"]: r for r in rows}
    for cid in ("P1-03", "X-01"):
        text = by_id[cid]["claim"].lower()
        assert "no momentum premium" not in text, cid
        assert "-10.5%" in by_id[cid]["claim"] + by_id[cid]["caveat"], cid
        assert "+6.8%" in by_id[cid]["claim"] + by_id[cid]["caveat"], cid
    assert "no premium detected" in by_id["P1-03"]["claim"]


def test_old_overclaims_are_gone(rows: list[dict[str, str]]) -> None:
    text = " ".join(" ".join(r.values()) for r in rows).lower()
    assert "upper-bound" not in text and "upper bound" not in text
    assert "independent reviewer" not in text
    by_id = {r["claim_id"]: r for r in rows}
    assert "weak:" not in by_id["P2-04"]["caveat"].lower()
    assert "not a finding" in by_id["P2-04"]["caveat"].lower()
    assert "inconclusive" in by_id["P2-05"]["caveat"].lower()
