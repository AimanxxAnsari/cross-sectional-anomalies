"""Every decimal number in the README, the generated findings and the claims table comes from a CSV.

The Part 2 numbers are checked against results/*.csv in this repo. The claims table also holds
Part 1 numbers, whose results live in the momentum repo and are not available in CI. Those are
checked against the small allow list below, each number with the Part 1 file it comes from.
"""

import csv
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?:e[-+]?\d+)?", re.IGNORECASE)
ARTIFACT_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
# Names and licence labels, not results.
NOT_RESULTS = {"2026.10", "4.0"}
# Part 1 numbers (momentum-trading-strategy repo), by the file they come from. CI has only this
# repo, so they cannot be read from the CSVs. They were copied from those files by hand.
PART1_ALLOW = {
    "phase8_sharpe_tbill.csv": {"0.625", "0.634"},
    "phase5_ic.csv": {"0.001", "0.06"},
    "phase8_deflated_sharpe.csv": {"0.71", "0.85", "0.90", "2.2"},
    "phase8_overfitting_by_group.csv": {"0.43", "0.63", "0.57"},
    "a3_delisting_sensitivity.csv": {"12.2", "11.8", "10.6"},
    "revision_power.csv": {"10.5", "6.8"},
}
PART1_NUMBERS = {tok for toks in PART1_ALLOW.values() for tok in toks}


def _prose(text: str) -> str:
    """Text without code blocks, inline code and link targets."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"\$\$.*?\$\$", "", text, flags=re.DOTALL)


def _candidates() -> np.ndarray:
    values: set[float] = set()
    for f in (ROOT / "results").glob("*.csv"):
        for tok in ARTIFACT_NUMBER.findall(f.read_text()):
            v = abs(float(tok))
            values.update({v, v * 100.0, v * 1e4})
    return np.array(sorted(values))


def _bad_numbers(text: str, extra: set[str] | None = None) -> list[str]:
    """Decimals in the text that are in no results CSV, after rounding."""
    cands = _candidates()
    allowed = NOT_RESULTS | (extra or set())
    bad = []
    for tok in DECIMAL.findall(_prose(text)):
        if tok in allowed or tok.lstrip("-") in allowed:
            continue
        v = abs(float(tok))
        mantissa = tok.lower().split("e")[0]
        decimals = len(mantissa.split(".")[1])
        if "e" in tok.lower():
            ok = bool(np.any(np.abs(cands - v) <= 0.06 * v))
        else:
            ok = bool(np.any(np.abs(cands - v) <= 0.5 * 10**-decimals + 1e-12))
        if not ok:
            bad.append(tok)
    return bad


def test_readme_decimals_come_from_the_results_csvs() -> None:
    assert not _bad_numbers((ROOT / "README.md").read_text())


def test_findings_decimals_come_from_the_results_csvs() -> None:
    assert not _bad_numbers((ROOT / "docs" / "findings.md").read_text())


def test_international_findings_decimals_come_from_the_results_csvs() -> None:
    assert not _bad_numbers((ROOT / "docs" / "v2_international_findings.md").read_text())


def _claim_rows() -> list[dict[str, str]]:
    with (ROOT / "paper" / "claims.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_claims_decimals_come_from_the_results_csvs_or_the_part1_allow_list() -> None:
    bad = []
    for row in _claim_rows():
        text = " ".join(row[k] for k in ("claim", "value", "caveat"))
        # a Part 1 number can only be allowed in a row that names a Part 1 file
        allowed = PART1_NUMBERS if "momentum-trading-strategy" in row["source_file"] else set()
        bad += [f"{row['claim_id']}: {tok}" for tok in _bad_numbers(text, allowed)]
    assert not bad, bad


def test_part1_allow_list_is_only_used_for_part1_rows() -> None:
    # the allow list must not hide a bad Part 2 number
    for row in _claim_rows():
        if row["claim_id"].startswith("P2"):
            assert "momentum-trading-strategy" not in row["source_file"], row["claim_id"]


@pytest.mark.parametrize(
    "name", ["README.md", "docs/findings.md", "docs/v2_international_findings.md"]
)
def test_no_dashes_in_the_written_documents(name: str) -> None:
    text = (ROOT / name).read_text()
    assert "\u2014" not in text and "\u2013" not in text


def test_claims_have_no_dashes() -> None:
    text = (ROOT / "paper" / "claims.csv").read_text()
    assert "\u2014" not in text and "\u2013" not in text
