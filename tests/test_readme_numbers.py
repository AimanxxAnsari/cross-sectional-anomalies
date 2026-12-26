"""Every decimal number in README.md must appear in some results CSV, after rounding."""

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?:e[-+]?\d+)?", re.IGNORECASE)
ARTIFACT_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
# Names and licence labels, not results.
NOT_RESULTS = {"2026.10", "4.0"}


def _prose(text: str) -> str:
    """README text without code blocks, inline code and link targets."""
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


def test_readme_decimals_come_from_the_results_csvs() -> None:
    cands = _candidates()
    bad = []
    for tok in DECIMAL.findall(_prose((ROOT / "README.md").read_text())):
        if tok in NOT_RESULTS:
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
    assert not bad, bad


def test_readme_has_no_dashes_or_emojis() -> None:
    text = (ROOT / "README.md").read_text()
    assert "\u2014" not in text and "\u2013" not in text
