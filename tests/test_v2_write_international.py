"""The registered I1 label rule in scripts/v2_write_international.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "v2_write_international.py"


def load_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("v2_write_international", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_write_international"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("gate", "n_reject", "n_positive", "expected"),
    [
        (True, 1, 3, "strong"),
        (True, 2, 4, "strong"),
        (True, 1, 2, "directional"),
        (True, 0, 4, "directional"),
        (False, 2, 4, "not supported"),
    ],
)
def test_i1_label(gate: bool, n_reject: int, n_positive: int, expected: str) -> None:
    assert load_script().i1_label(gate, n_reject, n_positive) == expected


def test_label_sentence_gives_the_limits_in_the_same_sentence() -> None:
    text = load_script().label_sentence("strong", 2, 4, "DivYieldST")
    assert text.count(".") == 2  # one sentence plus the file name's dot
    assert 'met the registered label "strong"' in text
    assert "only 2 of 4 signals passed" in text
    assert "DivYieldST is only an approximate match" in text


def test_label_sentence_for_other_labels_keeps_the_limits() -> None:
    text = load_script().label_sentence("directional", 1, 4, "DivYieldST")
    assert '"directional"' in text and "approximate match" in text


def test_built_document_has_the_limits_next_to_the_label() -> None:
    import pandas as pd

    mod = load_script()
    root = Path(__file__).resolve().parents[1] / "results"
    pool = pd.read_csv(root / "v2_i1_pool.csv").iloc[0]
    sig = pd.read_csv(root / "v2_i1_signals.csv")
    i2 = pd.read_csv(root / "v2_i2.csv")
    text = mod.build(pool, sig, i2)
    assert "met the registered label" in text
    assert (
        text
        == (
            Path(__file__).resolve().parents[1] / "docs" / "v2_international_findings.md"
        ).read_text()
    )
    assert "\u2014" not in text and "\u2013" not in text
