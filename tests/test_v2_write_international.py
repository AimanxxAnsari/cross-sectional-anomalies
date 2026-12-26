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
