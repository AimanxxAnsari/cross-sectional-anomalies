"""scripts/write_findings.py: built from CSVs only, no number that is not in the inputs."""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from synthetic_study import build_inputs

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
N_BOOT = 200
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[-+]?\d+)?")
ARTIFACT_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)


def _load(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_reference_tables(out: Path) -> None:
    """Hand-made stand-ins for the CSVs the other scripts write (family, validation, power)."""
    pd.DataFrame({"item": ["predictors_in_signaldoc", "included_h2"], "value": [31, 29]}).to_csv(
        out / "family_summary.csv", index=False
    )
    rows = [
        ("portfolio_period", 1.0, 40, 6, 3, 31),
        ("portfolio_period", 12.0, 80, 0, 5, 75),
    ]
    pd.DataFrame(
        rows, columns=["dimension", "level", "n_total", "n_pass", "n_fail", "n_unsupported"]
    ).to_csv(out / "turnover_validation_summary.csv", index=False)
    pd.DataFrame(
        {
            "n": [60, 120],
            "lags": [3.0, 4.0],
            "distribution": ["t", "t"],
            "alternative": ["greater", "greater"],
            "level": 0.05,
            "n_sims": 1000,
            "size": [0.0651, 0.0553],
            "size_se": 0.002,
        }
    ).to_csv(out / "size_prereg.csv", index=False)
    pw = [(120, s, 0.3, "by", d) for s, d in ((0.25, 0.003), (0.5, 0.022), (1.0, 0.393))]
    pd.DataFrame(
        pw, columns=["months", "annual_sharpe", "correlation", "procedure", "detection_rate"]
    ).to_csv(out / "power_prereg.csv", index=False)


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory):
    reg, exp, wf = _load("run_registered"), _load("run_exploratory"), _load("write_findings")
    paths = build_inputs(tmp_path_factory.mktemp("fixture"))
    reg.run(paths, n_boot=N_BOOT)
    paths["predictors"] = paths["out_dir"] / "none.parquet"
    exp.run(paths, n_boot=N_BOOT, rebuild=False)
    _write_reference_tables(paths["out_dir"])
    root = tmp_path_factory.mktemp("root")  # no unlock log here
    text = wf.build(wf.Results(paths["out_dir"]), root)
    return wf, paths["out_dir"], text, root


def _candidates(results: Path) -> np.ndarray:
    values: set[float] = set()
    for f in results.glob("*.csv"):
        for tok in ARTIFACT_NUMBER.findall(f.read_text()):
            v = abs(float(tok))
            values.update({v, v * 100.0, v * 1e4})
    return np.array(sorted(values))


def test_findings_numbers_all_come_from_the_csvs(study) -> None:
    _, results, text, _ = study
    cands = _candidates(results)
    max_rows = max(len(pd.read_csv(f)) for f in results.glob("*.csv"))
    bad = []
    for tok in NUMBER.findall(text):
        v = abs(float(tok))
        decimals = len(tok.split("e")[0].split(".")[1]) if "." in tok.split("e")[0] else 0
        if "e" in tok:
            ok = bool(np.any(np.abs(cands - v) <= 0.06 * v))
        else:
            ok = bool(np.any(np.abs(cands - v) <= 0.5 * 10**-decimals + 1e-12))
        # Counts of rows (survivors, negative coefficients) are derived, so allow small integers.
        if not ok and decimals == 0 and v <= max_rows:
            ok = True
        if not ok:
            bad.append(tok)
    assert not bad, bad[:10]


def test_findings_has_the_required_sections_and_plain_style(study) -> None:
    _, _, text, _ = study
    for heading in (
        "## What was tested",
        "## H1:",
        "## H2:",
        "## H3:",
        "### H3 primary",
        "### H3 secondary",
        "## H4:",
        "## Placebo control",
        "## Exploratory analyses (EXPLORATORY, not pre-registered)",
        "## Limitations",
        "## What H5 will test",
    ):
        assert heading in text, heading
    assert "PREREGISTRATION.md" in text
    assert "upper bound" in text and "break-even" in text.lower()
    assert "\u2014" not in text and "\u2013" not in text
    assert "The holdout has not been opened" in text
    assert text.index("## Exploratory") > text.index("## Placebo control")
    assert text.index("## Exploratory") < text.index("## Limitations")


def test_verdict_rule(study) -> None:
    wf, _, _, _ = study
    assert wf.verdict(0.001, 0.05) == "supported"
    assert wf.verdict(0.049, 0.05) == "weak"
    assert wf.verdict(0.041, 0.05) == "weak"
    assert wf.verdict(0.02, 0.05, robust=False) == "weak"
    assert wf.verdict(0.05, 0.05) == "not supported"
    assert wf.verdict(0.3, 0.05) == "not supported"


def test_verdicts_in_text_follow_the_csv_values(study) -> None:
    wf, results, text, _ = study
    h1 = pd.read_csv(results / "h1_decay_pooled.csv").iloc[0]
    expected = wf.verdict(float(h1["post_publication_p"]), 0.05)
    assert f"## H1: do anomaly returns decay after publication?\n\n**Result: {expected}.**" in text


def test_h5_text_reflects_the_unlock_log(study, tmp_path: Path) -> None:
    wf, results, _, _ = study
    root = tmp_path
    (root / "logs").mkdir()
    (root / "logs" / "holdout_unlocks.jsonl").write_text('{"reason": "x"}\n')
    text = wf.build(wf.Results(results), root)
    assert "The holdout has not been opened" not in text
    assert "unlock log has entries" in text


def test_missing_core_results_fail_loudly(study, tmp_path: Path) -> None:
    wf, _, _, _ = study
    with pytest.raises(FileNotFoundError):
        wf.Results(tmp_path)


def test_main_writes_the_file(study, tmp_path: Path) -> None:
    wf, results, text, root = study
    out = tmp_path / "docs" / "findings.md"
    assert wf.main(["--results-dir", str(results), "--out", str(out), "--root", str(root)]) == 0
    assert out.read_text() == text
