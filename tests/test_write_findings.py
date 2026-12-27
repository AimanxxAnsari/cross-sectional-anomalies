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
    assert "an upward-biased estimate of the bid-ask spread only" in text
    assert "borrow fees, price impact and drift rebalancing" in text
    assert "upper bound" not in text and "break-even" in text.lower()
    assert "independent review" not in text.lower()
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


def test_registered_outcome_follows_the_csv_values(study) -> None:
    wf, results, text, _ = study
    h1 = pd.read_csv(results / "h1_decay_pooled.csv").iloc[0]
    expected = wf.registered_outcome(float(h1["post_publication_p"]), 0.05).capitalize()
    head = "## H1: do anomaly returns decay after publication?\n\n**Registered result.** "
    assert head + expected in text
    assert "**Result: supported" not in text and "**Result: weak" not in text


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


def _write_h5(results: Path, p: float = 0.21, mean_bps: float = 85.0) -> None:
    pd.DataFrame(
        [
            {
                "basis": "h3_primary_net",
                "net": True,
                "signals": "sigA",
                "n_signals": 1,
                "first_month": "2024-01",
                "last_month": "2025-12",
                "n_months": 24,
                "n_missing_months": 0,
                "mean_bps": mean_bps,
                "mean_gross_bps": 146.0,
                "mean_cost_bps": 61.0,
                "t_iid": 0.88,
                "p_one_sided": p,
                "ci_low_bps": -117.0,
                "ci_high_bps": 274.0,
                "ci_level": 0.95,
                "block_length": 3,
                "n_boot": 10000,
                "seed": 1,
                "alpha": 0.05,
                "reject_null": p < 0.05,
            }
        ]
    ).to_csv(results / "h5_holdout.csv", index=False)


def _copy_results(src: Path, dst: Path) -> Path:
    dst.mkdir()
    for f in src.glob("*.csv"):
        (dst / f.name).write_text(f.read_text())
    return dst


def test_h5_result_section_when_the_holdout_file_exists(study, tmp_path: Path) -> None:
    wf, results, _, _ = study
    res = _copy_results(results, tmp_path / "res")
    _write_h5(res)
    # the synthetic primary table has no row for sigA, so the in-sample comparison is skipped
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "holdout_unlocks.jsonl").write_text(
        '{"git_commit": "abc1234", "timestamp_utc": "2026-12-26T03:01:44+00:00"}\n'
    )
    text = " ".join(wf.build(wf.Results(res), tmp_path).split())
    assert "## H5: does the survivor keep a positive return out of sample?" in text
    assert "## What H5 will test" not in text
    assert "The registered test does not reject" in text
    assert "**Result: not supported.**" not in text
    assert "The result is inconclusive" in text
    assert "2026-12-26T03:01:44+00:00" in text and "`abc1234`" in text
    assert "weak evidence either way" in text
    assert "not significant and inconclusive" in text
    assert "contain no returns" in text
    assert "85.00 bps a month net" in text and "-117.00 to 274.00" in text
    assert "\u2014" not in text and "\u2013" not in text


def test_h5_caveat_compares_with_the_in_sample_mean(study, tmp_path: Path) -> None:
    wf, results, _, _ = study
    res = _copy_results(results, tmp_path / "res")
    prim = pd.read_csv(res / "h3_net_primary.csv")
    name = str(prim[wf.SIGNAL].iloc[0])
    _write_h5(res)
    h5 = pd.read_csv(res / "h5_holdout.csv")
    h5["signals"] = name
    h5["mean_bps"] = float(prim["mean_bps"].iloc[0]) + 10.0
    h5.to_csv(res / "h5_holdout.csv", index=False)
    text = " ".join(wf.build(wf.Results(res), tmp_path).split())
    assert "larger than the in-sample net mean" in text
    assert "passed Benjamini-Yekutieli" in text


def test_h5_without_log_says_so(study, tmp_path: Path) -> None:
    wf, results, _, _ = study
    res = _copy_results(results, tmp_path / "res")
    _write_h5(res, p=0.01)
    text = " ".join(wf.build(wf.Results(res), tmp_path).split())
    assert "unlock log was not found" in text
    assert "The registered test rejects the null" in text


REAL_RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def real_text(study) -> str:
    wf, _, _, _ = study
    return wf.build(wf.Results(REAL_RESULTS), ROOT)


def test_docs_findings_is_current(real_text: str) -> None:
    assert (ROOT / "docs" / "findings.md").read_text() == real_text


def test_post_registration_blocks_keep_the_registered_result_visible(real_text: str) -> None:
    for head in (
        "### H1 post-registration checks (post-registration)",
        "### H2 post-registration checks (post-registration)",
        "### H3 post-registration checks (post-registration)",
        "### H4 post-registration checks (post-registration)",
        "### H5 post-registration check: power (post-registration)",
    ):
        assert head in real_text, head
    # each registered result comes before its post-registration block
    assert real_text.index("## H1:") < real_text.index("### H1 post-registration")
    assert real_text.index("## H4:") < real_text.index("### H4 post-registration")
    assert "**Registered result.** The registered test rejects the null" in real_text


def test_h1_gives_both_permutations_together(real_text: str) -> None:
    real_text = " ".join(real_text.split())
    assert "0 of 1,000 draws at or below the actual coefficient" in real_text
    assert "23.1% at or below it" in real_text
    assert "-24.33" in real_text and "-23.08" in real_text
    assert "must be read together" in real_text


def test_h2_h3_h4_h5_corrected_wording(real_text: str) -> None:
    real_text = " ".join(real_text.split())
    assert "registered raw-return test" in real_text
    assert "not detected does not mean gone" in real_text
    assert "passes the registered rule only narrowly" in real_text
    assert "fails the gross BY test in 5 of" in real_text
    assert "**H4 is not a finding.**" in real_text
    assert "widened to 60 signals" in real_text and "-0.94" in real_text and "0.472" in real_text
    assert "inconclusive" in real_text and "242 months" in real_text
    assert "19.5%" in real_text and "24%" in real_text


def test_post_registration_blocks_are_skipped_without_their_files(study) -> None:
    _, _, text, _ = study
    assert "post-registration checks" not in text
