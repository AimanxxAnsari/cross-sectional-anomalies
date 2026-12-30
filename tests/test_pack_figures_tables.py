"""Evidence pack: committed figures and tables trace to results/*.csv, with the right format.

Runs on committed files only. data/raw and the momentum repo are not needed; the Part 1 source
check is skipped when that repo is absent.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PACK = ROOT / "paper" / "pack"
FIGS = PACK / "figures"
TABS = PACK / "tables"
PART1 = ROOT.parent / "momentum-trading-strategy" / "results" / "revision_power.csv"

FIGURES = [
    "fig1_break_years",
    "fig2_era_window_means",
    "fig3_spec_curve",
    "fig4_borrow_fee",
    "fig5_breakeven_costs",
    "fig6_permutations",
    "fig7_tiny_stocks",
]
TABLES = [
    "table1_registered_results",
    "table2_decay_models",
    "table3_survivors_by_measure_and_period",
    "table4_shortinterest_checks",
    "table5_costs_of_survivors",
    "table6_tiny_stocks",
    "table7_spec_curve_by_choice",
    "table8_signal_robustness",
    "table9_power",
    "table10_part1_case_study",
]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tabs() -> ModuleType:
    return _load("build_pack_tables")


@pytest.fixture(scope="module")
def figs() -> ModuleType:
    return _load("build_pack_figures")


@pytest.mark.parametrize("name", FIGURES)
def test_figure_files_exist_with_png_at_300_dpi(name: str) -> None:
    pdf, png = FIGS / f"{name}.pdf", FIGS / f"{name}.png"
    assert pdf.exists() and png.exists()
    assert pdf.read_bytes().startswith(b"%PDF")
    with Image.open(png) as im:
        dpi = im.info["dpi"]
        assert round(dpi[0]) == 300 and round(dpi[1]) == 300
        assert im.width >= 1500
        corner = im.convert("RGB").getpixel((2, 2))
    assert corner == (255, 255, 255)  # white background


@pytest.mark.parametrize("name", FIGURES)
def test_pdf_has_no_creation_date(name: str) -> None:
    assert b"/CreationDate" not in (FIGS / f"{name}.pdf").read_bytes()


@pytest.mark.parametrize("stem", ["break-years", "spec-curve"])
def test_readme_charts_exist_in_both_themes(stem: str) -> None:
    for f in (f"{stem}.png", f"{stem}-dark.png"):
        assert (ROOT / "docs" / "img" / f).exists()


def test_every_table_has_a_notes_line() -> None:
    notes = pd.read_csv(TABS / "NOTES.csv")
    assert list(notes.columns) == ["file", "title", "units", "source files", "status", "notes"]
    assert sorted(notes["file"]) == sorted(f"{t}.csv" for t in TABLES)
    for t in TABLES:
        assert (TABS / f"{t}.csv").exists()
        assert (
            not notes.loc[notes["file"] == f"{t}.csv", ["title", "units", "status"]]
            .isna()
            .any()
            .any()
        )


def test_table2_matches_decay_models(tabs: ModuleType) -> None:
    t = pd.read_csv(TABS / "table2_decay_models.csv")
    m = pd.read_csv(RESULTS / "revision_decay_models.csv")
    assert len(t) == len(m) == 46
    coef = t["post-publication coefficient (bps a month)"].to_numpy()
    assert coef == pytest.approx(m["coef_bps"].round(2).to_numpy())
    assert t["t statistic"].to_numpy() == pytest.approx(m["t"].round(2).to_numpy())
    assert (t["model"].astype(str) == m["model_id"].astype(str)).all()


def test_table3_matches_specs() -> None:
    t = pd.read_csv(TABS / "table3_survivors_by_measure_and_period.csv")
    s = pd.read_csv(RESULTS / "revision_survivors_specs.csv")
    assert t["BY survivors"].tolist() == s["n_by"].tolist()
    assert t["BH survivors"].tolist() == s["n_bh"].tolist()
    assert t["Holm survivors"].tolist() == s["n_holm"].tolist()
    assert t["of the registered 11 (BY)"].iloc[0] == 11  # the registered specification


def test_table1_numbers_trace_to_sources() -> None:
    t = pd.read_csv(TABS / "table1_registered_results.csv")
    pooled = pd.read_csv(RESULTS / "h1_decay_pooled.csv").iloc[0]
    assert f"{pooled['post_publication_bps']:.2f}" in t.loc[0, "registered_estimate"]
    h5 = pd.read_csv(RESULTS / "h5_holdout.csv").iloc[0]
    assert f"{h5['mean_bps']:.2f}" in t.loc[4, "registered_estimate"]
    assert t.loc[4, "registered_verdict"] == "Does not reject the null"
    assert t.loc[0, "registered_verdict"] == "Rejects the null"
    assert len(t) == 6


def test_table5_counts_cost_status() -> None:
    t = pd.read_csv(TABS / "table5_costs_of_survivors.csv")
    assert t["cost status"].value_counts().to_dict() == {
        "no cost series": 6,
        "validated": 4,
        "unvalidated": 1,
    }


def test_table6_matches_counts() -> None:
    t = pd.read_csv(TABS / "table6_tiny_stocks.csv")
    c = pd.read_csv(RESULTS / "revision_tiny_counts.csv")
    assert t["survive"].tolist() == c["registered_survive"].tolist()
    assert t["BY survivors"].tolist() == c["n_by_survivors"].tolist()


def test_table4_borrow_fee_rows_match_source() -> None:
    t = pd.read_csv(TABS / "table4_shortinterest_checks.csv")
    s = pd.read_csv(RESULTS / "revision_survivors_shortinterest.csv")
    fail = s[s["block"] == "fee_failure"].set_index("item")["borrow_fee_per_year"]
    row = t[t["setting"] == "net_raw_by_family"].iloc[0]
    assert row["value"] == pytest.approx(fail["net_raw_by_family"] * 100)


def test_table9_matches_power() -> None:
    t = pd.read_csv(TABS / "table9_power.csv")
    p = pd.read_csv(RESULTS / "revision_costs_power.csv")
    assert t["simulated rejection rate"].dropna().to_numpy() == pytest.approx(
        p["rejection_rate"].dropna().round(4).to_numpy()
    )


@pytest.mark.skipif(not PART1.exists(), reason="momentum repo not present")
def test_table10_matches_part1_source() -> None:
    t = pd.read_csv(TABS / "table10_part1_case_study.csv")
    src = pd.read_csv(PART1)
    assert len(t) == len(src)
    assert t["mean (% a year)"].to_numpy() == pytest.approx(
        src["mean_annual_pct"].round(3).to_numpy()
    )


def test_table10_fails_clearly_without_part1(tabs: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Part 1"):
        tabs.table10(tmp_path / "missing.csv")


def test_break_year_figure_data_match_models(figs: ModuleType) -> None:
    df = figs.break_year_table(RESULTS)
    m = pd.read_csv(RESULTS / "revision_decay_models.csv")
    m["model_id"] = m["model_id"].astype(str)
    assert len(df) == 32
    row = df[(df["year"] == 2003) & (df["model"] == "pooled")].iloc[0]
    assert row["coef"] == pytest.approx(m.loc[m["model_id"] == "4_2003", "coef_bps"].iloc[0])
    assert figs.registered_coef(RESULTS) == pytest.approx(
        pd.read_csv(RESULTS / "h1_decay_pooled.csv").iloc[0]["post_publication_bps"]
    )


def test_figures_rebuild_identically(figs: ModuleType, tmp_path: Path) -> None:
    """Two runs give byte-identical PDFs (fixed metadata)."""
    out = []
    for k in range(2):
        d = tmp_path / f"run{k}"
        with figs.plt.rc_context(figs.PACK_RC):
            fig = figs.draw_fig6(RESULTS)
            out.append(figs.save_pack_figure(fig, d / "f")[0].read_bytes())
    assert out[0] == out[1]


def test_table7_and_8_match_spec_curve_files() -> None:
    t7 = pd.read_csv(TABS / "table7_spec_curve_by_choice.csv")
    c = pd.read_csv(RESULTS / "revision_spec_curve_by_choice.csv")
    assert len(t7) == len(c)
    assert t7["median survivors"].to_numpy() == pytest.approx(c["median"].round(2).to_numpy())
    t8 = pd.read_csv(TABS / "table8_signal_robustness.csv")
    s = pd.read_csv(RESULTS / "revision_spec_curve_by_signal.csv").set_index("signalname")
    assert len(t8) == 11 + 10
    assert (t8["one of the registered 11"].head(11) == "yes").all()
    assert t8["survival share (all corrections)"].to_numpy() == pytest.approx(
        s.loc[t8["signal"], "share_survive"].round(3).to_numpy()
    )
