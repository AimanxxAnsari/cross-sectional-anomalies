"""numbers.json matches the results files, and every decimal in the pack text traces to it."""

from __future__ import annotations

import fnmatch
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_pack_numbers as bpn  # noqa: E402

PACK = ROOT / "paper" / "pack"
TEXTS = ("summary.md", "methods.md", "limitations.md", "defence-notes.md")
HAVE_PART1 = (bpn.PART1 / "results" / "revision_power.csv").exists()

# Fixed settings, not results: the test level, the turnover pass mark and the Sharpe ratio grid.
SETTINGS = (0.05, 0.90, 0.5)

# Text that holds decimals which are identifiers, not numbers.
NOISE = re.compile(
    r"`[^`]*`|\$\$.*?\$\$|\$[^$\n]+\$|https?://\S+|arXiv(?: version)? \d{4}\.\d{4,5}|\d{4}\.\d{5}"
    r"|CC BY(?:-NC)? 4\.0|(?m:^#+ [^\n]*$)|[Ss]ections? \d+(?:\.\d+)?|release 2026\.10",
    re.DOTALL,
)
DECIMAL = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*\.\d+")


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads((PACK / "numbers.json").read_text())


def decimals_in(text: str) -> list[str]:
    """Decimal tokens left once identifiers, code, maths and headings are removed."""
    return DECIMAL.findall(NOISE.sub(" ", text))


def traces(token: str, values: list[float]) -> bool:
    """True if some value rounds to the token, as stored or scaled to percent or bps."""
    places = len(token.split(".")[1])
    target = float(token.replace(",", ""))
    half = 0.5 * 10.0**-places + 1e-9
    return any(
        abs(v * k - target) <= half or abs(-v * k - target) <= half
        for v in values
        for k in (1.0, 100.0)
    )


@pytest.mark.skipif(not HAVE_PART1, reason="needs the companion repository beside this one")
def test_numbers_match_the_results_files(payload):
    fresh = {e["id"]: e for e in bpn.build(with_commits=False)}
    saved = {e["id"]: e for e in payload["numbers"]}
    assert set(fresh) == set(saved)
    for ident, entry in fresh.items():
        assert saved[ident]["value"] == pytest.approx(entry["value"], rel=1e-12, abs=0)
        assert saved[ident]["unit"] == entry["unit"]
        assert saved[ident]["status"] == entry["status"]


def test_every_entry_is_complete(payload):
    need = {"id", "value", "unit", "source_file", "commit", "status"}
    assert payload["n_entries"] == len(payload["numbers"])
    for e in payload["numbers"] + payload["headline"]:
        assert need <= set(e) and e["unit"] and re.fullmatch(r"[0-9a-f]{7,40}", e["commit"])
        assert (e["status"] == bpn.POST) == ("revision_" in e["source_file"])


def test_headlines_known_values(payload):
    h = {e["name"]: e["value"] for e in payload["headline"]}
    assert round(h["H1 coefficient"], 2) == -24.33
    assert h["H2 BY survivors"] == 11
    assert h["Specification curve, combinations"] == 1944


def cited(file_name: str, section: str) -> bool:
    """True if the section names the file, or a pattern such as `results/x_*.csv` that covers it."""
    patterns = re.findall(r"results/([\w*]+\.csv)", section)
    return any(fnmatch.fnmatch(file_name, p) for p in patterns)


def allowed_values(section: str, payload: dict) -> list[float]:
    """Values from the files this section cites, plus settings and any cited literature."""
    values = list(SETTINGS)
    for e in payload["numbers"]:
        if cited(e["source_file"].split("/")[-1], section):
            values.append(e["value"])
    if "literature.md" in section or "working paper" in section:
        notes = (ROOT / "docs" / "revision" / "literature.md").read_text()
        values += [float(x.replace(",", "")) for x in DECIMAL.findall(notes)]
    return values


@pytest.mark.parametrize("name", TEXTS)
def test_every_decimal_traces_to_a_file_its_section_cites(name, payload):
    """A match by chance is possible for short decimals, so this is a net, not a proof."""
    checked, loose = 0, []
    for section in re.split(r"(?m)^(?=## )", (PACK / name).read_text()):
        values = allowed_values(section, payload)
        for token in dict.fromkeys(decimals_in(section)):
            checked += 1
            if not traces(token, values):
                loose.append(token)
    assert checked > 10  # guards against a pattern that finds nothing
    assert loose == []


def test_the_tracer_can_fail():
    assert decimals_in("mean 65.68 (`x_1.5`) in section 7.5") == ["65.68"]
    assert traces("65.68", [65.6755]) and not traces("65.69", [65.6755])


@pytest.mark.parametrize(
    ("ident", "unit"),
    [
        ("h4.primary.spread.se", bpn.SLOPE_UNIT),
        ("h4.primary.spread.estimate", bpn.SLOPE_UNIT),
        ("h2_gross.SmileSlope.se", "fraction a month"),
        ("h2_gross.SmileSlope.se_bps", "bps a month"),
        ("h3_net_primary.ShortInterest.break_even_cost_bps", "bps per unit traded"),
        ("h5_holdout.h3_primary_net.p_one_sided", "p-value"),
        ("revision_decay_models.3c1.t", "t-statistic"),
        ("revision_spec_curve_by_signal.SmileSlope.share_survive", "fraction"),
    ],
)
def test_units_written_by_hand(payload, ident, unit):
    """Expected units typed out here, so a wrong rule in the builder cannot confirm itself."""
    assert {e["id"]: e["unit"] for e in payload["numbers"]}[ident] == unit


def test_unknown_columns_have_no_unit():
    with pytest.raises(ValueError, match="no unit rule"):
        bpn.unit_for("mystery")
