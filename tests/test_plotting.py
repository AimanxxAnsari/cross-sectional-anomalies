"""scripts/make_charts.py on a tiny synthetic results folder: files written, numbers from inputs."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from csa.plotting import picture_md

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
NAMES = ["ShortInterest", "VolumeTrend"] + [f"S{i:02d}" for i in range(10)]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_charts", SCRIPTS / "make_charts.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_charts"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mc() -> ModuleType:
    return _load()


@pytest.fixture()
def results(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    n = len(NAMES)
    pd.DataFrame(
        {
            "label": ["pooled"],
            "in_sample_mean": [0.0050],
            "post_sample": [-0.0010],
            "post_publication": [-0.0020],
            "post_publication_t": [-3.5],
            "decay_fraction": [0.4],
            "n_anomalies": [n],
        }
    ).to_csv(tmp_path / "h1_decay_pooled.csv", index=False)
    pd.DataFrame({"signalname": NAMES, "post_publication_bps": rng.normal(-20, 30, n)}).to_csv(
        tmp_path / "h1_decay_per_anomaly.csv", index=False
    )
    be = pd.DataFrame({"signalname": NAMES, "break_even_cost_bps": rng.normal(60, 80, n)})
    be.iloc[:8].to_csv(tmp_path / "h3_net_primary.csv", index=False)
    be.iloc[8:].to_csv(tmp_path / "h3_net_secondary.csv", index=False)
    pd.DataFrame(
        {
            "signalname": NAMES,
            "status": ["pass"] * 5 + ["fail"] * 7,
            "mean_cost_bps_post_pub": rng.uniform(5, 30, n),
            "mean_turnover_post_pub": rng.uniform(0.1, 0.5, n),
        }
    ).to_csv(tmp_path / "costs_summary.csv", index=False)
    pd.DataFrame(
        {
            "signalname": NAMES,
            "mean_bps": np.linspace(10, 120, n),
            "se_bps": np.full(n, 15.0),
            "reject_by": [True] * 4 + [False] * (n - 4),
            "approximate": [False, True] + [False] * (n - 2),
        }
    ).to_csv(tmp_path / "h2_gross.csv", index=False)
    pd.DataFrame({"mean_bps": [50.0], "ci_low_bps": [-80.0], "ci_high_bps": [180.0]}).to_csv(
        tmp_path / "h5_holdout.csv", index=False
    )
    return tmp_path


def test_make_charts_writes_six_files(mc: ModuleType, results: Path, tmp_path: Path) -> None:
    out = tmp_path / "img"
    written = mc.make_charts(results, out)
    assert len(written) == 6
    for name in ("decay", "breakeven", "survivors"):
        assert (out / f"{name}.png").stat().st_size > 1000
        assert (out / f"{name}-dark.png").stat().st_size > 1000


def test_decay_subtitle_numbers_come_from_the_inputs(mc: ModuleType, results: Path) -> None:
    f = mc.decay_facts(results)
    sub = mc.decay_subtitle(f)
    assert "-20.00 bps" in sub and "50.00 bps" in sub and "40%" in sub and "-3.50" in sub
    assert f["post_publication"] == pytest.approx(30.0)


def test_breakeven_subtitle_numbers_come_from_the_inputs(mc: ModuleType, results: Path) -> None:
    df = mc.breakeven_table(results)
    assert len(df) == len(NAMES)
    cost = pd.read_csv(results / "costs_summary.csv")
    charged = cost["mean_cost_bps_post_pub"] / cost["mean_turnover_post_pub"]
    f = mc.breakeven_facts(df)
    assert f["median_charged"] == pytest.approx(float(charged.median()))
    assert f["n_validated"] == 5
    assert f"{charged.median():.2f}" in mc.breakeven_subtitle(f)


def test_survivors_subtitle_numbers_come_from_the_inputs(mc: ModuleType, results: Path) -> None:
    s = mc.survivors_table(results)
    h = pd.read_csv(results / "h5_holdout.csv").iloc[0]
    assert len(s) == 4
    assert s["hi"].iloc[0] == pytest.approx(s["mean_bps"].iloc[0] + 1.96 * 15.0)
    sub = mc.survivors_subtitle(s, h)
    assert sub.startswith("4 gross survivors") and "50.00 bps" in sub
    assert "10.00 to" in sub


def test_picture_md_points_at_the_dark_variant() -> None:
    tag = picture_md("docs/img/x.png", "alt")
    assert "docs/img/x-dark.png" in tag and 'alt="alt"' in tag
