"""scripts/run_exploratory.py on synthetic fixtures: labels, file names and the maths."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from synthetic_study import N_FAIL, N_PASS, N_PLACEBO, N_PLANTED, N_PRED, build_inputs

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
N_BOOT = 200


def _load(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def modules() -> tuple[ModuleType, ModuleType]:
    return _load("run_registered"), _load("run_exploratory")


@pytest.fixture(scope="module")
def explored(modules, tmp_path_factory: pytest.TempPathFactory):
    reg, exp = modules
    paths = build_inputs(tmp_path_factory.mktemp("fixture"))
    reg.run(paths, n_boot=N_BOOT)
    paths["predictors"] = paths["out_dir"] / "no_such_predictors.parquet"
    frames = exp.run(paths, n_boot=N_BOOT, rebuild=False)
    return paths, frames


def test_every_output_is_labelled_and_named_exploratory(explored) -> None:
    paths, frames = explored
    assert len(frames) >= 4
    for stem, frame in frames.items():
        assert stem.startswith("exploratory_")
        assert (frame["label"].str.startswith("EXPLORATORY")).all()
        assert "not pre-registered" in frame["label"].iloc[0]
        written = pd.read_csv(paths["out_dir"] / f"{stem}.csv")
        assert written["label"].iloc[0] == frame["label"].iloc[0]


def test_dsr_top5_orders_by_t_and_uses_family_size(explored) -> None:
    _, frames = explored
    d = frames["exploratory_dsr_top5"]
    assert len(d) == 5
    assert d["t"].is_monotonic_decreasing
    assert (d["n_trials"] == N_PRED - 1).all()
    assert set(d["signalname"]) >= {f"S{i:02d}" for i in range(N_PLANTED - 1)}
    assert d["dsr_deflated"].between(0, 1).all()


def test_placebo_groups_cover_every_placebo(explored) -> None:
    _, frames = explored
    g = frames["exploratory_placebo_groups"].set_index("group")
    assert g.loc["all_placebos", "n"] == N_PLACEBO
    assert g.loc["variant_of_predictor", "n"] + g.loc["other_placebo", "n"] == N_PLACEBO
    assert g.loc["quarterly", "n"] + g.loc["not_quarterly", "n"] == N_PLACEBO
    assert g.loc["h2_family", "n"] == N_PRED - 1
    assert (g["share_p_below_q"].between(0, 1)).all()


def test_cost_sensitivity_registered_matches_and_cheaper_costs_raise_net(explored) -> None:
    paths, frames = explored
    c = frames["exploratory_cost_sensitivity"]
    registered = pd.read_csv(paths["out_dir"] / "h3_net_primary.csv")
    row = c[(c["variant"] == "registered") & (c["family"] == "primary")].iloc[0]
    assert row["mean_net_bps"] == pytest.approx(registered["mean_bps"].mean(), abs=1e-9)
    assert row["survivors_by"] == registered["reject_by"].sum()
    for fam in ("primary", "secondary"):
        sub = c[c["family"] == fam].set_index("variant")
        assert (
            sub.loc["half_spread_x0.5", "mean_net_bps"]
            > sub.loc["half_spread_x0.75", "mean_net_bps"]
        )
        assert sub.loc["half_spread_x0.75", "mean_net_bps"] > sub.loc["registered", "mean_net_bps"]
        # No month has a filled share above 0.5 in the fixture, so nothing changes.
        assert sub.loc["exclude_filled_share_gt_0.5", "mean_net_bps"] == pytest.approx(
            sub.loc["registered", "mean_net_bps"]
        )


def test_scaled_costs_is_exact_and_filled_filter_drops_months(modules) -> None:
    _, exp = modules
    costs = pd.DataFrame(
        {
            "signalname": "A",
            "month": pd.period_range("2000-01", periods=4, freq="M"),
            "cost": [0.01, 0.02, 0.03, 0.04],
            "turnover": 0.5,
            "filled_share": [0.0, 0.6, 0.5, 0.9],
        }
    )
    assert exp.scaled_costs(costs, 0.5)["cost"].tolist() == [0.005, 0.01, 0.015, 0.02]
    dropped = exp.drop_filled_months(costs, 0.5)
    assert dropped["cost"].isna().tolist() == [False, True, False, True]  # 0.5 itself stays
    assert costs["cost"].notna().all()  # the input is not modified


def test_cut_spread_floors_at_zero_and_only_after_the_cutoff(modules) -> None:
    _, exp = modules
    spread = pd.DataFrame(
        {
            "permno": [1, 1, 1, 2],
            "month": [100, 200, 200, 200],
            "value": [0.01, 0.01, 0.001, np.nan],
        }
    )
    out = exp.cut_spread(spread, 0.0025, 150)
    assert out["value"].iloc[0] == 0.01  # before the cutoff
    assert out["value"].iloc[1] == pytest.approx(0.0075)
    assert out["value"].iloc[2] == 0.0  # floored, not negative
    assert np.isnan(out["value"].iloc[3])  # missing stays missing
    assert spread["value"].iloc[1] == 0.01  # input untouched


def test_h4_robustness_variants_and_leverage(explored, modules) -> None:
    _, exp = modules
    _, frames = explored
    h = frames["exploratory_h4_robustness"].set_index("variant")
    assert h.loc["all_rebuilt", "n"] == N_PASS + N_FAIL
    assert h.loc["validated_only", "n"] == N_PASS
    assert h.loc["without_highest_leverage", "n"] == N_PASS + N_FAIL - 3
    hat = exp.leverage(pd.Series([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert hat.idxmax() == 4 and hat.sum() == pytest.approx(2.0)  # trace of the hat matrix
