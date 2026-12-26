"""scripts/run_rw_seed_stability.py on synthetic fixtures: labels, seeds and the registered seed."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from synthetic_study import N_PASS, N_PLANTED, build_inputs

from csa.registered import REGISTERED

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
    return _load("run_registered"), _load("run_rw_seed_stability")


@pytest.fixture(scope="module")
def stability(modules, tmp_path_factory: pytest.TempPathFactory):
    reg, rw = modules
    paths = build_inputs(tmp_path_factory.mktemp("fixture"))
    registered = reg.run(paths, n_boot=N_BOOT)
    paths = {k: paths[k] for k in rw.DEFAULT_PATHS}
    return paths, registered, rw.run(paths, n_boot=N_BOOT)


def test_files_written_and_labelled(stability) -> None:
    paths, _, frames = stability
    assert set(frames) == {
        "exploratory_rw_seeds",
        "exploratory_rw_seeds_summary",
        "exploratory_rw_seeds_survivors",
    }
    for stem, frame in frames.items():
        assert (frame["label"] == "EXPLORATORY (not pre-registered)").all(), stem
        assert (paths["out_dir"] / f"{stem}.csv").exists()


def test_ten_alternative_seeds_plus_registered(stability) -> None:
    _, _, frames = stability
    surv = frames["exploratory_rw_seeds_survivors"]
    for fam in ("h2", "h3_primary"):
        s = surv[surv["family"] == fam]
        assert s["seed"].nunique() == 11 and len(s) == 11
        assert (s["seed_role"] == "registered").sum() == 1
        assert s.loc[s["seed_role"] == "registered", "seed"].iloc[0] == REGISTERED.seed
        assert REGISTERED.seed not in set(s.loc[s["seed_role"] == "alternative", "seed"])


def test_registered_seed_reproduces_the_registered_run(stability) -> None:
    _, registered, frames = stability
    near = frames["exploratory_rw_seeds"]
    reg_rows = near[near["seed_role"] == "registered"]
    for fam, stem in (("h2", "h2_gross"), ("h3_primary", "h3_net_primary")):
        want = registered[stem].set_index("signalname")["p_rw"]
        got = reg_rows[reg_rows["family"] == fam].set_index("signalname")["p_rw"]
        pd.testing.assert_series_equal(got, want.loc[got.index], check_names=False)


def test_planted_signals_are_caught_by_every_seed(stability) -> None:
    _, _, frames = stability
    surv = frames["exploratory_rw_seeds_survivors"]
    s = surv[surv["family"] == "h3_primary"]
    assert (s["n_rw_survivors"] >= N_PLANTED - 1).all()
    assert (s["n_rw_survivors"] <= N_PASS).all()


def test_summary_orders_min_median_max(stability) -> None:
    _, _, frames = stability
    s = frames["exploratory_rw_seeds_summary"]
    assert len(s) > 0
    assert (s["p_rw_min"] <= s["p_rw_median"]).all()
    assert (s["p_rw_median"] <= s["p_rw_max"]).all()
    assert (s["n_seeds"] == 10).all()
    near = frames["exploratory_rw_seeds"]
    assert (near.groupby(["family", "signalname"])["p_rw"].min() < 0.2).all()
