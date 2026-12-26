"""calibrate_lower_cutoffs matches the lower-tail calibration of power_v2_lower_tail.py."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.v2.calibration import ROBUST_NULL
from csa.v2.lower_tail import calibrate_lower_cutoffs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
N_PATHS = 40
N_BOOT = 99


def load_script() -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "power_v2_lower_tail", SCRIPTS / "power_v2_lower_tail.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["power_v2_lower_tail"] = mod
    spec.loader.exec_module(mod)
    return mod


def panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    idx = pd.period_range("2000-01", periods=60, freq="M").to_timestamp(how="end").normalize()
    return pd.DataFrame(rng.normal(0.003, 0.02, (60, 3)), index=idx, columns=["A", "B", "C"])


def test_matches_the_script_calibration() -> None:
    mod = load_script()
    frame = panel()
    series = frame[["A", "B"]].mean(axis=1).to_numpy()
    counts = {
        null: mod.lower_tail_counts(
            series, n_paths=N_PATHS, n_boot=N_BOOT, seed=mod.SEED_CAL, null=null, n_jobs=1
        )
        for null in mod.SIZE_NULLS
    }
    want = mod.robust_lower_cutoffs(counts, n_boot=N_BOOT)
    got = calibrate_lower_cutoffs(frame, ["A", "B"], min_months=36, n_paths=N_PATHS, n_boot=N_BOOT)
    assert got.max_count == want.max_count
    assert got.achieved_marginal == want.achieved_marginal
    assert got.achieved_any_look == want.achieved_any_look
    assert got.null == ROBUST_NULL
    assert got.n_paths == N_PATHS


def test_jobs_do_not_change_the_answer_and_short_panels_are_refused() -> None:
    frame = panel()
    one = calibrate_lower_cutoffs(frame, ["A"], min_months=36, n_paths=N_PATHS, n_boot=N_BOOT)
    two = calibrate_lower_cutoffs(
        frame, ["A"], min_months=36, n_paths=N_PATHS, n_boot=N_BOOT, n_jobs=2
    )
    assert one.max_count == two.max_count
    with pytest.raises(StatsInputError):
        calibrate_lower_cutoffs(frame, ["A"], n_paths=N_PATHS, n_boot=N_BOOT)  # needs 120 months
