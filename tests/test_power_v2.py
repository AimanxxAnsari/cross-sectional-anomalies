"""scripts/power_v2.py on synthetic data: size of the cumulative rule, power, calibration."""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.stats import pooled_mean_bootstrap

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load() -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("power_v2", SCRIPTS / "power_v2.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["power_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


pv2 = _load()
N_PATHS = 600
N_BOOT = 199


def test_size_of_cumulative_rule_is_near_or_below_five_percent() -> None:
    res = pv2.simulate_rule(0.0, 0.01, 0.0, N_PATHS, N_BOOT, seed=1)
    # alpha spent is 0.05 in total, so the union bound is 0.05; allow 3 Monte Carlo errors
    assert res["reject_any_look"] <= 0.05 + 3 * res["reject_any_look_se"] + 0.01


def test_power_rises_with_sharpe() -> None:
    rates = [
        pv2.simulate_rule(s, 0.01, 0.0, 300, N_BOOT, seed=2)["reject_any_look"]
        for s in (0.0, 0.5, 1.0, 2.0)
    ]
    assert rates == sorted(rates)
    assert rates[-1] > 0.5 > rates[0]


def test_bootstrap_matches_registered_function_when_long_enough() -> None:
    x = np.random.default_rng(3).normal(0.001, 0.01, 36)
    mine = pv2.bootstrap_p_greater(x, 499, np.random.default_rng(4))
    ref = pooled_mean_bootstrap(
        x, block_length=3, n_boot=499, rng=np.random.default_rng(4), alternative="greater"
    ).p_value
    assert mine == pytest.approx(ref)


def test_analytic_mde_known_answer() -> None:
    row = pv2.analytic_mde(12, 0.01, 0.0)
    # (1.6449 + 0.8416) * sqrt(12 / 12)
    assert row["mde_annual_sharpe_iid"] == pytest.approx(2.4865, abs=1e-3)
    assert row["mde_annual_sharpe_ar1"] == pytest.approx(row["mde_annual_sharpe_iid"])
    assert pv2.analytic_mde(48, 0.01, 0.0)["mde_annual_sharpe_iid"] == pytest.approx(
        1.2433, abs=1e-3
    )


def test_calibrate_recovers_noise_and_ignores_the_mean() -> None:
    rng = np.random.default_rng(5)
    wide = pd.DataFrame(
        rng.normal(0.5, 0.04, (400, 3)),
        columns=["a", "b", "c"],  # big mean, vol 0.04
    )
    per, corr, pool = pv2.calibrate(wide)
    assert per["monthly_vol"].to_numpy() == pytest.approx(0.04, rel=0.1)
    assert corr.shape == (3, 3) and np.allclose(np.diag(corr), 1.0)
    assert pool["monthly_vol"] == pytest.approx(0.04 / math.sqrt(3), rel=0.1)
    assert abs(pool["lag1_autocorr"]) < 0.15


def test_simulated_pool_has_requested_volatility_and_autocorrelation() -> None:
    x = pv2.simulate_pool(np.random.default_rng(6), 200_000, 0.02, 0.3, 0.0)
    assert x.std() == pytest.approx(0.02, rel=0.02)
    assert pd.Series(x).autocorr(1) == pytest.approx(0.3, abs=0.02)


def test_per_signal_sharpe_scales_by_diversification() -> None:
    out = pv2.per_signal_sharpe([1.0], pool_vol=0.01, mean_vol=0.04)
    assert out["per_signal_annual_sharpe"].iloc[0] == pytest.approx(0.25)


def test_bad_inputs_raise() -> None:
    with pytest.raises(StatsInputError):
        pv2.simulate_pool(np.random.default_rng(0), 36, -0.01, 0.0, 0.0)
    with pytest.raises(StatsInputError):
        pv2.calibrate(pd.DataFrame({"a": [0.1, 0.2], "b": [0.1, 0.3]}))
    with pytest.raises(StatsInputError):
        pv2.simulate_rule(0.0, 0.01, 0.0, 10, 99, looks=(12, 24), alphas=(0.05,))
