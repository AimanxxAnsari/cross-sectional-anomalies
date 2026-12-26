"""scripts/power_v2.py on synthetic data: pools, calibrated cutoffs, power, calibration."""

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
RESULTS = Path(__file__).resolve().parents[1] / "results"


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
N_BOOT = 199


def test_calibrated_cutoffs_give_nominal_size_on_iid_data() -> None:
    cal = pv2.simulate_pvalues([0.0], 0.01, 0.0, 3000, 999, seed=1)[0]
    cut = pv2.find_cutoffs(cal)
    marginal = (cal < cut).mean(axis=0)
    for rate, alpha in zip(marginal, pv2.ALPHAS, strict=True):
        # p-values sit on a 1/1000 grid, so ties can leave the rate a little under alpha
        assert rate <= alpha + 1e-12 and rate > alpha - 0.007
    fresh = pv2.simulate_pvalues([0.0], 0.01, 0.0, 3000, 999, seed=2)[0]
    res = pv2.rejection_summary(pv2.reject_matrix(fresh, cut))
    # union bound is 0.05; allow 3 Monte Carlo errors on the out-of-sample size
    assert res["reject_any_look"] <= 0.05 + 3 * res["reject_any_look_se"]
    for m, alpha in zip(pv2.LOOKS, pv2.ALPHAS, strict=True):
        rate, se = res[f"reject_marginal_{m}m"], res[f"reject_marginal_{m}m_se"]
        assert abs(rate - alpha) <= 3 * se + 0.006


def test_find_cutoffs_known_answer() -> None:
    p = np.tile(np.arange(1, 101) / 100.0, (3, 1)).T  # uniform grid, 100 paths
    cut = pv2.find_cutoffs(p, (0.01, 0.02, 0.02))
    assert cut == pytest.approx([0.02, 0.03, 0.03])
    assert ((p < cut).mean(axis=0) == [0.01, 0.02, 0.02]).all()
    with pytest.raises(StatsInputError):
        pv2.find_cutoffs(p, (0.01, 0.02))


def test_cutoff_standard_error_is_small_and_positive() -> None:
    cal = pv2.simulate_pvalues([0.0], 0.01, 0.0, 1500, N_BOOT, seed=3)[0]
    se = pv2.cutoff_se(cal, pv2.ALPHAS, n_rep=50)
    assert (se >= 0).all() and (se < 0.05).all()


def test_power_rises_with_sharpe() -> None:
    sharpes = [0.0, 0.5, 1.0, 2.0]
    p = pv2.simulate_pvalues(sharpes, 0.01, 0.0, 400, N_BOOT, seed=4)
    cut = pv2.find_cutoffs(pv2.simulate_pvalues([0.0], 0.01, 0.0, 1500, N_BOOT, seed=5)[0])
    rates = [
        pv2.rejection_summary(pv2.reject_matrix(p[s], cut))["reject_any_look"] for s in range(4)
    ]
    assert rates == sorted(rates)
    assert rates[-1] > 0.5 > rates[0]


def test_shared_bootstrap_matches_registered_function() -> None:
    # 12 months is the first look, 36 the last; the registered test must give the same p-value
    for n in (12, 36):
        x = np.random.default_rng(3).normal(0.001, 0.01, n)
        for kind in ("iid", "hac"):
            se, t_boot = pv2.bootstrap_null_t(x, 499, np.random.default_rng(4), studentise=kind)
            t_obs = x.mean() / se
            mine = (1.0 + (t_boot >= t_obs).sum()) / 500.0
            ref = pooled_mean_bootstrap(
                x,
                block_length=3,
                n_boot=499,
                rng=np.random.default_rng(4),
                alternative="greater",
                studentise=kind,
            ).p_value
            assert mine == pytest.approx(ref)


def test_pvalues_equal_registered_function_on_a_simulated_path() -> None:
    # shifting the mean after the draw must equal drawing the shifted path, same random stream
    vol, phi, sharpe = 0.02, 0.2, 1.0
    for kind in ("iid", "hac"):
        p = pv2.simulate_pvalues([sharpe], vol, phi, 1, 299, seed=7, studentise=kind)[0, 0]
        rng = np.random.default_rng(7)
        noise = pv2.simulate_pool(rng, 36, vol, phi, 0.0)
        shifted = noise + sharpe * vol / math.sqrt(12)
        ref = []
        for n in pv2.LOOKS:
            ref.append(
                pooled_mean_bootstrap(
                    shifted[:n],
                    block_length=3,
                    n_boot=299,
                    rng=rng,
                    alternative="greater",
                    studentise=kind,
                ).p_value
            )
        assert p == pytest.approx(ref)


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
    wide = pd.DataFrame(rng.normal(0.5, 0.04, (400, 3)), columns=["a", "b", "c"])
    wide.index = pd.period_range("1990-01", periods=400, freq="M")
    wide.iloc[:100, 2] = np.nan  # unbalanced: c starts late
    per, corr, rows = pv2.calibrate(wide)
    by = {r["kind"]: r for r in rows}
    assert per["monthly_vol"].to_numpy() == pytest.approx(0.04, rel=0.1)
    assert -1.0 < corr < 1.0
    assert by["pool_balanced"]["n_months"] == 300
    assert by["pool_available"]["n_months"] == 400
    assert by["pool_balanced"]["monthly_vol"] == pytest.approx(0.04 / math.sqrt(3), rel=0.1)
    assert abs(float(by["pool_balanced"]["lag1_autocorr"])) < 0.15
    assert pv2.choose_rule(rows) == "pool_balanced"
    short = [{**r, "n_months": 60.0} if r["kind"] == "pool_balanced" else r for r in rows]
    assert pv2.choose_rule(short) == "pool_available"


def test_simulated_pool_has_requested_volatility_and_autocorrelation() -> None:
    x = pv2.simulate_pool(np.random.default_rng(6), 200_000, 0.02, 0.3, 0.0)
    assert x.std() == pytest.approx(0.02, rel=0.02)
    assert pd.Series(x).autocorr(1) == pytest.approx(0.3, abs=0.02)


def test_per_signal_sharpe_scales_by_diversification() -> None:
    out = pv2.per_signal_sharpe([1.0], pool_vol=0.01, mean_vol=0.04)
    assert out["per_signal_annual_sharpe"].iloc[0] == pytest.approx(0.25)


def test_select_pool_rules_on_synthetic_inputs() -> None:
    gross = pd.DataFrame(
        {
            "signalname": ["a", "b", "c", "d", "e"],
            "mean": [0.01, 0.02, -0.01, 0.01, 0.01],
            "reject_by": [True, False, True, True, False],
            "reject_bh": [True, True, True, True, False],
        }
    )
    extent = pd.DataFrame(
        {
            "signal": ["a", "b", "c", "d", "e"],
            "last_month_pre_holdout": pd.to_datetime(["2023-12-31"] * 3 + ["2022-12-31"] * 2),
            "n_holdout_months": [24, 24, 24, 0, 24],
        }
    )
    wide = pv2.select_pool(gross, extent, "reject_bh")
    assert wide["signalname"].tolist() == ["a", "b", "c", "d"] or wide["signalname"].tolist() == [
        "a",
        "b",
        "d",
    ]
    assert "c" not in wide["signalname"].tolist()  # negative mean
    assert wide.set_index("signalname")["included"].to_dict() == {"a": True, "b": True, "d": False}
    assert wide.set_index("signalname")["in_by_pool"].to_dict() == {
        "a": True,
        "b": False,
        "d": True,
    }
    narrow = pv2.select_pool(gross, extent, "reject_by")
    assert narrow["signalname"].tolist() == ["a", "d"]
    with pytest.raises(StatsInputError):
        pv2.select_pool(gross, extent.iloc[:2], "reject_bh")


def test_written_pool_files_follow_the_rules() -> None:
    gross = pd.read_csv(RESULTS / "h2_gross.csv").set_index("signalname")
    narrow = pd.read_csv(RESULTS / "v2_pool_narrow.csv")
    wide = pd.read_csv(RESULTS / "v2_pool_wide.csv")
    assert list(wide.columns) == ["signalname", "in_by_pool", "last_month", "included", "reason"]
    assert len(wide) == int((gross["reject_bh"] & (gross["mean"] > 0)).sum()) == 40
    assert set(narrow["signalname"]) == set(wide.loc[wide["in_by_pool"], "signalname"])
    assert set(narrow["signalname"]) <= set(wide["signalname"])
    for table in (narrow, wide):
        kept = table.loc[table["included"]]
        assert (kept["last_month"] == "2025-12").all()
        assert (gross.loc[kept["signalname"], "mean"] > 0).all()
        assert (table.loc[~table["included"], "last_month"] < "2025-12").all()
    assert set(narrow.loc[narrow["included"], "signalname"]) <= set(
        wide.loc[wide["included"], "signalname"]
    )
    assert wide["in_by_pool"].tolist() == gross.loc[wide["signalname"], "reject_by"].tolist()


def test_written_results_are_consistent() -> None:
    cut = pd.read_csv(RESULTS / "power_v2_cutoffs.csv")
    res = pd.read_csv(RESULTS / "power_v2_cutoffs_resample.csv")
    size = pd.read_csv(RESULTS / "power_v2_size_check.csv")
    power = pd.read_csv(RESULTS / "power_v2.csv")
    nulls = {"block_resample", "ar1_normal", "ar1_t4"}
    assert set(cut["pool"]) == set(size["pool"]) == set(power["pool"]) == {"narrow", "wide"}
    assert set(size["null"]) == set(power["null"]) == nulls
    for _, r in cut.iterrows():
        assert r["null"] == "robust_min(block_resample,ar1_normal,ar1_t4)"
        assert r["n_paths"] >= 20_000
        assert r["max_count"] == min(r[f"max_count_{n}"] for n in nulls)
        assert r[f"max_count_{r['binding_null'].split('+')[0]}"] == r["max_count"]
        for n in nulls:
            assert r[f"achieved_marginal_{n}"] <= r["alpha"] + 1e-12
            assert r[f"achieved_any_look_{n}"] <= 0.05 + 1e-12
        assert r["equivalent_p"] == pytest.approx(r["max_count"] / (r["n_boot"] + 1))
    for _, g in cut.groupby("pool"):
        assert g["look_months"].tolist() == [12, 24, 36]
    # the robust rule is never looser than the block-resample-only one
    assert (cut["max_count"].to_numpy() <= res["max_count"].to_numpy()).all()
    for _, r in size.iterrows():
        assert r["seed"] == 20261226 and r["n_paths"] >= 10_000
        assert r["size_any_look"] <= 0.05 + 3 * r["size_any_look_se"]
    for _, g in power.groupby(["pool", "null"]):
        assert g["reject_any_look"].is_monotonic_increasing
        assert g["annual_sharpe"].is_monotonic_increasing
        assert g["per_signal_annual_sharpe"].is_monotonic_increasing


def test_net_descriptive_scales_with_the_square_root_of_months() -> None:
    table = pd.read_csv(RESULTS / "power_v2_net_descriptive.csv")
    assert set(table["signal"]) == {"ShortInterest", "VolumeTrend"}
    for _, g in table.groupby("signal"):
        assert g["forward_months"].tolist() == [12, 24, 36]
        half = g["ci_halfwidth_bps_normal"].to_numpy()
        assert half[0] / half[2] == pytest.approx(math.sqrt(3.0))
        assert (g["ci_halfwidth_bps_t"] > g["ci_halfwidth_bps_normal"]).all()


def test_bad_inputs_raise() -> None:
    with pytest.raises(StatsInputError):
        pv2.simulate_pool(np.random.default_rng(0), 36, -0.01, 0.0, 0.0)
    with pytest.raises(StatsInputError):
        pv2.calibrate(pd.DataFrame({"a": [0.1, 0.2], "b": [0.1, 0.3]}))
    with pytest.raises(StatsInputError):
        pv2.simulate_pvalues([0.0], 0.01, 0.0, 0, 99, seed=0)


def test_size_scenarios_known_answer() -> None:
    rows = [
        {"kind": "pool_balanced", "monthly_vol": 0.01, "lag1_autocorr": 0.1, "n_months": 100.0},
        {"kind": "pool_available", "monthly_vol": 0.02, "lag1_autocorr": 0.2, "n_months": 400.0},
    ]
    sc = pv2.size_scenarios(rows, "pool_balanced")
    assert list(sc) == ["other_rule_noise", "phi_plus_1se", "phi_minus_1se", "phi_plus_0.3"]
    assert sc["other_rule_noise"] == (0.02, 0.2)
    assert sc["phi_plus_1se"] == pytest.approx((0.01, 0.2))
    assert sc["phi_minus_1se"] == pytest.approx((0.01, 0.0))
    assert sc["phi_plus_0.3"] == (0.01, 0.3)


def test_hac_null_t_does_not_depend_on_the_mean() -> None:
    x = np.random.default_rng(8).normal(0.0, 0.01, 24)
    a = pv2.bootstrap_null_t(x, 99, np.random.default_rng(1))
    b = pv2.bootstrap_null_t(x + 0.05, 99, np.random.default_rng(1))
    assert a[0] == pytest.approx(b[0])
    assert a[1] == pytest.approx(b[1])


def test_unknown_studentisation_raises() -> None:
    with pytest.raises(StatsInputError):
        pv2.bootstrap_null_t(np.arange(12.0), 9, np.random.default_rng(0), studentise="robust")


def test_hac_cutoffs_hold_size_under_stronger_autocorrelation() -> None:
    # calibrate at phi = 0 and test at phi = 0.3, HAC should drift less than iid
    sizes = {}
    for kind in ("iid", "hac"):
        cal = pv2.simulate_pvalues([0.0], 0.01, 0.0, 3000, 999, seed=5, studentise=kind)[0]
        cut = pv2.find_cutoffs(cal)
        hi = pv2.simulate_pvalues([0.0], 0.01, 0.3, 3000, 999, seed=6, studentise=kind)[0]
        sizes[kind] = pv2.rejection_summary(pv2.reject_matrix(hi, cut))["reject_any_look"]
    assert sizes["hac"] < sizes["iid"]
