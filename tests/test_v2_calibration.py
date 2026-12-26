"""csa.v2.calibration: count rule, calibrated cutoffs, boundaries, validation, determinism."""

import numpy as np
import pytest

from csa.errors import StatsInputError
from csa.stats import pooled_mean_bootstrap
from csa.v2.calibration import (
    CalibratedCutoffs,
    _look_counts,
    calibrate_cutoffs,
    cutoffs_from_counts,
    look_rejects,
    null_counts,
)

SMALL = {"n_paths": 400, "n_boot": 199}


def _series(n: int = 120, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.004, 0.02, n)


def test_block_resample_on_iid_data_gives_rates_near_the_alphas() -> None:
    x = _series(240, 1)
    cal = calibrate_cutoffs(x, n_paths=3000, n_boot=499, seed=11)
    fresh = null_counts(x, n_paths=3000, n_boot=499, seed=12)[0]
    rej = fresh <= np.asarray(cal.max_count)
    for k, alpha in enumerate(cal.alphas):
        # counts sit on a grid of 1/500, so the rate can fall a little under alpha
        assert cal.achieved_marginal[k] <= alpha + 1e-12
        assert cal.achieved_marginal[k] > alpha - 0.008
        se = np.sqrt(alpha * (1 - alpha) / 3000)
        assert abs(rej[:, k].mean() - alpha) <= 4 * se + 0.008
    assert cal.achieved_any_look <= sum(cal.alphas) + 1e-12
    assert rej.any(axis=1).mean() <= 0.05 + 4 * np.sqrt(0.05 * 0.95 / 3000)


@pytest.mark.parametrize("n", [12, 24, 36])
def test_count_rule_equals_the_p_value_rule(n: int) -> None:
    x = _series(n, n)
    shift = 0.0
    # same stream: one look drawn straight from the registered function
    res = pooled_mean_bootstrap(
        x + shift, block_length=3, n_boot=299, rng=np.random.default_rng(4), studentise="hac"
    )
    mine = _look_counts(x, np.array([shift]), 299, 3, np.random.default_rng(4))[0]
    assert mine == round(res.p_value * 300)


def test_shifted_counts_match_the_registered_function_on_a_shifted_series() -> None:
    x = _series(24, 9)
    shift = 0.01
    res = pooled_mean_bootstrap(
        x + shift, block_length=3, n_boot=299, rng=np.random.default_rng(6), studentise="hac"
    )
    mine = _look_counts(x, np.array([shift]), 299, 3, np.random.default_rng(6))[0]
    assert mine == round(res.p_value * 300)


def test_look_rejects_boundaries() -> None:
    cut = CalibratedCutoffs(
        looks=(12, 24, 36),
        alphas=(0.01, 0.02, 0.02),
        max_count=(26, 110, 147),
        n_boot=10_000,
        n_paths=20_000,
        block_length=3,
        seed=1,
        null="block_resample",
        achieved_marginal=(0.01, 0.02, 0.02),
        achieved_any_look=0.04,
    )
    for k, m in enumerate(cut.max_count):
        assert look_rejects(m, k, cut)
        assert not look_rejects(m + 1, k, cut)
        assert look_rejects(1, k, cut)
    with pytest.raises(StatsInputError):
        look_rejects(0, 0, cut)
    with pytest.raises(StatsInputError):
        look_rejects(5, 3, cut)


def test_max_count_known_answer() -> None:
    counts = np.tile(np.arange(1, 101)[:, None], (1, 3))  # 100 paths, counts 1..100
    cut = cutoffs_from_counts(
        counts,
        looks=(12, 24, 36),
        alphas=(0.01, 0.02, 0.05),
        n_boot=99,
        block_length=3,
        seed=0,
        null="block_resample",
    )
    assert cut.max_count == (1, 2, 5)
    assert cut.achieved_marginal == pytest.approx((0.01, 0.02, 0.05))
    assert cut.achieved_any_look == pytest.approx(0.05)


@pytest.mark.parametrize(
    "bad",
    [
        {"noise_months": np.array([])},
        {"noise_months": np.full(40, 0.01)},
        {"noise_months": np.append(_series(40), np.nan)},
        {"noise_months": _series(35)},
        {"noise_months": _series(60), "looks": (24, 12, 36)},
        {"noise_months": _series(60), "looks": (12, 12, 36)},
        {"noise_months": _series(60), "alphas": (0.01, 0.02, 1.0)},
        {"noise_months": _series(60), "alphas": (0.0, 0.02, 0.02)},
        {"noise_months": _series(60), "alphas": (0.01, 0.02)},
        {"noise_months": _series(60), "null": "bogus"},
        {"noise_months": _series(60), "n_paths": 0},
    ],
)
def test_bad_inputs_raise(bad: dict[str, object]) -> None:
    kwargs: dict[str, object] = {**SMALL, **bad}
    with pytest.raises(StatsInputError):
        calibrate_cutoffs(**kwargs)  # type: ignore[arg-type]


def test_determinism_and_worker_count_independence() -> None:
    x = _series(80, 2)
    a = calibrate_cutoffs(x, n_paths=120, n_boot=99, seed=5)
    b = calibrate_cutoffs(x, n_paths=120, n_boot=99, seed=5)
    assert a == b
    c = null_counts(x, n_paths=40, n_boot=99, seed=5)
    d = null_counts(x, n_paths=40, n_boot=99, seed=5, n_jobs=2)
    assert (c == d).all()
    assert (null_counts(x, n_paths=40, n_boot=99, seed=6) != c).any()


def test_ar1_nulls_run_and_shifts_lower_counts() -> None:
    x = _series(80, 3)
    for null in ("ar1_normal", "ar1_t4"):
        c = null_counts(x, n_paths=60, n_boot=99, seed=1, null=null, sharpes=(0.0, 1.5))
        assert c.shape == (2, 60, 3)
        assert (c[1] <= c[0]).all()
    assert calibrate_cutoffs(x, null="ar1_normal", **SMALL).null == "ar1_normal"


def test_robust_cutoffs_are_the_minimum_and_dominated() -> None:
    from csa.v2.calibration import ROBUST_NULL, calibrate_robust_cutoffs

    x = _series(80, 4)
    kw = {"n_paths": 300, "n_boot": 199, "seed": 7}
    rob = calibrate_robust_cutoffs(x, **kw)
    assert rob.null == ROBUST_NULL
    assert [d.null for d in rob.per_null] == ["block_resample", "ar1_normal", "ar1_t4"]
    for k in range(3):
        assert rob.max_count[k] == min(d.max_count[k] for d in rob.per_null)
        for d in rob.per_null:
            assert rob.max_count[k] <= d.max_count[k]
            assert d.robust_achieved_marginal[k] <= rob.alphas[k] + 1e-12
    single = calibrate_cutoffs(x, null="ar1_normal", **kw)  # type: ignore[arg-type]
    assert single.max_count == next(d for d in rob.per_null if d.null == "ar1_normal").max_count
    assert rob.achieved_any_look <= sum(rob.alphas) + 1e-12


def test_robust_cutoffs_deterministic_and_validated() -> None:
    from csa.v2.calibration import calibrate_robust_cutoffs

    x = _series(80, 5)
    kw = {"n_paths": 120, "n_boot": 99, "seed": 3}
    a = calibrate_robust_cutoffs(x, **kw)
    assert a == calibrate_robust_cutoffs(x, **kw)
    assert a == calibrate_robust_cutoffs(x, n_jobs=2, **kw)
    two = calibrate_robust_cutoffs(x, nulls=("block_resample", "ar1_normal"), **kw)
    assert two.null == "robust_min(block_resample,ar1_normal)"
    for bad in ((), ("bogus",), ("ar1_normal", "ar1_normal")):
        with pytest.raises(StatsInputError):
            calibrate_robust_cutoffs(x, nulls=bad, **kw)
