"""Block bootstrap and Romano-Wolf: dependence is preserved, error rates and power behave."""

import numpy as np
import pytest

from csa.errors import StatsInputError
from csa.stats import block_bootstrap_indices, default_block_length, romano_wolf


def _panel(
    rng: np.random.Generator, n: int, k: int, rho: float, n_true: int = 0, sharpe: float = 1.0
) -> np.ndarray:
    common = rng.standard_normal((n, 1))
    x = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((n, k))
    x = 0.05 * x
    x[:, :n_true] += sharpe * 0.05 / np.sqrt(12)
    return x


def test_default_block_length() -> None:
    assert default_block_length(600) == 9
    assert default_block_length(1) == 1


def test_indices_shape_range_and_block_structure() -> None:
    rng = np.random.default_rng(1)
    idx = block_bootstrap_indices(500, 200, 10, rng, "stationary")
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    restarts = (idx[:, 1:] != (idx[:, :-1] + 1) % 500).mean()
    assert restarts == pytest.approx(1 / 10, abs=0.01)
    moving = block_bootstrap_indices(500, 5, 10, rng, "moving")
    jumps = moving[:, 1:] != (moving[:, :-1] + 1) % 500
    assert not jumps[:, (np.arange(1, 500) % 10) != 0].any()


def test_same_seed_same_indices() -> None:
    a = block_bootstrap_indices(100, 10, 5, 42)
    b = block_bootstrap_indices(100, 10, 5, 42)
    assert np.array_equal(a, b)


def test_cross_correlation_and_serial_dependence_preserved(rng: np.random.Generator) -> None:
    n = 1000
    common = rng.standard_normal((n, 1))
    x = 0.6**0.5 * common + 0.4**0.5 * rng.standard_normal((n, 4))
    idx = block_bootstrap_indices(n, 300, 10, rng)
    corr_orig = np.corrcoef(x, rowvar=False)
    corr_boot = np.mean([np.corrcoef(x[i], rowvar=False) for i in idx], axis=0)
    assert np.abs(corr_boot - corr_orig).max() < 0.05
    assert corr_boot[0, 1] == pytest.approx(0.6, abs=0.08)
    # Serial dependence inside blocks: AR(1) with phi 0.7 keeps most of its lag-1 correlation.
    e = rng.standard_normal(n + 100)
    ar = np.zeros_like(e)
    for t in range(1, e.size):
        ar[t] = 0.7 * ar[t - 1] + e[t]
    ar = ar[100:]
    acf = np.mean([np.corrcoef(ar[i][1:], ar[i][:-1])[0, 1] for i in idx])
    assert acf > 0.5


def test_romano_wolf_planted_effects_recovered(rng: np.random.Generator) -> None:
    x = _panel(rng, 600, 100, rho=0.3, n_true=10, sharpe=1.0)
    res = romano_wolf(x, alpha=0.05, n_boot=500, rng=rng)
    assert res.reject[:10].sum() >= 9
    assert res.reject[10:].sum() <= 1
    assert np.all(res.pvalues_adjusted >= res.pvalues_unadjusted - 1e-12)
    single = romano_wolf(x, alpha=0.05, n_boot=500, rng=1, stepdown=False)
    step = romano_wolf(x, alpha=0.05, n_boot=500, rng=1, stepdown=True)
    assert np.all(step.pvalues_adjusted <= single.pvalues_adjusted + 1e-12)
    assert res.t_stats[:10].mean() > 4.0


def test_romano_wolf_single_series_close_to_normal_pvalue(rng: np.random.Generator) -> None:
    from scipy import stats

    x = _panel(rng, 600, 1, rho=0.0) + 0.0015
    res = romano_wolf(x, n_boot=3000, rng=3)
    normal_p = 2 * stats.norm.sf(abs(res.t_stats[0]))
    assert res.pvalues_adjusted[0] == pytest.approx(normal_p, abs=0.04)


@pytest.mark.slow
def test_romano_wolf_familywise_error_on_correlated_noise() -> None:
    gen = np.random.default_rng(11)
    sims = 200
    any_false = [
        romano_wolf(_panel(gen, 240, 30, rho=0.5), n_boot=199, rng=gen).reject.any()
        for _ in range(sims)
    ]
    rate = float(np.mean(any_false))
    assert rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / sims)


def test_bootstrap_errors() -> None:
    with pytest.raises(StatsInputError):
        romano_wolf(np.zeros((10, 3)))
    with pytest.raises(StatsInputError):
        romano_wolf(np.full((50, 3), np.nan))
    with pytest.raises(StatsInputError):
        romano_wolf(np.ones((50, 3)))
    with pytest.raises(StatsInputError):
        romano_wolf(np.random.default_rng(0).normal(size=(50, 3)), alpha=1.5)
    with pytest.raises(StatsInputError):
        romano_wolf(np.random.default_rng(0).normal(size=50))
    with pytest.raises(StatsInputError):
        block_bootstrap_indices(50, 10, 100)
    with pytest.raises(StatsInputError):
        block_bootstrap_indices(50, 0, 5)
    with pytest.raises(StatsInputError):
        block_bootstrap_indices(50, 10, 5, method="nope")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        block_bootstrap_indices(50, 10, 5, rng=1.5)  # type: ignore[arg-type]
