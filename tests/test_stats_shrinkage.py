"""Known-answer tests for the empirical Bayes shrinkage estimator."""

import numpy as np
import pytest

from csa.errors import StatsInputError
from csa.stats import fit_hyperparameters, shrink


def test_equal_se_matches_closed_form() -> None:
    rng = np.random.default_rng(1)
    m = rng.normal(0.5, 2.0, size=50)
    se = np.full(50, 1.2)
    mu0, tau2 = fit_hyperparameters(m, se)
    assert mu0 == pytest.approx(m.mean(), abs=1e-9)
    assert tau2 == pytest.approx(max(0.0, np.var(m, ddof=0) - 1.2**2), rel=1e-6)


def test_equal_se_boundary_gives_zero_tau() -> None:
    # Spread of m is smaller than se, so the closed form clips at zero.
    m = np.array([0.1, -0.1, 0.05, -0.05, 0.0])
    res = shrink(m, np.full(5, 1.0))
    assert res.tau2 == 0.0
    assert res.mu0 == pytest.approx(m.mean())


def test_identical_means_give_zero_tau_and_posterior_at_mu0() -> None:
    m = np.full(6, 0.7)
    se = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    res = shrink(m, se)
    assert res.tau2 == 0.0
    np.testing.assert_allclose(res.posterior_mean, res.mu0)
    np.testing.assert_allclose(res.posterior_sd, 0.0)
    np.testing.assert_allclose(res.prob_positive, 1.0)


def test_tiny_se_leaves_posterior_at_observed() -> None:
    m = np.array([1.0, -2.0, 3.0, 0.5, 4.0])
    res = shrink(m, np.full(5, 1e-9))
    np.testing.assert_allclose(res.posterior_mean, m, atol=1e-6)
    np.testing.assert_allclose(res.weight, 1.0, atol=1e-6)


def test_heavy_noise_shrinks_towards_mu0() -> None:
    m = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    se = np.array([0.01, 0.01, 0.01, 0.01, 50.0])
    res = shrink(m, se)
    assert res.weight[-1] < 0.01
    assert abs(res.posterior_mean[-1] - res.mu0) < 0.1 * abs(m[-1] - res.mu0)


def test_score_is_zero_at_interior_optimum() -> None:
    rng = np.random.default_rng(2)
    se = rng.uniform(0.5, 3.0, size=200)
    m = rng.normal(1.0, 2.0, size=200) + rng.normal(0.0, se)
    mu0, tau2 = fit_hyperparameters(m, se)
    assert tau2 > 0.0
    from csa.stats.shrinkage import marginal_log_likelihood

    base = marginal_log_likelihood(m, se, mu0, tau2)
    for d in (-0.05, 0.05):
        assert marginal_log_likelihood(m, se, mu0, tau2 * (1 + d)) <= base + 1e-9


def test_simulation_recovers_hyperparameters() -> None:
    rng = np.random.default_rng(20261226)
    n = 4000
    se = rng.uniform(0.5, 2.0, size=n)
    mu = rng.normal(1.5, 2.0, size=n)
    m = mu + rng.normal(0.0, se)
    res = shrink(m, se)
    assert res.mu0 == pytest.approx(1.5, abs=0.1)
    assert res.tau == pytest.approx(2.0, abs=0.1)
    # Shrinking should beat the raw means in squared error against the truth.
    assert np.mean((res.posterior_mean - mu) ** 2) < np.mean((m - mu) ** 2)


def test_posterior_formulas_and_probability() -> None:
    m = np.array([2.0, -1.0, 0.5, 3.0])
    se = np.array([1.0, 0.5, 2.0, 1.5])
    res = shrink(m, se)
    w = res.tau2 / (res.tau2 + se**2)
    np.testing.assert_allclose(res.weight, w)
    np.testing.assert_allclose(res.posterior_mean, w * m + (1 - w) * res.mu0)
    np.testing.assert_allclose(res.posterior_sd, np.sqrt(w) * se)
    assert np.all((res.prob_positive >= 0) & (res.prob_positive <= 1))


@pytest.mark.parametrize(
    ("means", "se"),
    [
        ([1.0, 2.0, 3.0], [1.0, -1.0, 1.0]),
        ([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]),
        ([1.0, np.nan, 3.0], [1.0, 1.0, 1.0]),
        ([1.0, 2.0, 3.0], [1.0, np.inf, 1.0]),
        ([1.0, 2.0, 3.0], [1.0, 1.0]),
        ([1.0, 2.0], [1.0, 1.0]),
        ([], []),
    ],
)
def test_bad_inputs_raise(means: list[float], se: list[float]) -> None:
    with pytest.raises(StatsInputError):
        shrink(means, se)
