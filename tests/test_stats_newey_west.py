"""Newey-West mean: known answers against the plain SE and the AR(1) long-run variance."""

import numpy as np
import pytest

from csa.errors import FrequencyError, StatsInputError
from csa.stats import default_lags, newey_west_matrix, newey_west_mean


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    e = rng.standard_normal(n + 200)
    x = np.zeros_like(e)
    for t in range(1, e.size):
        x[t] = phi * x[t - 1] + e[t]
    return x[200:]


def test_default_lag_rule() -> None:
    assert default_lags(100) == 4
    assert default_lags(600) == 5
    assert default_lags(1) == 1


def test_zero_lags_equals_plain_standard_error(rng: np.random.Generator) -> None:
    x = rng.normal(0.01, 0.05, 300)
    res = newey_west_mean(x, periods_per_year=12, lags=0)
    assert res.se == pytest.approx(x.std(ddof=0) / np.sqrt(300), rel=1e-12)
    assert res.t == pytest.approx(res.mean / res.se, rel=1e-12)
    assert res.annualised_mean == pytest.approx(12 * x.mean(), rel=1e-12)
    assert res.n == 300 and res.lags == 0


def test_autocorrelated_series_gets_larger_se_close_to_analytic(rng: np.random.Generator) -> None:
    n, phi = 60_000, 0.5
    x = _ar1(rng, n, phi)
    iid_se = x.std(ddof=1) / np.sqrt(n)
    res = newey_west_mean(x, periods_per_year=12, lags=40)
    assert res.se > 1.3 * iid_se
    # Long-run variance of a unit-innovation AR(1) is 1 / (1 - phi)^2 = 4.
    analytic_se = np.sqrt(1.0 / (1.0 - phi) ** 2 / n)
    assert res.se == pytest.approx(analytic_se, rel=0.05)
    default = newey_west_mean(x, periods_per_year=12)
    assert default.lags == default_lags(n)
    assert default.se == pytest.approx(analytic_se, rel=0.12)


def test_matrix_matches_scalar(rng: np.random.Generator) -> None:
    x = rng.normal(size=(200, 3))
    means, ses, lags = newey_west_matrix(x)
    for k in range(3):
        one = newey_west_mean(x[:, k], 12)
        assert means[k] == pytest.approx(one.mean, abs=1e-14)
        assert ses[k] == pytest.approx(one.se, rel=1e-12)
        assert lags == one.lags


def test_annualisation_uses_given_frequency(rng: np.random.Generator) -> None:
    x = rng.normal(0.001, 0.01, 500)
    assert newey_west_mean(x, 252).annualised_mean == pytest.approx(252 * x.mean())
    assert newey_west_mean(x, 12).annualised_mean == pytest.approx(12 * x.mean())


@pytest.mark.parametrize("bad", [0, -12, float("nan"), float("inf")])
def test_bad_periods_per_year(bad: float, rng: np.random.Generator) -> None:
    with pytest.raises(FrequencyError):
        newey_west_mean(rng.normal(size=50), bad)


def test_bad_inputs(rng: np.random.Generator) -> None:
    ok = rng.normal(size=50)
    with pytest.raises(StatsInputError):
        newey_west_mean([], 12)
    with pytest.raises(StatsInputError):
        newey_west_mean(ok[:3], 12)
    with pytest.raises(StatsInputError):
        newey_west_mean(np.where(np.arange(50) == 7, np.nan, ok), 12)
    with pytest.raises(StatsInputError):
        newey_west_mean(ok.reshape(5, 10), 12)
    with pytest.raises(StatsInputError):
        newey_west_mean(ok, 12, lags=-1)
    with pytest.raises(StatsInputError):
        newey_west_mean(ok, 12, lags=50)
    with pytest.raises(StatsInputError):
        newey_west_mean(np.full(50, 0.01), 12)


def test_p_value_alternatives_and_distributions(rng: np.random.Generator) -> None:
    from scipy import stats

    x = rng.normal(0.004, 0.03, 120)
    two = newey_west_mean(x, 12)
    assert two.alternative == "two-sided" and two.distribution == "normal"
    assert two.p_value == pytest.approx(2 * stats.norm.sf(abs(two.t)), abs=1e-12)
    greater = newey_west_mean(x, 12, alternative="greater")
    less = newey_west_mean(x, 12, alternative="less")
    assert greater.p_value == pytest.approx(stats.norm.sf(two.t), abs=1e-12)
    assert greater.p_value + less.p_value == pytest.approx(1.0, abs=1e-12)
    t_ref = newey_west_mean(x, 12, alternative="greater", distribution="t")
    assert t_ref.distribution == "t"
    assert t_ref.p_value == pytest.approx(stats.t.sf(two.t, df=119), abs=1e-12)
    assert t_ref.p_value > greater.p_value
    with pytest.raises(StatsInputError):
        newey_west_mean(x, 12, alternative="bigger")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        newey_west_mean(x, 12, distribution="chi2")  # type: ignore[arg-type]
