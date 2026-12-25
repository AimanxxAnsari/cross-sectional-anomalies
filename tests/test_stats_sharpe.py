"""Sharpe, PSR, expected max Sharpe and deflated Sharpe against hand-computed values."""

import math

import numpy as np
import pytest
from scipy import stats

from csa.errors import FrequencyError, StatsInputError
from csa.stats import (
    annualise_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)


def test_psr_hand_computed() -> None:
    # sr 0.2, benchmark 0.1, n 61, skew -0.5, kurtosis 4:
    # variance term = 1 + 0.5 * 0.2 + 0.75 * 0.04 = 1.13, z = 0.1 * sqrt(60) / sqrt(1.13) = 0.7287.
    assert probabilistic_sharpe_ratio(0.2, 61, -0.5, 4.0, 0.1) == pytest.approx(0.7669, abs=1e-4)


def test_psr_is_half_at_benchmark() -> None:
    assert probabilistic_sharpe_ratio(0.15, 120, 0.3, 5.0, 0.15) == pytest.approx(0.5, abs=1e-12)
    returns = np.random.default_rng(5).normal(0.01, 0.04, 200)
    sr = sharpe_ratio(returns, 12)
    psr = probabilistic_sharpe_ratio(sr.per_period, sr.n, sr.skewness, sr.kurtosis, sr.per_period)
    assert psr == pytest.approx(0.5, abs=1e-12)


def test_expected_max_sharpe_hand_computed() -> None:
    # sqrt(0.01) * ((1 - g) * z(0.99) + g * z(1 - 1 / (100 e))) with z(0.99) = 2.32635.
    assert expected_max_sharpe(100, 0.01) == pytest.approx(0.25306, abs=1e-4)
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(1000, 0.01) > expected_max_sharpe(100, 0.01)


def test_deflated_sharpe_matches_independent_computation(rng: np.random.Generator) -> None:
    returns = rng.normal(0.012, 0.04, 240)
    trials = rng.normal(0.05, 0.08, 50)
    res = deflated_sharpe_ratio(returns, trials, periods_per_year=12)
    sr = returns.mean() / returns.std(ddof=1)
    g = 0.5772156649015329
    sr0 = trials.std(ddof=1) * (
        (1 - g) * stats.norm.ppf(1 - 1 / 50) + g * stats.norm.ppf(1 - 1 / (50 * math.e))
    )
    skew, kurt = stats.skew(returns), stats.kurtosis(returns, fisher=False)
    z = (sr - sr0) * math.sqrt(239) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert res.deflated == pytest.approx(stats.norm.cdf(z), abs=1e-10)
    assert res.expected_max_per_period == pytest.approx(sr0, abs=1e-12)
    assert res.expected_max_annualised == pytest.approx(sr0 * math.sqrt(12), abs=1e-12)
    assert res.deflated < res.psr_vs_zero


def test_monthly_and_daily_annualised_sharpe_agree() -> None:
    gen = np.random.default_rng(7)
    daily = gen.normal(0.0006, 0.01, 21 * 12 * 40)
    monthly = daily.reshape(-1, 21).sum(axis=1)
    sr_daily = sharpe_ratio(daily, 252).annualised
    sr_monthly = sharpe_ratio(monthly, 12).annualised
    assert sr_monthly == pytest.approx(sr_daily, rel=0.1)
    assert annualise_sharpe(0.1, 12) == pytest.approx(0.1 * math.sqrt(12))
    assert sharpe_ratio(monthly, 12).annualised == pytest.approx(
        sharpe_ratio(monthly, 12).per_period * math.sqrt(12)
    )


def test_risk_free_is_subtracted() -> None:
    r = np.random.default_rng(2).normal(0.01, 0.04, 100)
    assert sharpe_ratio(r, 12, rf=0.002).per_period == pytest.approx(
        sharpe_ratio(r - 0.002, 12).per_period
    )


def test_sharpe_errors() -> None:
    ok = np.random.default_rng(1).normal(size=50)
    with pytest.raises(StatsInputError):
        sharpe_ratio([], 12)
    with pytest.raises(StatsInputError):
        sharpe_ratio(ok[:3], 12)
    with pytest.raises(StatsInputError):
        sharpe_ratio(np.append(ok, np.nan), 12)
    with pytest.raises(StatsInputError):
        sharpe_ratio(np.full(50, 0.01), 12)
    for bad in (0, -1, float("nan")):
        with pytest.raises(FrequencyError):
            sharpe_ratio(ok, bad)
        with pytest.raises(FrequencyError):
            annualise_sharpe(0.1, bad)
    with pytest.raises(StatsInputError):
        probabilistic_sharpe_ratio(0.1, 1)
    with pytest.raises(StatsInputError):
        probabilistic_sharpe_ratio(0.9, 100, 5.0, 3.0)
    with pytest.raises(StatsInputError):
        expected_max_sharpe(0, 0.01)
    with pytest.raises(StatsInputError):
        expected_max_sharpe(10, -1.0)
    with pytest.raises(StatsInputError):
        deflated_sharpe_ratio(ok, [0.1], 12)
