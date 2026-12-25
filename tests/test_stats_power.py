"""Power simulation: planted effects are found, pure noise respects the nominal error rate."""

import numpy as np
import pytest

from csa.errors import FrequencyError, StatsInputError
from csa.stats import simulate_power


def test_planted_effects_have_high_power_and_controlled_fdr() -> None:
    res = simulate_power(600, 100, 10, 1.0, 0.3, "bh", q=0.05, n_sims=30, seed=1)
    assert res.detection_rate >= 0.95
    assert res.realised_fdr <= 0.10


def test_same_seed_is_deterministic() -> None:
    a = simulate_power(240, 20, 2, 0.8, 0.3, "by", n_sims=10, seed=5)
    b = simulate_power(240, 20, 2, 0.8, 0.3, "by", n_sims=10, seed=5)
    assert a == b


@pytest.mark.parametrize("procedure", ["bh", "by", "holm", "bonferroni"])
def test_pure_noise_false_discoveries_at_or_below_nominal(procedure: str) -> None:
    q, sims = 0.05, 400
    res = simulate_power(240, 50, 0, 0.0, 0.5, procedure, q=q, n_sims=sims, seed=3)  # type: ignore[arg-type]
    assert np.isnan(res.detection_rate)
    # The slack covers Monte Carlo error and the small finite-sample size error of HAC t-tests.
    assert res.realised_fdr <= q + 3 * res.realised_fdr_se + 0.015
    assert res.fwer == pytest.approx(res.realised_fdr, abs=1e-12)


def test_more_signal_means_more_power() -> None:
    weak = simulate_power(240, 30, 5, 0.3, 0.2, "bh", n_sims=40, seed=2)
    strong = simulate_power(240, 30, 5, 1.0, 0.2, "bh", n_sims=40, seed=2)
    assert strong.detection_rate > weak.detection_rate


@pytest.mark.slow
def test_romano_wolf_power_and_noise() -> None:
    planted = simulate_power(600, 40, 4, 1.0, 0.3, "romano_wolf", n_sims=20, seed=4, n_boot=200)
    assert planted.detection_rate >= 0.9
    noise = simulate_power(240, 20, 0, 0.0, 0.5, "romano_wolf", n_sims=150, seed=6, n_boot=199)
    assert noise.fwer <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 150)


def test_power_errors() -> None:
    with pytest.raises(StatsInputError):
        simulate_power(10, 20, 2, 1.0, 0.3)
    with pytest.raises(StatsInputError):
        simulate_power(240, 20, 25, 1.0, 0.3)
    with pytest.raises(StatsInputError):
        simulate_power(240, 20, 2, 1.0, 1.0)
    with pytest.raises(StatsInputError):
        simulate_power(240, 20, 2, 1.0, 0.3, q=1.5)
    with pytest.raises(StatsInputError):
        simulate_power(240, 20, 2, 1.0, 0.3, procedure="nope")  # type: ignore[arg-type]
    with pytest.raises(FrequencyError):
        simulate_power(240, 20, 2, 1.0, 0.3, periods_per_year=0)


def test_one_sided_test_passes_through_and_is_recorded() -> None:
    two = simulate_power(240, 30, 5, 0.5, 0.2, "bh", n_sims=40, seed=2)
    one = simulate_power(240, 30, 5, 0.5, 0.2, "bh", n_sims=40, seed=2, alternative="greater")
    t_ref = simulate_power(
        240, 30, 5, 0.5, 0.2, "bh", n_sims=40, seed=2, alternative="greater", distribution="t"
    )
    assert (two.alternative, two.distribution) == ("two-sided", "normal")
    assert (one.alternative, one.distribution) == ("greater", "normal")
    assert t_ref.distribution == "t"
    assert one.detection_rate >= two.detection_rate
    assert t_ref.detection_rate <= one.detection_rate
    with pytest.raises(StatsInputError):
        simulate_power(240, 20, 2, 1.0, 0.3, alternative="up")  # type: ignore[arg-type]


def test_fdp_is_zero_when_nothing_is_rejected() -> None:
    res = simulate_power(60, 20, 0, 0.0, 0.0, "bonferroni", q=0.05, n_sims=50, seed=9)
    # FDP is 0 when there are no rejections, so the mean FDP equals the FWER here (all nulls true).
    assert res.realised_fdr == pytest.approx(res.fwer, abs=1e-12)
