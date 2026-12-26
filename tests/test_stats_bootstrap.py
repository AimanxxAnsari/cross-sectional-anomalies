"""Block bootstrap and Romano-Wolf: dependence is preserved, error rates and power behave."""

import numpy as np
import pytest

from csa.errors import StatsInputError
from csa.stats import (
    block_bootstrap_indices,
    default_block_length,
    newey_west_mean,
    pooled_mean_bootstrap,
    romano_wolf,
)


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


def test_romano_wolf_one_sided_direction(rng: np.random.Generator) -> None:
    x = _panel(rng, 600, 40, rho=0.3, n_true=5, sharpe=1.0)
    x[:, 5:10] -= 1.0 * 0.05 / np.sqrt(12)  # five clearly negative means
    greater = romano_wolf(x, n_boot=400, rng=2, alternative="greater")
    less = romano_wolf(x, n_boot=400, rng=2, alternative="less")
    two = romano_wolf(x, n_boot=400, rng=2)
    assert greater.alternative == "greater" and two.alternative == "two-sided"
    assert greater.reject[:5].all() and not greater.reject[5:10].any()
    assert less.reject[5:10].all() and not less.reject[:5].any()
    assert two.reject[:10].all()
    # One-sided is more powerful in the right direction.
    assert np.all(greater.pvalues_adjusted[:5] <= two.pvalues_adjusted[:5] + 1e-12)


def test_romano_wolf_hac_studentisation_recorded(rng: np.random.Generator) -> None:
    x = _panel(rng, 300, 10, rho=0.3, n_true=2, sharpe=1.5)
    res = romano_wolf(x, n_boot=200, rng=4, alternative="greater", studentisation="hac")
    assert res.studentisation == "hac" and res.hac_lags == 5
    assert res.reject[:2].all()
    iid = romano_wolf(x, n_boot=200, rng=4, alternative="greater")
    assert iid.studentisation == "iid" and iid.hac_lags is None
    with pytest.raises(StatsInputError):
        romano_wolf(x, studentisation="robust")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        romano_wolf(x, alternative="up")  # type: ignore[arg-type]


@pytest.mark.slow
def test_romano_wolf_hac_familywise_error_under_ar1_null() -> None:
    gen = np.random.default_rng(21)
    n, k, sims, phi = 240, 20, 150, 0.3
    hits = 0
    for _ in range(sims):
        e = gen.standard_normal((n + 50, k)) + np.sqrt(0.5 / (1 - 0.5)) * gen.standard_normal(
            (n + 50, 1)
        )
        x = np.zeros_like(e)
        for t in range(1, n + 50):
            x[t] = phi * x[t - 1] + e[t]
        res = romano_wolf(x[50:], n_boot=199, rng=gen, alternative="greater", studentisation="hac")
        hits += int(res.reject.any())
    rate = hits / sims
    # Block bootstrap with 240 months is a little liberal; allow Monte Carlo error plus 0.03.
    assert rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / sims) + 0.03, rate


def test_pooled_mean_bootstrap_planted_mean_detected(rng: np.random.Generator) -> None:
    x = rng.normal(0.05 / np.sqrt(12), 0.05, 600)  # annualised Sharpe 1.0
    res = pooled_mean_bootstrap(x, n_boot=1000, rng=rng)
    assert res.p_value < 0.01 and res.alternative == "greater"
    assert res.ci_low < res.mean < res.ci_high and res.ci_low > 0
    assert res.mean == pytest.approx(x.mean(), abs=1e-15)
    wrong_way = pooled_mean_bootstrap(x, n_boot=1000, rng=rng, alternative="less")
    assert wrong_way.p_value > 0.95
    two = pooled_mean_bootstrap(x, n_boot=1000, rng=rng, alternative="two-sided")
    assert two.p_value < 0.01


def test_pooled_mean_bootstrap_noise_rejects_at_about_nominal_rate() -> None:
    gen = np.random.default_rng(8)
    sims = 600
    p = np.array(
        [
            pooled_mean_bootstrap(gen.standard_normal(120), n_boot=299, rng=gen).p_value
            for _ in range(sims)
        ]
    )
    rate = float((p <= 0.05).mean())
    # Block bootstrap is slightly liberal at T = 120 (about 0.055 in larger runs).
    assert 0.02 <= rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / sims) + 0.01, rate


def test_pooled_mean_bootstrap_errors() -> None:
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(np.ones(50))
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(np.zeros((10, 2)))
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap([0.1] * 5)
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(np.random.default_rng(0).normal(size=50), ci_level=1.0)


def test_pooled_mean_bootstrap_allows_twelve_months_but_not_eleven() -> None:
    x = np.random.default_rng(11).normal(0.01, 0.02, 12)
    res = pooled_mean_bootstrap(x, block_length=3, n_boot=199, rng=1)
    assert res.n == 12 and 0.0 < res.p_value <= 1.0
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(x[:11], block_length=3, n_boot=199, rng=1)
    # romano_wolf keeps its own, stricter minimum of 20 months
    with pytest.raises(StatsInputError):
        romano_wolf(np.random.default_rng(0).normal(size=(12, 3)), n_boot=50)


def _unbalance(gen: np.random.Generator, x: np.ndarray, min_len: int = 60) -> np.ndarray:
    """Blank out a random head and tail of each column, keeping at least min_len months."""
    out = x.copy()
    n, k = x.shape
    for j in range(k):
        length = int(gen.integers(min_len, n + 1))
        start = int(gen.integers(0, n - length + 1))
        out[:start, j] = np.nan
        out[start + length :, j] = np.nan
    return out


def test_romano_wolf_no_nan_matches_per_series_newey_west(rng: np.random.Generator) -> None:
    from csa.stats import newey_west_mean

    x = _panel(rng, 200, 4, rho=0.3, n_true=1)
    x[:30, 1] = np.nan
    x[150:, 2] = np.nan
    x[:10, 3] = np.nan
    x[190:, 3] = np.nan
    res = romano_wolf(x, n_boot=50, rng=1, alternative="greater", studentisation="hac")
    for j in range(4):
        col = x[~np.isnan(x[:, j]), j]
        nw = newey_west_mean(col, 12.0)
        assert res.n_obs[j] == col.size
        assert res.means[j] == pytest.approx(nw.mean, abs=1e-15)
        assert res.t_stats[j] == pytest.approx(nw.t, rel=1e-10)
        assert res.hac_lags_by_anomaly is not None and res.hac_lags_by_anomaly[j] == nw.lags
    assert res.n == 200


def test_romano_wolf_unadjusted_p_does_not_depend_on_other_columns(
    rng: np.random.Generator,
) -> None:
    # The resampled calendar is shared, so a column's own p-value cannot change when other
    # columns are added to or removed from the panel.
    x = _unbalance(rng, _panel(rng, 150, 5, rho=0.4), 60)
    for stud in ("iid", "hac"):
        full = romano_wolf(x, n_boot=120, rng=5, studentisation=stud)  # type: ignore[arg-type]
        alone = romano_wolf(x[:, 2:3], n_boot=120, rng=5, studentisation=stud)  # type: ignore[arg-type]
        assert full.pvalues_unadjusted[2] == pytest.approx(alone.pvalues_unadjusted[0], abs=1e-15)


def test_romano_wolf_nan_input_errors() -> None:
    gen = np.random.default_rng(0)
    x = gen.normal(size=(60, 3))
    short = x.copy()
    short[10:, 1] = np.nan  # only 10 observed months
    with pytest.raises(StatsInputError):
        romano_wolf(short)
    inf = x.copy()
    inf[3, 0] = np.inf
    with pytest.raises(StatsInputError):
        romano_wolf(inf)
    flat = x.copy()
    flat[:, 2] = 0.01
    with pytest.raises(StatsInputError):
        romano_wolf(flat)
    with pytest.raises(StatsInputError):
        romano_wolf(x, studentisation="hac", hac_lags=-1)


def test_romano_wolf_unbalanced_planted_effects_recovered() -> None:
    gen = np.random.default_rng(31)
    x = _panel(gen, 480, 30, rho=0.3, n_true=5, sharpe=1.5)
    x = _unbalance(gen, x, 240)
    res = romano_wolf(x, n_boot=999, rng=2, alternative="greater", studentisation="hac")
    assert res.reject[:5].sum() >= 4
    assert res.reject[5:].sum() <= 1
    assert np.all(res.n_obs >= 240)
    assert np.all(res.pvalues_adjusted >= res.pvalues_unadjusted - 1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("studentisation", ["iid", "hac"])
def test_romano_wolf_unbalanced_familywise_error_near_nominal(studentisation: str) -> None:
    gen = np.random.default_rng(41)
    sims = 150
    hits = 0
    for _ in range(sims):
        x = _unbalance(gen, _panel(gen, 300, 25, rho=0.4), 60)
        res = romano_wolf(
            x,
            n_boot=199,
            rng=gen,
            alternative="greater",
            studentisation=studentisation,  # type: ignore[arg-type]
        )
        hits += int(res.reject.any())
    rate = hits / sims
    # Short staggered samples run a little liberal, as in the balanced case.
    assert rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / sims) + 0.03, rate


# ---- HAC studentisation of the pooled bootstrap -------------------------------------------


def test_pooled_iid_is_unchanged_by_the_hac_option() -> None:
    # Values recorded from the code before the studentise option existed (seed 7 data, seed 11).
    x = np.random.default_rng(7).standard_normal(36) * 0.01 + 0.002
    res = pooled_mean_bootstrap(x, block_length=3, n_boot=999, rng=11)
    assert res.t_stat == -1.7528834904017683
    assert res.p_value == 0.955
    assert res.studentisation == "iid" and res.hac_lags is None
    explicit = pooled_mean_bootstrap(x, block_length=3, n_boot=999, rng=11, studentise="iid")
    assert explicit == res


def test_pooled_hac_t_matches_newey_west_and_records_lags() -> None:
    x = np.random.default_rng(5).standard_normal(36) * 0.01 + 0.001
    res = pooled_mean_bootstrap(x, block_length=3, n_boot=199, rng=1, studentise="hac")
    nw = newey_west_mean(x, 12)
    assert res.t_stat == pytest.approx(nw.t)
    assert res.studentisation == "hac" and res.hac_lags == nw.lags == 3
    # the lag rule at the three looks of the v2 forward test
    for n, lags in ((12, 2), (24, 2), (36, 3)):
        out = pooled_mean_bootstrap(x[:n] if n < 36 else x, n_boot=99, rng=1, studentise="hac")
        assert out.hac_lags == lags


def test_pooled_hac_p_value_close_to_iid_on_iid_data() -> None:
    gen = np.random.default_rng(21)
    gaps = []
    for _ in range(25):
        x = gen.standard_normal(120) * 0.01 + 0.0008
        a = pooled_mean_bootstrap(x, n_boot=499, rng=3).p_value
        b = pooled_mean_bootstrap(x, n_boot=499, rng=3, studentise="hac").p_value
        gaps.append(abs(a - b))
    assert float(np.mean(gaps)) < 0.05


def test_pooled_hac_size_closer_to_nominal_than_iid_under_ar1() -> None:
    gen = np.random.default_rng(99)
    phi, n, reps = 0.3, 60, 400
    reject = {"iid": 0, "hac": 0}
    for _ in range(reps):
        e = gen.standard_normal(n + 50)
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, x.size):
            x[t] = phi * x[t - 1] + e[t]
        x = x[50:]
        seed = int(gen.integers(1 << 30))
        for kind in reject:
            p = pooled_mean_bootstrap(x, block_length=3, n_boot=199, rng=seed, studentise=kind)  # type: ignore[arg-type]
            reject[kind] += int(p.p_value < 0.05)
    iid_gap = abs(reject["iid"] / reps - 0.05)
    hac_gap = abs(reject["hac"] / reps - 0.05)
    assert hac_gap < iid_gap


def test_pooled_studentise_errors() -> None:
    x = np.random.default_rng(0).standard_normal(30)
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(x, studentise="robust")  # type: ignore[arg-type]
    with pytest.raises(StatsInputError):
        pooled_mean_bootstrap(np.ones(30), studentise="hac")
