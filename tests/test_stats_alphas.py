"""Factor alpha: planted alpha and betas are recovered, misaligned data is refused."""

import numpy as np
import pandas as pd
import pytest

from csa.errors import FrequencyError, StatsInputError
from csa.stats import factor_alpha

ALPHA = 0.002
BETAS = {"mkt": 1.0, "smb": 0.5, "hml": -0.3}


def _data(rng: np.random.Generator, n: int = 600) -> tuple[pd.Series, pd.DataFrame]:
    dates = pd.date_range("1970-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(rng.normal(0.0, 0.04, (n, 3)), index=dates, columns=list(BETAS))
    noise = rng.normal(0.0, 0.01, n)
    y = ALPHA + factors.to_numpy() @ np.array(list(BETAS.values())) + noise
    return pd.Series(y, index=dates, name="anom"), factors


def test_recovers_planted_alpha_and_betas(rng: np.random.Generator) -> None:
    y, f = _data(rng)
    res = factor_alpha(y, f, periods_per_year=12)
    assert abs(res.alpha - ALPHA) < 4 * res.alpha_se
    for name, beta in BETAS.items():
        i = res.factor_names.index(name)
        assert abs(res.beta(name) - beta) < 4 * res.beta_ses[i]
    assert res.annualised_alpha == pytest.approx(12 * res.alpha)
    assert res.n == 600 and res.n_dropped == 0
    assert res.r_squared > 0.9


def test_point_estimates_match_least_squares(rng: np.random.Generator) -> None:
    y, f = _data(rng, 120)
    res = factor_alpha(y, f, 12, lags=3)
    x = np.column_stack([np.ones(120), f.to_numpy()])
    coef = np.linalg.lstsq(x, y.to_numpy(), rcond=None)[0]
    assert res.alpha == pytest.approx(coef[0], abs=1e-12)
    assert res.betas == pytest.approx(tuple(coef[1:]), abs=1e-12)
    assert res.lags == 3


def test_missing_factor_date_raises_unless_allowed(rng: np.random.Generator) -> None:
    y, f = _data(rng, 200)
    f_missing = f.drop(f.index[50])
    with pytest.raises(StatsInputError, match="missing or NaN"):
        factor_alpha(y, f_missing, 12)
    res = factor_alpha(y, f_missing, 12, max_drop_fraction=0.01)
    assert res.n == 199 and res.n_dropped == 1


def test_nan_and_duplicates_and_shape_errors(rng: np.random.Generator) -> None:
    y, f = _data(rng, 100)
    y_nan = y.copy()
    y_nan.iloc[3] = np.nan
    with pytest.raises(StatsInputError):
        factor_alpha(y_nan, f, 12)
    dup = pd.concat([f, f.iloc[:1]])
    with pytest.raises(StatsInputError):
        factor_alpha(y, dup, 12)
    with pytest.raises(StatsInputError):
        factor_alpha(y.iloc[:0], f, 12)
    with pytest.raises(StatsInputError):
        factor_alpha(y.iloc[:10], f.iloc[:10], 12)
    with pytest.raises(StatsInputError):
        factor_alpha(y, f, 12, lags=1000)
    with pytest.raises(FrequencyError):
        factor_alpha(y, f, 0)


def test_one_sided_p_values_and_records(rng: np.random.Generator) -> None:
    from scipy import stats

    y, f = _data(rng)
    two = factor_alpha(y, f, 12)
    gt = factor_alpha(y, f, 12, alternative="greater", distribution="t")
    assert two.alternative == "two-sided" and two.distribution == "normal"
    assert two.alpha_p_value == pytest.approx(2 * stats.norm.sf(abs(two.alpha_t)), abs=1e-12)
    assert gt.alternative == "greater" and gt.distribution == "t"
    assert gt.alpha_p_value == pytest.approx(stats.t.sf(gt.alpha_t, df=600 - 3 - 1), abs=1e-12)
    assert len(gt.beta_p_values) == 3
    with pytest.raises(StatsInputError):
        factor_alpha(y, f, 12, alternative="up")  # type: ignore[arg-type]
