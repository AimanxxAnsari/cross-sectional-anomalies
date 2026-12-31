"""Tests for csa.revision.survivors2 (revision round 2, B1 to B6). Post-registration.

The difference-in-means test is checked on synthetic series with a known difference before it
is run on returns. The series have unequal month coverage, and the months outside the overlap
have a very different mean, so a naive difference of full-sample means fails these tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.revision.survivors2 import (
    by_adjust,
    diff_in_means,
    one_sided_mde_bps,
    spec_grid,
    two_sided_mde_bps,
    zero_by_start,
)


def _months(start: str, n: int) -> pd.PeriodIndex:
    return pd.period_range(start, periods=n, freq="M")


def _zero_mean_noise(n: int, seed: int) -> np.ndarray:
    """Noise with mean exactly zero, so the true difference equals the mean we set."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.03, size=n)
    return x - x.mean()


def _known_pair(delta: float, seed: int = 1) -> tuple[pd.Series, pd.Series]:
    """Original 2000-01 to 2019-12, alternative 2010-01 to 2023-12, difference delta on overlap.

    Outside the overlap the original runs at +5% a month and the alternative at 0, which would
    dominate a naive full-sample comparison.
    """
    idx_o = _months("2000-01", 240)
    idx_a = _months("2010-01", 168)
    common = _months("2010-01", 120)
    eps = _zero_mean_noise(120, seed)
    o_common = pd.Series(0.01 + eps, index=common)
    a_common = o_common - delta
    o_early = pd.Series(0.05, index=_months("2000-01", 120))
    a_late = pd.Series(0.0, index=_months("2020-01", 48))
    original = pd.concat([o_early, o_common]).reindex(idx_o)
    alternative = pd.concat([a_common, a_late]).reindex(idx_a)
    return original, alternative


def test_known_difference_is_recovered_exactly() -> None:
    original, alternative = _known_pair(0.004)
    res = diff_in_means(original, alternative)
    assert res.n_common == 120
    assert res.estimate_bps == pytest.approx(40.0, abs=1e-9)
    assert res.first_month == "2010-01"
    assert res.last_month == "2019-12"


def test_naive_full_sample_difference_would_fail() -> None:
    original, alternative = _known_pair(0.004)
    naive = original.mean() - alternative.mean()
    assert abs(naive * 1e4 - 40.0) > 100.0


def test_sign_follows_original_minus_alternative() -> None:
    original, alternative = _known_pair(-0.002)
    assert diff_in_means(original, alternative).estimate_bps == pytest.approx(-20.0, abs=1e-9)


def test_two_sided_p_matches_student_t_with_n_minus_one_df() -> None:
    original, alternative = _known_pair(0.001, seed=7)
    res = diff_in_means(original, alternative)
    expected = 2.0 * sps.t.sf(abs(res.t), res.n_common - 1)
    assert res.p_two_sided == pytest.approx(expected, rel=1e-9)


def test_interval_is_t_critical_times_standard_error() -> None:
    original, alternative = _known_pair(0.001, seed=3)
    res = diff_in_means(original, alternative)
    half = (res.ci_high_bps - res.ci_low_bps) / 2.0
    assert half == pytest.approx(sps.t.ppf(0.975, res.n_common - 1) * res.se_bps, rel=1e-9)
    assert res.ci_low_bps < res.estimate_bps < res.ci_high_bps


def test_internal_gaps_count_missing_common_months() -> None:
    original, alternative = _known_pair(0.001)
    alternative = alternative.drop(alternative.index[[10, 11, 12]])
    res = diff_in_means(original, alternative)
    assert res.n_common == 117
    assert res.internal_gaps == 3


def test_too_short_overlap_raises() -> None:
    original, alternative = _known_pair(0.001)
    with pytest.raises(StatsInputError, match="common months"):
        diff_in_means(original.iloc[:200], alternative.iloc[:40])


def test_by_single_signal_is_unadjusted() -> None:
    assert by_adjust([0.001], missing_as_one=False) == [pytest.approx(0.001)]


def test_by_counts_missing_signals_as_one_when_asked() -> None:
    # Family of two with the second untested: c(2) = 1.5, so the first p is 1.5 * 2 * 0.001.
    out = by_adjust([0.001, None], missing_as_one=True)
    assert out[0] == pytest.approx(0.003, rel=1e-9)
    assert np.isnan(out[1])
    out_tested = by_adjust([0.001, None], missing_as_one=False)
    assert out_tested[0] == pytest.approx(0.001, rel=1e-9)


def test_by_empty_family_raises() -> None:
    with pytest.raises(StatsInputError):
        by_adjust([None, None], missing_as_one=False)


def test_mde_conventions_known_answers() -> None:
    assert two_sided_mde_bps(1.0) == pytest.approx(1.959964 + 0.841621, abs=1e-5)
    assert one_sided_mde_bps(1.0) == pytest.approx(1.644854 + 0.841621, abs=1e-5)
    with pytest.raises(StatsInputError):
        two_sided_mde_bps(0.0)


def _spec_table() -> pd.DataFrame:
    rows = []
    for measure, vals in {"raw": [0, 1, 2, 11], "capm": [13, 13, 13]}.items():
        for corr in ("by", "bh", "holm"):
            for i, v in enumerate(vals):
                start = "2006-01" if i == 0 else "all"
                rows.append(
                    {
                        "measure": measure,
                        "correction": corr,
                        "n_survivors": v,
                        "n_tested": 0 if (measure == "raw" and i == 3 and corr == "by") else 5,
                        "sample_start": start,
                    }
                )
    return pd.DataFrame(rows)


def test_spec_grid_pooled_median_and_counts() -> None:
    grid = spec_grid(_spec_table())
    raw_pooled = grid.loc[(grid["measure"] == "raw") & (grid["correction"] == "pooled")].iloc[0]
    assert raw_pooled["n_specs"] == 12
    assert raw_pooled["median"] == pytest.approx(1.5)
    assert raw_pooled["n_zero"] == 3
    assert raw_pooled["n_ge_11"] == 3
    raw_by = grid.loc[(grid["measure"] == "raw") & (grid["correction"] == "by")].iloc[0]
    assert raw_by["n_specs"] == 4
    assert raw_by["median"] == pytest.approx(1.5)


def test_zero_by_start_counts_untestable_specs() -> None:
    out = zero_by_start(_spec_table())
    pooled = out.loc[(out["correction"] == "pooled") & (out["sample_start"] == "2006-01")]
    # Each of the three raw corrections has its zero specification in the 2006 start.
    assert int(pooled["n_zero_specs"].iloc[0]) == 3
    untestable = out.loc[out["sample_start"] == "not testable (n_tested 0)"]
    assert int(untestable["n_zero_specs"].iloc[0]) == 1
