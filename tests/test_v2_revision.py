"""Revision check: R2 = 1 - SSE/SST around the old mean, flag below 0.95."""

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.v2.revision import R2_THRESHOLD, revision_r2, revision_table


def series(values: np.ndarray, start: str = "2010-01") -> pd.Series:
    idx = pd.period_range(start, periods=len(values), freq="M").to_timestamp(how="end").normalize()
    return pd.Series(values, index=idx)


def test_identical_series_has_r2_one(rng: np.random.Generator) -> None:
    x = series(rng.normal(0.005, 0.02, 120))
    res = revision_r2(x, x.copy())
    assert res.r2 == pytest.approx(1.0)
    assert res.corr2 == pytest.approx(1.0)
    assert not res.changed


def test_scaled_series_has_corr2_one_but_r2_below_one(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.005, 0.02, 120))
    new = old * 0.5
    res = revision_r2(new, old)
    assert res.corr2 == pytest.approx(1.0)
    # SSE = 0.25 * sum(old^2) and SST is around the mean, so R2 sits below 0.95 by that formula.
    expected = 1.0 - 0.25 * float(np.sum(old.to_numpy() ** 2)) / float(
        np.sum((old.to_numpy() - old.mean()) ** 2)
    )
    assert res.r2 == pytest.approx(expected)
    assert res.r2 < R2_THRESHOLD
    assert res.r2_below_threshold
    assert res.changed


def test_threshold_boundary(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.0, 0.02, 120))
    noise = rng.normal(0.0, 0.01, 120)
    new = old + noise
    res = revision_r2(new, old)
    # Exactly at the threshold is not flagged; one hair above it is.
    at = revision_r2(new, old, threshold=res.r2)
    above = revision_r2(new, old, threshold=res.r2 + 1e-9)
    assert not at.r2_below_threshold
    assert above.r2_below_threshold
    assert res.threshold == R2_THRESHOLD


def test_window_cuts_start_and_end() -> None:
    old = series(np.linspace(0.0, 1.0, 90), "2020-01")  # 2020-01 to 2027-06
    new = old.copy()
    new.iloc[:12] += 5.0  # 2020 differs, but it is before first_month
    new.iloc[-6:] += 5.0  # 2027 differs, but it is after 2025-12
    res = revision_r2(new, old, first_month="2021-01")
    assert res.n_common == 60  # 2021-01 to 2025-12
    assert res.r2 == pytest.approx(1.0)


def test_end_is_capped_at_2025_12(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.0, 0.02, 200), "2012-01")  # runs to 2028-08
    new = old.copy()
    new.iloc[-12:] += 1.0
    res = revision_r2(new, old, last_month="2030-12")
    assert res.n_common == len(old.loc[:"2025-12-31"])
    assert res.r2 == pytest.approx(1.0)


def test_month_missing_in_one_series_is_reported(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.0, 0.02, 60))
    new = old.drop(old.index[[5, 9]])
    res = revision_r2(new, old)
    assert res.months_only_old == ("2010-06", "2010-10")
    assert res.months_only_new == ()
    assert res.changed
    assert res.n_common == 58


def test_nan_counts_as_missing(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.0, 0.02, 60))
    new = old.copy()
    new.iloc[3] = np.nan
    res = revision_r2(new, old)
    assert res.months_only_old == ("2010-04",)


def test_bad_inputs_raise() -> None:
    short = series(np.arange(5.0))
    with pytest.raises(StatsInputError):
        revision_r2(short, short)
    flat = series(np.ones(60))
    with pytest.raises(StatsInputError):
        revision_r2(flat, flat)
    with pytest.raises(StatsInputError):
        revision_r2(pd.Series([1.0] * 20), pd.Series([1.0] * 20))


def test_revision_table_rows(rng: np.random.Generator) -> None:
    old = series(rng.normal(0.0, 0.02, 80))
    rows = []
    for name, _scale in (("A", 1.0), ("B", 2.0)):
        for d, v in old.items():
            rows.append((name, d, v))
    old_long = pd.DataFrame(rows, columns=["signalname", "date", "ret"])
    new_long = old_long.copy()
    new_long.loc[new_long["signalname"] == "B", "ret"] *= 2.0
    tab = revision_table(new_long, old_long, {"A": "2010-01", "B": "2010-01"})
    assert tab.set_index("signal").loc["A", "changed"] == False  # noqa: E712
    assert tab.set_index("signal").loc["B", "changed"] == True  # noqa: E712
    assert tab.set_index("signal").loc["B", "corr2"] == pytest.approx(1.0)
