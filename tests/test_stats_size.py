"""Empirical size of the Newey-West t-test at small T under iid normal nulls."""

import pytest

from csa.errors import StatsInputError
from csa.stats import nw_size_study


def _by_key(results: tuple) -> dict:  # type: ignore[type-arg]
    return {(r.n, r.distribution): r for r in results}


def test_size_at_small_t_is_inflated_and_t_reference_helps() -> None:
    res = _by_key(nw_size_study((24, 60, 120), n_sims=8000, seed=1))
    for n in (24, 60, 120):
        assert res[(n, "t")].size <= res[(n, "normal")].size
    # Default lags: 2 at T=24. The normal reference over-rejects clearly (about 9% at nominal 5%).
    assert res[(24, "normal")].lags == 2
    assert res[(24, "normal")].size > 0.075
    assert res[(24, "normal")].size < 0.12
    # Size improves as T grows.
    assert res[(120, "normal")].size < res[(60, "normal")].size < res[(24, "normal")].size
    assert res[(120, "t")].size == pytest.approx(0.06, abs=0.012)


def test_no_lags_t_reference_is_close_to_nominal() -> None:
    res = _by_key(nw_size_study((24,), n_sims=8000, lags=0, seed=2))
    assert res[(24, "t")].size == pytest.approx(0.055, abs=0.012)


def test_size_study_errors() -> None:
    with pytest.raises(StatsInputError):
        nw_size_study((4,))
    with pytest.raises(StatsInputError):
        nw_size_study(level=0.0)
    with pytest.raises(StatsInputError):
        nw_size_study(alternative="up")  # type: ignore[arg-type]
