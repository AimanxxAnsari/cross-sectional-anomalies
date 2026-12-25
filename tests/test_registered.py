import pandas as pd

from csa.data.holdout import HOLDOUT
from csa.registered import REGISTERED


def test_registered_holdout_matches_the_loader_lock() -> None:
    assert REGISTERED.first_holdout_month == HOLDOUT.first_month
    assert REGISTERED.last_holdout_month == HOLDOUT.last_month


def test_registered_test_settings() -> None:
    assert REGISTERED.alternative == "greater"
    assert REGISTERED.distribution == "t"
    assert REGISTERED.romano_wolf_n_boot == 10_000
    assert REGISTERED.first_holdout_month == pd.Period("2024-01", freq="M")
