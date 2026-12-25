import numpy as np
import pandas as pd
import pytest

from csa.costs.errors import CostInputError
from csa.costs.spreads import monthly_leg_spreads


def test_leg_means_and_coverage():
    members = pd.DataFrame(
        {"permno": [1, 2, 3, 4], "month": [10, 10, 10, 10], "leg": [1, 1, -1, -1]}
    )
    spread = pd.DataFrame(
        {"permno": [1, 2, 3, 4], "month": [10] * 4, "value": [0.02, 0.04, 0.01, np.nan]}
    )
    out = monthly_leg_spreads(members, spread).iloc[0]
    assert out["long_mean"] == pytest.approx(0.03)
    assert out["short_mean"] == pytest.approx(0.01)
    assert (out["valid_long"], out["valid_short"], out["n_short"]) == (2, 1, 2)


def test_spread_uses_holding_month_row():
    members = pd.DataFrame({"permno": [1], "month": [10], "leg": [1]})
    spread = pd.DataFrame({"permno": [1, 1], "month": [9, 10], "value": [0.5, 0.02]})
    assert monthly_leg_spreads(members, spread).iloc[0]["long_mean"] == pytest.approx(0.02)


def test_bad_columns_rejected():
    with pytest.raises(CostInputError):
        monthly_leg_spreads(pd.DataFrame({"permno": [1]}), pd.DataFrame({"x": [1]}))
