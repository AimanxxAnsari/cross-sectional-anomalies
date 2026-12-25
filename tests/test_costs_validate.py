import numpy as np
import pandas as pd
import pytest

from csa.costs import CostInputError, PortfolioRules, build_membership, leg_counts, validate_counts


def synthetic_members() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        (p, 200001 + i, v) for i in range(12) for p, v in enumerate(rng.normal(size=100), start=1)
    ]
    panel = pd.DataFrame(rows, columns=["permno", "yyyymm", "value"])
    return build_membership(panel, PortfolioRules(0.2, 1, 1, 1))


def published(members: pd.DataFrame, scale: float) -> pd.DataFrame:
    c = leg_counts(members)
    return pd.DataFrame(
        {"month": c["month"], "nlong": c["nlong"] * scale, "nshort": c["nshort"] * scale}
    )


def test_perfect_match_passes():
    m = synthetic_members()
    r = validate_counts(m, published(m, 1.0))
    assert r.passed and r.share_within == 1.0 and r.median_abs_rel_error == 0.0


def test_fewer_published_stocks_fails_and_signs_error_positive():
    m = synthetic_members()
    r = validate_counts(m, published(m, 0.8))
    assert not r.passed and r.median_signed_rel_error > 0.2


def test_no_overlap_raises():
    m = synthetic_members()
    pub = pd.DataFrame({"month": [1], "nlong": [10.0], "nshort": [10.0]})
    with pytest.raises(CostInputError):
        validate_counts(m, pub)
