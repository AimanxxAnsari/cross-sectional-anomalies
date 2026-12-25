"""FDR and familywise adjustments: agree with statsmodels, control error on pure noise."""

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from csa.errors import StatsInputError
from csa.stats import (
    adjust_pvalues,
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    holm,
)

SM_NAMES = {"bh": "fdr_bh", "by": "fdr_by", "holm": "holm", "bonferroni": "bonferroni"}


@pytest.mark.parametrize("method", ["bh", "by", "holm", "bonferroni"])
@pytest.mark.parametrize("q", [0.01, 0.05, 0.2])
def test_matches_statsmodels(method: str, q: float, rng: np.random.Generator) -> None:
    p = np.concatenate([rng.uniform(size=150), rng.beta(0.2, 20, size=40)])
    rng.shuffle(p)
    res = adjust_pvalues(p, q, method)  # type: ignore[arg-type]
    reject, adjusted, _, _ = multipletests(p, alpha=q, method=SM_NAMES[method])
    assert np.allclose(res.adjusted, adjusted, atol=1e-12)
    assert np.array_equal(res.reject, reject)


def test_ties_and_extremes() -> None:
    p = np.array([0.0, 0.01, 0.01, 1.0])
    res = benjamini_hochberg(p, 0.05)
    assert np.allclose(res.adjusted, multipletests(p, method="fdr_bh")[1])
    assert res.n_rejections == 3


def test_ordering_of_conservatism(rng: np.random.Generator) -> None:
    p = np.concatenate([rng.beta(0.1, 30, size=30), rng.uniform(size=70)])
    n = [
        benjamini_hochberg(p).n_rejections,
        benjamini_yekutieli(p).n_rejections,
        holm(p).n_rejections,
        bonferroni(p).n_rejections,
    ]
    assert n[0] >= n[1] and n[0] >= n[2] >= n[3]


def test_bh_false_discovery_proportion_on_uniform_noise(rng: np.random.Generator) -> None:
    # With every null true, FDR equals the chance of any rejection, which BH holds at <= q.
    q, sims, m = 0.1, 3000, 100
    fdp = np.array(
        [float(benjamini_hochberg(rng.uniform(size=m), q).reject.any()) for _ in range(sims)]
    )
    mc_se = np.sqrt(q * (1 - q) / sims)
    assert fdp.mean() <= q + 3 * mc_se
    by = np.array(
        [float(benjamini_yekutieli(rng.uniform(size=m), q).reject.any()) for _ in range(sims)]
    )
    assert by.mean() <= q + 3 * mc_se


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_q_outside_unit_interval(q: float) -> None:
    with pytest.raises(StatsInputError):
        benjamini_hochberg([0.1, 0.2], q)


def test_bad_pvalues_and_method() -> None:
    for bad in ([], [0.1, float("nan")], [0.1, 1.2], [-0.1, 0.5], [[0.1, 0.2]]):
        with pytest.raises(StatsInputError):
            holm(bad)
    with pytest.raises(StatsInputError):
        adjust_pvalues([0.1], 0.05, "nope")  # type: ignore[arg-type]
