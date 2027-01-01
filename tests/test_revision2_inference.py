"""Synthetic known-answer tests for the date-swap chains and the power simulation (A6, A9)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.revision import power2, shuffle2
from csa.revision.contrast import fit_contrast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import revision2_inference as script


def _toy_panel(n: int = 9, seed: int = 1) -> tuple[shuffle2.DatePanel, pd.DataFrame]:
    """Unbalanced monthly panel 1980-1999 with gaps and early data ends."""
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame(
        {
            "signalname": [f"s{i}" for i in range(n)],
            "sample_start_year": [1982 + i % 4 for i in range(n)],
            "sample_end_year": [1988 + i % 5 for i in range(n)],
            "year": [1990 + i % 5 + i % 3 for i in range(n)],
        }
    )
    rows = []
    for i, name in enumerate(meta["signalname"]):
        months = np.arange(120 + 7 * i, 360 if i % 4 else 340)
        months = months[rng.random(months.size) > 0.03]
        rows.append(pd.DataFrame({"anomaly": name, "mo": months}))
    long = pd.concat(rows, ignore_index=True)
    long["ret"] = rng.normal(0.0, 0.03, len(long))
    return shuffle2.date_panel(long, meta), long


def _long_fit(panel: shuffle2.DatePanel, kind: shuffle2.Kind, perm: np.ndarray) -> np.ndarray:
    """b1 and b2 - b1 from the frozen row-based code, for one assignment."""
    keep, ps, pp = shuffle2.window_masks(panel, *shuffle2.assigned_dates(panel, kind, perm))
    a, m = np.nonzero(keep)
    fit = fit_contrast(panel.y[keep], ps[keep], pp[keep], [m, a], fe=[a, m])
    return np.array([fit.b1.estimate, fit.b2_minus_b1.estimate])


def _valid_set(valid: np.ndarray) -> list[tuple[int, ...]]:
    n = len(valid)
    return [
        p for p in itertools.permutations(range(n)) if all(valid[i, j] for i, j in enumerate(p))
    ]


def _chi2_uniform(draws: np.ndarray, support: list[tuple[int, ...]]) -> float:
    index = {p: k for k, p in enumerate(support)}
    counts = np.zeros(len(support))
    for row in draws:
        counts[index[tuple(int(v) for v in row)]] += 1
    return float(sps.chisquare(counts).pvalue)


# Eligible sets that are nested (a lag cap), and one set that is not (a band).
NESTED = np.array([[c >= j for j in range(5)] for c in (1, 2, 3, 4, 4)])
BAND = np.array([[abs(i - j) <= 2 for j in range(5)] for i in range(5)])


@pytest.mark.parametrize("valid", [NESTED, BAND], ids=["nested", "band"])
def test_swap_chain_is_uniform_on_an_enumerable_case(valid: np.ndarray) -> None:
    support = _valid_set(valid)
    res = shuffle2.swap_chain(
        valid, np.arange(5), np.arange(5), 1000, 60, 40 * len(support), np.random.default_rng(3)
    )
    assert {tuple(r) for r in res.kept.tolist()} == set(support)
    assert _chi2_uniform(res.kept, support) > 0.001
    assert res.attempted == 1000 + 60 * (40 * len(support) - 1)
    assert 0 < res.changed <= res.accepted < res.attempted


def test_nested_draw_is_uniform_and_refuses_a_non_nested_case() -> None:
    support = _valid_set(NESTED)
    rng = np.random.default_rng(4)
    draws = np.array([shuffle2.nested_draw(NESTED, rng) for _ in range(100 * len(support))])
    assert _chi2_uniform(draws, support) > 0.001
    assert shuffle2.is_nested(NESTED) and not shuffle2.is_nested(BAND)
    with pytest.raises(StatsInputError):
        shuffle2.nested_draw(BAND, rng)


def test_random_start_is_valid() -> None:
    rng = np.random.default_rng(5)
    for _ in range(20):
        perm = shuffle2.random_start(BAND, rng)
        assert BAND[np.arange(5), perm].all() and len(set(perm.tolist())) == 5


@pytest.mark.parametrize("kind", ["lag", "dates"])
def test_valid_tokens_count_real_months(kind: shuffle2.Kind) -> None:
    panel, _ = _toy_panel()
    valid = shuffle2.valid_tokens(panel, kind)
    for i in range(panel.n):
        for j in range(panel.n):
            perm = np.arange(panel.n)
            perm[i], perm[j] = j, i
            start, end, pub = shuffle2.assigned_dates(panel, kind, perm)
            keep, ps, pp = shuffle2.window_masks(panel, start, end, pub)
            want = (keep[i] & ~ps[i] & ~pp[i]).sum() >= 12 and pp[i].sum() >= 12
            assert valid[i, j] == want
    assert valid.diagonal().all()


@pytest.mark.parametrize("kind", ["lag", "dates"])
def test_dense_estimator_matches_the_row_regression(kind: shuffle2.Kind) -> None:
    panel, _ = _toy_panel()
    valid = shuffle2.valid_tokens(panel, kind)
    perms = np.array([shuffle2.random_start(valid, np.random.default_rng(s)) for s in range(6)])
    fast = shuffle2.chain_statistics(panel, kind, perms)
    slow = np.array([_long_fit(panel, kind, p) for p in perms])
    np.testing.assert_allclose(fast, slow, rtol=1e-8, atol=1e-12)


def test_rhat_and_effective_size_on_known_series() -> None:
    rng = np.random.default_rng(6)
    iid = rng.normal(size=(4, 2000))
    assert shuffle2.split_rhat(iid) < 1.005
    assert 0.9 < shuffle2.effective_size(iid) / iid.size < 1.15
    shifted = iid + np.arange(4)[:, None]
    assert shuffle2.split_rhat(shifted) > 1.4
    assert shuffle2.effective_size(shifted) < 30
    # A trend inside each chain is what splitting is there to catch.
    assert shuffle2.split_rhat(iid + np.linspace(0, 3, 2000)) > 1.2
    rho, noise = 0.8, rng.normal(size=(4, 20000))
    ar = np.empty_like(noise)
    ar[:, 0] = noise[:, 0] / np.sqrt(1 - rho**2)
    for t in range(1, ar.shape[1]):
        ar[:, t] = rho * ar[:, t - 1] + noise[:, t]
    want = (1 - rho) / (1 + rho)
    assert shuffle2.effective_size(ar) / ar.size == pytest.approx(want, rel=0.08)
    assert shuffle2.autocorrelation(ar[0], 1) == pytest.approx(rho, abs=0.02)
    assert np.isnan(shuffle2.split_rhat(np.zeros((4, 100))))
    assert np.isnan(shuffle2.effective_size(np.zeros((4, 100))))


def test_shuffle_p_adds_one_and_caps() -> None:
    draws = np.arange(1.0, 100.0)
    assert shuffle2.shuffle_p(draws, 0.0) == (2 / 100, 0, 99)
    assert shuffle2.shuffle_p(draws, 2.0) == (6 / 100, 2, 98)
    assert shuffle2.shuffle_p(draws, 50.0)[0] == 1.0


def _design(n: int = 40, t: int = 240, seed: int = 7) -> tuple[power2.Design, np.ndarray]:
    rng = np.random.default_rng(seed)
    end = rng.integers(60, 120, n)
    pub = end + rng.integers(24, 72, n)
    a = np.repeat(np.arange(n), t)
    m = np.tile(np.arange(t), n)
    ps = ((m > end[a]) & (m <= pub[a])).astype(float)
    pp = (m > pub[a]).astype(float)
    y = rng.normal(0.0, 0.01, n * t) + rng.normal(0.0, 0.003, t)[m]
    return power2.Design(a, m, ps, pp), y


def test_power_matches_the_normal_approximation() -> None:
    design, y = _design()
    fit = power2.primary_fit(y, design)
    rng = np.random.default_rng(8)
    n, t = design.shape
    observed = np.ones((n, t), dtype=bool)
    first = power2.circular_block_indices(t, 12, 300, rng)
    est, se = np.empty(300), np.empty(300)
    for d in range(300):
        source, backup = power2.fixed_design_sources(observed, first[d], 12, rng)
        assert not backup.any()
        resampled = fit.residual.reshape(n, t)[design.a, source[design.a, design.m]]
        e, s = power2.spread_fits(resampled, design, [np.zeros(n)])
        est[d], se[d] = e[0], s[0]
    sd = est.std(ddof=1)
    assert se.mean() == pytest.approx(sd, rel=0.15)
    bench = {"main": 2.0 * sd}
    crit = sps.t.ppf(0.975, fit.df)
    for multiple in (0.0, 2.0, 2.8):
        out = power2.decisions(est, se, fit.df, multiple * sd, bench)
        want = sps.norm.sf(crit - multiple) + sps.norm.cdf(-crit - multiple)
        assert out["reject"].mean() == pytest.approx(want, abs=0.08)
    # With no true fall a benchmark of 2 sd is excluded about as often as the normal says.
    out = power2.decisions(est, se, fit.df, 0.0, bench)
    assert out["excludes_main"].mean() == pytest.approx(sps.norm.cdf(2.0 - crit), abs=0.1)


def test_injected_fall_shifts_the_estimate_and_leaves_the_se() -> None:
    design, y = _design()
    base = power2.primary_fit(y, design)
    full = 0.004 - 0.002 * design.post_sample - 0.005 * design.post_pub + base.residual
    moved = power2.primary_fit(full, design)
    assert moved.contrast == pytest.approx(-0.003, abs=1e-12)
    np.testing.assert_allclose(moved.residual, base.residual, atol=1e-12)
    noise, se = power2.spread_fits(base.residual, design, [np.zeros(design.shape[0])])
    shifted = power2.spread_fits(base.residual - 0.003 * design.post_pub, design, [np.zeros(40)])
    assert shifted[0][0] == pytest.approx(noise[0] - 0.003, abs=1e-12)
    assert shifted[1][0] == pytest.approx(se[0], rel=1e-9)


def test_fixed_design_fills_gaps_with_the_same_predictor() -> None:
    observed = np.ones((3, 60), dtype=bool)
    observed[0, :30] = False
    observed[1, 40:] = False
    rng = np.random.default_rng(9)
    first = power2.circular_block_indices(60, 12, 1, rng)[0]
    source, backup = power2.fixed_design_sources(observed, first, 12, rng)
    rows = np.arange(3)[:, None]
    assert observed[rows, source][observed].all()
    np.testing.assert_array_equal(source[2], first)
    assert backup[observed].any() and not backup[2].any()


def test_rows_design_repeats_whole_months() -> None:
    m = np.array([0, 1, 1, 2, 0])
    rows, label = power2.rows_for_months(m, np.array([1, 1, 0]))
    assert rows.tolist() == [1, 2, 1, 2, 0, 4]
    assert label.tolist() == [0, 0, 1, 1, 2, 2]


def test_signal_spread_recovers_a_planted_spread() -> None:
    design, y = _design(n=150)
    eta = np.random.default_rng(10).normal(0.0, 0.004, 150)
    fit = power2.primary_fit(y + eta[design.a] * design.post_pub, design)
    for lags in (0, 12):
        assert power2.signal_spread(fit, design, lags).tau == pytest.approx(0.004, rel=0.2)
    flat = power2.signal_spread(power2.primary_fit(y, design), design, 0)
    assert flat.tau < 0.0006


def test_smallest_detectable_interpolates() -> None:
    falls = np.array([0.0, 5.0, 10.0])
    assert power2.smallest_detectable(falls, np.array([0.05, 0.6, 1.0])) == pytest.approx(7.5)
    assert np.isnan(power2.smallest_detectable(falls, np.array([0.05, 0.1, 0.2])))


def test_swap_settings_are_those_of_amendment_1() -> None:
    assert (script.BURN, script.THIN, script.KEPT, script.CHAINS) == (100_000, 10_000, 1000, 4)
    assert (script.RHAT_MAX, script.ESS_MIN, shuffle2.MIN_MONTHS) == (1.01, 1000.0, 12)


def test_valid_tokens_need_twelve_months_on_both_sides() -> None:
    for months, allowed in ((11, False), (12, True)):
        meta = pd.DataFrame(
            {
                "signalname": ["a_short", "b_long"],
                "sample_start_year": [1980, 1980],
                "sample_end_year": [1984, 1984],
                "year": [1987, 1987],
            }
        )
        last = (1988 - 1970) * 12
        ends = {"a_short": last + months, "b_long": last + 60}
        long = pd.concat(
            [pd.DataFrame({"anomaly": n, "mo": np.arange(120, e)}) for n, e in ends.items()]
        ).assign(ret=0.0)
        valid = shuffle2.valid_tokens(shuffle2.date_panel(long, meta), "lag")
        assert valid[0].all() == allowed
        assert valid[1].all()


def test_a_true_fall_is_rejected_as_a_fall() -> None:
    est, se = np.zeros(3), np.full(3, 1.0)
    out = power2.decisions(est, se, 200.0, 10.0, {"main": 16.0, "small": 5.0})
    assert out["reject"].all() and out["reject_fall"].all()
    assert out["excludes_main"].all() and not out["excludes_small"].any()


def test_agreement_rule_reports_a_constant_indicator_and_a_disagreement() -> None:
    rng = np.random.default_rng(11)
    lag = [{"stats": rng.normal(0.0, 1e-4, (1000, 2))} for _ in range(4)]
    # Chains centred in different places must be reported as failed, with no p-value.
    dates = [
        {"stats": rng.normal(0.0, 1e-4, (1000, 2)) + c * np.array([0.0, 1e-3])} for c in range(4)
    ]
    out = script.swap_summary({"lag": lag, "dates": dates}, np.array([-20.0, 0.0]))
    out = out.set_index(["swap", "effect"])
    far = out.loc[("lag", "b1")]
    assert far["indicator_status"] == "undefined, constant"
    # Amendment 1 needs both statistics, so an undefined one fails; p is descriptive only.
    assert far["agreement"].startswith("failed under Amendment 1")
    assert np.isnan(far["p_two_sided"])
    assert far["p_two_sided_descriptive"] == pytest.approx(2 / 4001)
    assert out.loc[("lag", "b2_minus_b1"), "agreement"] == "agree"
    bad = out.loc[("dates", "b2_minus_b1")]
    assert bad["agreement"].startswith("failed") and np.isnan(bad["p_two_sided"])
