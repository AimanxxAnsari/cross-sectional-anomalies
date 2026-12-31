"""Synthetic known-answer tests for the round 2 dependence module (post-registration).

Each check uses data with a known answer, or an independent library (numpy, scipy,
statsmodels, csa.stats), before the module is run on the real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from csa.errors import StatsInputError
from csa.revision.contrast import fit_contrast
from csa.revision.dependence2 import (
    FE_COLUMNS,
    Citation,
    WindowMoments,
    derived_stats,
    fill_missing_from_own,
    fit_two_way,
    hc3_slope,
    name_pieces,
    null_moments,
    nw_lags,
    nw_mean_se,
    observed_moments,
    one_per_paper,
    paper_table,
    same_paper,
    shrink_means,
    slope_points,
    source_months,
    spearman_rows,
    standardise_by_window,
    window_moments_from,
)
from csa.stats.newey_west import newey_west_matrix

SEED = 20261230


def _panel(rng: np.random.Generator, n_sig: int = 12, n_month: int = 40) -> pd.DataFrame:
    """A small balanced panel with pooled, predictor and month structure."""
    rows = []
    for a in range(n_sig):
        for m in range(n_month):
            # Window starts differ by predictor, as in the real data, so the window
            # indicators are not collinear with the month effects.
            post = int(m >= n_month // 2 + (a % 4))
            rows.append(
                {
                    "a": a,
                    "m": m,
                    "post_sample": post,
                    "post_publication": int(m >= 3 * n_month // 4 + (a % 3)),
                    "ret": 0.01 + 0.002 * a + rng.normal(0, 0.05),
                    "paper": a // 2,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Paper rule
# ---------------------------------------------------------------------------------------------


def test_name_pieces_handles_commas_and_et_al() -> None:
    assert name_pieces("Ali, Hwang, and Trombley") == ("ali", "hwang", "trombley")
    assert name_pieces("Ang et al.") == ("ang",)
    assert name_pieces("Anderson and Garcia-Feijoo") == ("anderson", "garcia-feijoo")
    with pytest.raises(StatsInputError):
        name_pieces(" . ")


def _cit(authors: str, year: int = 2004, journal: str = "JAE") -> Citation:
    return Citation("x", authors, year, journal)


def test_same_paper_merges_et_al_with_full_list_in_same_journal() -> None:
    merge, reason = same_paper(
        _cit("Hirshleifer et al.", journal="JAE"),
        _cit("Hirshleifer, Hou, Teoh, Zhang", journal="JAE"),
    )
    assert merge is True
    assert "first author" in reason


def test_same_paper_keeps_apart_same_author_and_year_in_other_journal() -> None:
    merge, reason = same_paper(
        _cit("Ang et al.", 2006, "JF"), _cit("Ang, Chen and Xing", 2006, "RFS")
    )
    assert merge is False
    assert "different journal" in reason


def test_same_paper_rejects_other_years_and_other_first_authors() -> None:
    assert same_paper(_cit("Novy-Marx", 2011), _cit("Novy-Marx", 2012))[0] is False
    assert same_paper(_cit("Dichev and Piotroski", 2001), _cit("Piotroski", 2001))[0] is False
    assert same_paper(_cit("Cen, Wei, and Zhang", 2006), _cit("Zhang", 2006))[0] is False


def test_paper_table_counts_before_and_after_on_made_up_strings() -> None:
    doc = pd.DataFrame(
        {
            "Acronym": ["a1", "a2", "a3", "a4", "a5"],
            "Authors": [
                "Hirshleifer et al.",
                "Hirshleifer, Hou, Teoh, Zhang",
                "Ang et al.",
                "Ang, Chen and Xing",
                "Basu",
            ],
            "Year": [2004, 2004, 2006, 2006, 1977],
            "Journal": ["JAE", "JAE", "JF", "RFS", "JF"],
        }
    )
    signals, pairs = paper_table(doc, ["a1", "a2", "a3", "a4", "a5"])
    assert signals["raw_key"].nunique() == 5
    assert signals["paper_id"].nunique() == 4
    same = signals.loc[signals["signalname"].isin(["a1", "a2"]), "paper_id"]
    assert len(set(same)) == 1
    assert set(pairs["decision"]) == {"merged", "kept apart"}


def test_paper_table_rejects_missing_or_repeated_names() -> None:
    doc = pd.DataFrame(
        {
            "Acronym": ["a1", "a1"],
            "Authors": ["Basu", "Basu"],
            "Year": [1977, 1977],
            "Journal": ["JF", "JF"],
        }
    )
    with pytest.raises(StatsInputError):
        paper_table(doc, ["a1"])
    with pytest.raises(StatsInputError):
        paper_table(doc.iloc[:1], ["a1", "zz"])


# ---------------------------------------------------------------------------------------------
# Two-way fits and draws
# ---------------------------------------------------------------------------------------------


def test_paper_clusters_equal_predictor_clusters_when_each_paper_has_one_signal() -> None:
    panel = _panel(np.random.default_rng(SEED))
    panel["solo"] = panel["a"]
    for fe in FE_COLUMNS:
        by_paper = fit_two_way(panel, fe, "solo")
        by_pred = fit_two_way(panel, fe, "a")
        assert np.allclose(by_paper.cov, by_pred.cov, rtol=1e-12, atol=0)
        assert np.allclose(by_paper.params, by_pred.params, rtol=1e-12, atol=0)


def test_fit_two_way_matches_direct_fit_with_predictor_fixed_effects() -> None:
    panel = _panel(np.random.default_rng(SEED))
    direct = fit_contrast(
        panel["ret"].to_numpy(),
        panel["post_sample"],
        panel["post_publication"],
        [panel["m"], panel["paper"]],
        fe=[panel["a"], panel["m"]],
    )
    ours = fit_two_way(panel, "both", "paper")
    assert np.allclose(ours.params, direct.params, rtol=1e-12)
    assert np.allclose(ours.cov, direct.cov, rtol=1e-12)
    assert ours.n_clusters == direct.n_clusters


def test_fit_two_way_rejects_unknown_fixed_effects() -> None:
    with pytest.raises(StatsInputError):
        fit_two_way(_panel(np.random.default_rng(SEED)), "trend", "paper")


def test_one_per_paper_picks_one_member_and_reproduces() -> None:
    paper = np.array([0, 0, 0, 1, 2, 2, 3])
    first = one_per_paper(paper, 500, np.random.default_rng(SEED))
    again = one_per_paper(paper, 500, np.random.default_rng(SEED))
    assert np.array_equal(first, again)
    assert first.shape == (500, 4)
    for row in first:
        assert [int(paper[i]) for i in row] == [0, 1, 2, 3]
    # Each member of paper 0 should come up about a third of the time.
    share = np.mean(first[:, 0] == 0)
    assert abs(share - 1 / 3) < 0.07


def test_one_per_paper_rejects_empty() -> None:
    with pytest.raises(StatsInputError):
        one_per_paper(np.array([], dtype=np.int64), 10, np.random.default_rng(SEED))


# ---------------------------------------------------------------------------------------------
# Vectorised statistics
# ---------------------------------------------------------------------------------------------


def test_nw_mean_se_matches_csa_stats_row_by_row() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(0.01, 0.05, size=(6, 150))
    x[:, 1:] += 0.3 * x[:, :-1]
    mean, se = nw_mean_se(x, nw_lags(150))
    assert nw_lags(150) == newey_west_matrix(x[0][:, None])[2]
    for row in range(x.shape[0]):
        ref_m, ref_s, _ = newey_west_matrix(x[row][:, None])
        assert mean[row] == pytest.approx(ref_m[0], rel=1e-12)
        assert se[row] == pytest.approx(ref_s[0], rel=1e-12)


def test_slope_points_matches_numpy_and_statsmodels_wls() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=30)
    y = 1.5 - 0.7 * x + rng.normal(0, 0.5, size=(4, 30))
    ols = slope_points(y, x)
    for r in range(4):
        assert ols[r] == pytest.approx(np.polyfit(x, y[r], 1)[0], rel=1e-10)
    w = rng.uniform(0.5, 2.0, size=(4, 30))
    wls = slope_points(y, x, w)
    for r in range(4):
        fit = sm.WLS(y[r], sm.add_constant(x), weights=w[r]).fit()
        assert wls[r] == pytest.approx(fit.params[1], rel=1e-10)
    per_row_x = slope_points(y, np.tile(x, (4, 1)))
    assert np.allclose(per_row_x, ols)


def test_hc3_slope_matches_statsmodels_ols_and_wls() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=60)
    y = 0.2 + 0.4 * x + rng.normal(0, 1.0, size=60) * (1 + np.abs(x))
    w = rng.uniform(0.5, 3.0, size=60)
    slope, se, p = hc3_slope(y, x)
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
    assert slope == pytest.approx(ref.params[1], rel=1e-10)
    assert se == pytest.approx(ref.bse[1], rel=1e-10)
    assert p == pytest.approx(ref.pvalues[1], rel=1e-8)
    wslope, wse, _ = hc3_slope(y, x, w)
    wref = sm.WLS(y, sm.add_constant(x), weights=w).fit(cov_type="HC3")
    assert wslope == pytest.approx(wref.params[1], rel=1e-10)
    assert wse == pytest.approx(wref.bse[1], rel=1e-10)


def test_hc3_slope_rejects_constant_regressor() -> None:
    with pytest.raises(StatsInputError):
        hc3_slope(np.arange(10.0), np.ones(10))


def test_spearman_rows_matches_scipy() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=25)
    y = rng.normal(size=(3, 25))
    got = spearman_rows(y, x)
    for r in range(3):
        assert got[r] == pytest.approx(sps.spearmanr(x, y[r]).statistic, rel=1e-10)
    assert spearman_rows(x, x)[0] == pytest.approx(1.0)


def test_source_months_are_consecutive_blocks_inside_span() -> None:
    rng = np.random.default_rng(SEED)
    idx = source_months(span=50, n_slots=100, block=12, n_draws=7, rng=rng)
    assert idx.shape == (7, 100)
    assert idx.min() >= 0 and idx.max() < 50
    for row in idx:
        steps = np.diff(row) % 50
        # Inside a block the next month is the one after; a new block starts at a jump.
        assert np.sum(steps == 1) >= 100 - 1 - (100 // 12 + 1)


def test_standardise_by_window_gives_unit_scale_per_block() -> None:
    rng = np.random.default_rng(SEED)
    t_len, n = 200, 3
    values = rng.normal(0, 1, size=(t_len, n)) * np.array([1.0, 2.0, 0.5]) + 0.1
    window = np.zeros((t_len, n), dtype=int)
    window[:120] = 1
    window[120:] = 2
    z, means, sds = standardise_by_window(values, window)
    for i in range(n):
        for code in (1, 2):
            block = z[window[:, i] == code, i]
            assert block.mean() == pytest.approx(0.0, abs=1e-12)
            assert block.std(ddof=1) == pytest.approx(1.0, rel=1e-12)
    assert means[0, 1] == pytest.approx(values[:120, 0].mean())
    assert sds[1, 2] == pytest.approx(values[120:, 1].std(ddof=1))


def test_fill_missing_from_own_fills_every_gap_and_reports_share() -> None:
    rng = np.random.default_rng(SEED)
    z = rng.normal(size=(30, 2))
    z[:10, 0] = np.nan
    filled, share = fill_missing_from_own(z, slice(0, 30), rng)
    assert np.isfinite(filled).all()
    assert share == pytest.approx(10 / 60)


def test_shrink_means_keeps_precise_means_and_collapses_noisy_ones() -> None:
    mean = np.array([0.01, 0.02, 0.03, 0.04])
    tight = shrink_means(mean, np.full(4, 1e-6))
    assert np.allclose(tight, mean, atol=1e-6)
    loose = shrink_means(mean, np.full(4, 10.0))
    assert np.allclose(loose, loose[0], atol=1e-9)
    with pytest.raises(StatsInputError):
        shrink_means(mean, np.zeros(4))


def test_window_moments_from_matches_sample_means() -> None:
    rng = np.random.default_rng(SEED)
    a = rng.normal(0.01, 0.05, size=(2, 80))
    b = rng.normal(0.00, 0.05, size=(2, 30))
    mom = window_moments_from([a], [b])
    assert mom.mean_in[0, 0] == pytest.approx(a[0].mean())
    assert mom.mean_post[1, 0] == pytest.approx(b[1].mean())
    assert mom.change[0, 0] == pytest.approx(b[0].mean() - a[0].mean())
    assert mom.t_in.shape == (2, 1)


def test_derived_stats_recover_a_known_slope() -> None:
    # The change is exactly b times the in-sample t, so the slope is b whatever the weights.
    b = -0.25
    t_in = np.linspace(-2.0, 2.0, 40)
    se_in = np.full(40, 0.002)
    mean_in = 0.01 + t_in * se_in
    se_post = np.linspace(0.001, 0.004, 40)
    mean_post = mean_in + b * t_in
    mom = WindowMoments(mean_in[None, :], se_in[None, :], mean_post[None, :], se_post[None, :])
    stats = derived_stats(mom, mean_in > 0)
    assert stats["slope"][0] == pytest.approx(b, rel=1e-10)
    assert stats["slope_w"][0] == pytest.approx(b, rel=1e-10)
    # The change falls as t rises (b < 0), so the rank correlation is exactly -1.
    assert stats["rho"][0] == pytest.approx(-1.0)
    assert stats["slope_share"].shape == (1,)


# ---------------------------------------------------------------------------------------------
# Null simulation
# ---------------------------------------------------------------------------------------------


def _synthetic_panel(
    rng: np.random.Generator, n_sig: int = 40, shift: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (values, window, true_mean) for constant-mean predictors with common shocks.

    Windows: in-sample months 0-119, post-sample 120-239, post-publication 240-299. shift adds a
    true relation: the post-sample mean moves by shift times the predictor's standardised mean.
    """
    t_len = 300
    window = np.zeros((t_len, n_sig), dtype=int)
    window[:120] = 1
    window[120:240] = 2
    window[240:] = 3
    sd = rng.uniform(0.03, 0.08, size=n_sig)
    mu = rng.uniform(-0.002, 0.012, size=n_sig)
    common = rng.normal(size=(t_len, 1))
    idio = rng.normal(size=(t_len, n_sig))
    values = mu + sd * (0.5 * common + np.sqrt(0.75) * idio)
    values[120:240] += shift * (mu / sd)[None, :] * 0.001
    return values, window, mu


def _null_slope(
    values: np.ndarray, window: np.ndarray, rng: np.random.Generator, n_draws: int
) -> tuple[float, np.ndarray]:
    """Observed unweighted slope and the simulated null slopes for one synthetic panel."""
    observed = observed_moments(values, window)
    positive = observed.mean_in[0] > 0
    obs = derived_stats(observed, positive)
    z, _, sds = standardise_by_window(values, window)
    span = slice(0, values.shape[0])
    z_span, _ = fill_missing_from_own(z, span, rng)
    source = source_months(values.shape[0], values.shape[0], 12, n_draws, rng)
    pooled = np.array(
        [
            np.nanmean(values[(window[:, i] == 1) | (window[:, i] == 2), i])
            for i in range(values.shape[1])
        ]
    )
    sim = null_moments(z_span, sds, window, values, source, pooled)
    sim_stats = derived_stats(sim, positive)
    return float(obs["slope"][0]), sim_stats["slope"]


def test_null_simulation_range_covers_truth_about_95_percent() -> None:
    rng = np.random.default_rng(SEED)
    inside = 0
    trials = 40
    for _ in range(trials):
        values, window, _ = _synthetic_panel(rng)
        observed, sims = _null_slope(values, window, rng, 300)
        lo, hi = np.percentile(sims, [2.5, 97.5])
        inside += int(lo <= observed <= hi)
    assert inside / trials >= 0.8


def test_null_simulation_flags_a_positive_relation_above_the_range() -> None:
    rng = np.random.default_rng(SEED)
    above = 0
    trials = 10
    for _ in range(trials):
        values, window, _ = _synthetic_panel(rng, shift=500.0)
        observed, sims = _null_slope(values, window, rng, 300)
        if observed > np.percentile(sims, 97.5):
            above += 1
    assert above >= 8


def test_null_moments_recovers_constant_mean_on_long_windows() -> None:
    rng = np.random.default_rng(SEED)
    values, window, mu = _synthetic_panel(rng, n_sig=5)
    z, _, sds = standardise_by_window(values, window)
    source = source_months(300, 300, 12, 2000, rng)
    sim = null_moments(z, sds, window, values, source, mu)
    # The simulated in-sample mean should centre on the true mean (within sampling error).
    assert np.allclose(sim.mean_in.mean(axis=0), mu, atol=0.003)
