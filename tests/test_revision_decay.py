"""Known-answer tests for csa.revision.decay_models on synthetic panels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from csa.revision.decay_models import (
    FastDecay,
    build_panel,
    demean,
    draw_publication_years,
    era_means,
    fit_pooled,
    month_ordinal,
    permutation_test,
    run_models,
    same_month_series,
    stacked_rows,
)
from csa.stats import windows_frame

SEED = 20261227
BPS = 1e4


def make_panel(
    *,
    pub_effect: float = 0.0,
    era_shock: float = 0.0,
    era_start_year: int = 2005,
    n_anom: int = 60,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic long panel 1980-2019 and windows. Staggered publication years 1990 to 2009.

    pub_effect: added to every post-publication return. era_shock: added to every anomaly in
    every month from era_start_year on, whatever the anomaly's status.
    """
    rng = np.random.default_rng(seed)
    months = pd.period_range("1980-01", "2019-12", freq="M")
    dates = months.to_timestamp(how="end").normalize()
    pub_years = np.linspace(1990, 2009, n_anom).round().astype(int)
    end_years = pub_years - 3
    names = [f"A{i:02d}" for i in range(n_anom)]
    windows = windows_frame(names, end_years.tolist(), pub_years.tolist())
    common = rng.normal(0, 0.01, len(months))
    rows = []
    for i, name in enumerate(names):
        ret = 0.006 + common + rng.normal(0, 0.01, len(months))
        pub_end = pd.Period(f"{pub_years[i]}-12", freq="M")
        ret = ret + np.where(months > pub_end, pub_effect, 0.0)
        ret = ret + np.where(months.year >= era_start_year, era_shock, 0.0)
        rows.append(pd.DataFrame({"anomaly": name, "date": dates, "ret": ret}))
    long = pd.concat(rows, ignore_index=True)
    long["month"] = pd.to_datetime(long["date"]).dt.to_period("M")
    return long, windows


def test_planted_publication_effect_is_recovered() -> None:
    long, windows = make_panel(pub_effect=-0.003)
    lab = build_panel(long, windows)
    for fe in ("none", "anomaly", "month", "both"):
        fit = fit_pooled(lab, fe=fe)
        assert fit.params["post_publication"] * BPS == pytest.approx(-30.0, abs=6.0), fe
    assert fit_pooled(lab, fe="both").tvalues["post_publication"] < -3


def test_pure_era_effect_is_absorbed_by_month_fixed_effects() -> None:
    long, windows = make_panel(era_shock=-0.003)
    lab = build_panel(long, windows)
    naive = fit_pooled(lab, fe="none").params["post_publication"] * BPS
    month_fe = fit_pooled(lab, fe="month").params["post_publication"] * BPS
    assert naive < -15.0  # the era shock leaks into the post-publication dummy
    assert abs(month_fe) < 5.0  # and month effects remove it
    assert abs(fit_pooled(lab, fe="both").params["post_publication"]) * BPS < 5.0


def test_calendar_break_dummy_takes_the_era_shock() -> None:
    long, windows = make_panel(era_shock=-0.003, era_start_year=2005)
    lab = build_panel(long, windows)
    models = run_models(lab).set_index("model_id")
    # With the break at the true year the post-publication coefficient is near zero.
    assert abs(models.loc["4_2004", "coef_bps"]) < 12.0
    assert models.loc["4_2004", "extra_coef_bps"] == pytest.approx(-30.0, abs=12.0)
    assert models.loc["1", "coef_bps"] < -15.0


def test_two_way_demeaning_removes_both_sets_of_means() -> None:
    rng = np.random.default_rng(SEED)
    a = rng.integers(0, 5, 400)
    m = rng.integers(0, 12, 400)
    y = a * 2.0 + m * 0.5 + rng.normal(size=400)
    out = demean(y, [a, m])
    for g in (a, m):
        means = np.bincount(g, weights=out) / np.bincount(g)
        assert np.abs(means).max() < 1e-9


def test_fast_estimator_matches_statsmodels() -> None:
    long, windows = make_panel(pub_effect=-0.002)
    lab = build_panel(long, windows)
    fit = fit_pooled(lab, fe="none")
    fast = FastDecay.from_panel(lab)
    pub = lab.groupby("a")["pub_ord"].first().to_numpy()
    b, t = fast.estimate(pub)
    assert b == pytest.approx(fit.params["post_publication"], rel=1e-9)
    assert t == pytest.approx(fit.tvalues["post_publication"], rel=1e-9)


def test_drawn_years_keep_the_multiset_and_the_sample_end_rule() -> None:
    rng = np.random.default_rng(SEED)
    pub = rng.integers(1985, 2015, 80)
    end = pub - rng.integers(0, 6, 80)
    for _ in range(50):
        new = draw_publication_years(end, pub, rng)
        assert sorted(new) == sorted(pub)
        assert (new >= end).all()


def test_permutation_is_centred_on_zero_when_the_effect_is_planted() -> None:
    # Dates carry the effect, so reshuffled dates should not reproduce it.
    long, windows = make_panel(pub_effect=-0.004)
    lab = build_panel(long, windows)
    draws, summary = permutation_test(lab, n_perm=60, seed=SEED)
    assert summary["actual_coef_bps"] == pytest.approx(-40.0, abs=7.0)
    assert summary["share_at_or_below"] <= 0.05
    assert abs(draws["coef_bps"].mean()) < abs(summary["actual_coef_bps"])
    again, _ = permutation_test(lab, n_perm=60, seed=SEED)
    pd.testing.assert_frame_equal(draws, again)


def test_same_month_difference_recovers_the_planted_effect() -> None:
    long, windows = make_panel(pub_effect=-0.004)
    lab = build_panel(long, windows)
    series = same_month_series(lab, "post_sample")
    assert series["diff"].mean() * BPS == pytest.approx(-40.0, abs=8.0)
    assert (series["n_pub"] > 0).all() and (series["n_ctl"] > 0).all()


def test_stacked_design_recovers_the_planted_effect_and_ignores_the_era() -> None:
    long, windows = make_panel(pub_effect=-0.004, era_shock=-0.003)
    lab = build_panel(long, windows)
    rows = stacked_rows(lab).set_index("model_id")
    assert rows.loc["9_unpublished_month", "coef_bps"] == pytest.approx(-40.0, abs=10.0)


def test_era_means_cover_every_window_and_era() -> None:
    long, windows = make_panel()
    lab = build_panel(long, windows)
    table = era_means(lab)
    assert set(table["window"]) >= {"in_sample", "post_sample", "post_publication"}
    all_in = table[(table["era"] == "all") & (table["window"] == "in_sample")].iloc[0]
    assert all_in["mean_bps"] == pytest.approx(60.0, abs=8.0)


def test_month_ordinal_matches_period() -> None:
    assert month_ordinal(2003) == pd.Period("2003-12", freq="M").ordinal
