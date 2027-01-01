"""Known-answer tests for the calendar-time and date-shift tools, on synthetic data only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.revision import era2 as era

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "revision2_era.py"
spec = importlib.util.spec_from_file_location("revision2_era", SCRIPT)
assert spec is not None and spec.loader is not None
script = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = script
spec.loader.exec_module(script)

N = 30
B1 = -0.002
B2 = -0.005


def _meta() -> pd.DataFrame:
    end = 1992 + np.arange(N) % 14
    return pd.DataFrame(
        {
            "signalname": [f"s{i:02d}" for i in range(N)],
            "sample_start_year": 1975 + np.arange(N) % 5,
            "sample_end_year": end,
            "year": end + 2 + np.arange(N) % 4,
        }
    )


def _long(
    meta: pd.DataFrame,
    rng: np.random.Generator,
    *,
    noise: float = 0.0,
    shock: float = 0.0,
) -> pd.DataFrame:
    """Returns with known b1, b2, predictor effects and a common calendar component."""
    dates = pd.date_range("1975-01-31", "2023-12-31", freq="ME")
    common = rng.normal(0.0, shock, dates.size)
    frames = []
    for r in meta.itertuples():
        post_pub = dates.year > r.year
        post_sample = (dates.year > r.sample_end_year) & ~post_pub
        ret = 0.006 + rng.normal(0.0, 0.001) + B1 * post_sample + B2 * post_pub + common
        ret = ret + rng.normal(0.0, noise, dates.size)
        frames.append(pd.DataFrame({"anomaly": r.signalname, "date": dates, "ret": ret}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def panel(rng: np.random.Generator) -> pd.DataFrame:
    meta = _meta()
    return era.dropped_panel(_long(meta, rng, noise=0.02, shock=0.01), meta)


def test_month_effects_remove_a_common_shock_that_a_break_dummy_does_not(
    rng: np.random.Generator,
) -> None:
    meta = _meta()
    long = _long(meta, rng)
    # A boom in three years, which a single step in 2002 cannot follow.
    boom = long["date"].dt.year.isin([1999, 2000, 2001])
    long.loc[boom, "ret"] += 0.03
    clean = era.dropped_panel(long, meta)
    exact = era.fit_spec(clean, "both", "month")
    assert exact.b1.estimate == pytest.approx(B1, abs=1e-12)
    assert exact.b2.estimate == pytest.approx(B2, abs=1e-12)
    assert exact.b2_minus_b1.estimate == pytest.approx(B2 - B1, abs=1e-12)
    broken = era.fit_spec(clean, "anomaly", "month", 2002)
    assert abs(broken.b1.estimate - B1) > 1e-3


def test_break_dummy_recovers_a_single_step(rng: np.random.Generator) -> None:
    meta = _meta()
    long = _long(meta, rng)
    long.loc[long["date"].dt.year > 2002, "ret"] -= 0.003
    clean = era.dropped_panel(long, meta)
    fit = era.fit_spec(clean, "anomaly", "two-way", 2002)
    assert fit.b1.estimate == pytest.approx(B1, abs=1e-12)
    assert fit.combo({"break_after": 1.0}).estimate == pytest.approx(-0.003, abs=1e-12)


def test_break_dummy_with_month_effects_is_not_identified(panel: pd.DataFrame) -> None:
    with pytest.raises(StatsInputError):
        era.fit_spec(panel, "month", "month", 2000)


@pytest.mark.parametrize("anomaly_fe", [False, True])
@pytest.mark.parametrize("term", ["b1", "b2_minus_b1"])
def test_gap_split_is_exact(panel: pd.DataFrame, anomaly_fe: bool, term: era.Term) -> None:
    gap = era.break_gap(panel, 2002, anomaly_fe=anomaly_fe, term=term)
    q = era.fit_spec(panel, "anomaly" if anomaly_fe else "none", "month", 2002)
    p = era.fit_spec(panel, "both" if anomaly_fe else "month", "month")
    attr = "b1" if term == "b1" else "b2_minus_b1"
    assert gap.b_break == pytest.approx(getattr(q, attr).estimate, abs=1e-12)
    assert gap.b_month == pytest.approx(getattr(p, attr).estimate, abs=1e-12)
    mix = gap.within_share * gap.b_month + (1 - gap.within_share) * gap.b_cross
    assert mix == pytest.approx(gap.b_break, abs=1e-12)
    assert gap.rows["gap_part"].sum() == pytest.approx(gap.b_break - gap.b_month, abs=1e-12)
    years = era.gap_by_year(gap)
    assert years["gap_part"].sum() == pytest.approx(gap.b_break - gap.b_month, abs=1e-12)
    assert years["share_z2_break"].sum() == pytest.approx(1.0)
    assert years["share_z2_month"].sum() == pytest.approx(1.0)
    assert gap.gap_se["month"] > 0


def test_gap_two_way_error_uses_both_cluster_sets(panel: pd.DataFrame) -> None:
    gap = era.break_gap(panel, 2002, anomaly_fe=True, term="b1")
    after = era.after_break(panel, 2002)
    parts = []
    for calendar in (after, panel["m"]):
        absorber = era.Absorber([panel["a"], calendar], len(panel))
        parts.append(era._influence(*era._partial(panel, absorber, "b1")))
    diff = pd.Series(parts[0] - parts[1])
    n = len(panel)

    def variance(keys: list[str]) -> float:
        sums = diff.groupby([panel[k].to_numpy() for k in keys]).sum()
        return float((sums**2).sum() * len(sums) / (len(sums) - 1) * (n - 1) / (n - 2))

    want = variance(["m"]) + variance(["a"]) - variance(["m", "a"])
    assert gap.gap_se["two-way"] == pytest.approx(np.sqrt(want), rel=1e-9)
    assert gap.gap_se["month"] == pytest.approx(np.sqrt(variance(["m"])), rel=1e-9)


def test_gap_influence_matches_the_fitted_standard_error(panel: pd.DataFrame) -> None:
    after = era.after_break(panel, 2002)
    q = era.Absorber([after], len(panel))
    x, y, z = era._partial(panel, q, "b1")
    var = era._clustered_variance(era._influence(x, y, z), panel["m"].to_numpy(), len(panel))
    fitted = era.fit_spec(panel, "none", "month", 2002).b1.se
    # The fit also charges the constant and the break dummy, a factor very close to one.
    assert np.sqrt(var) == pytest.approx(fitted, rel=1e-3)


def test_shift_dates_moves_one_date_and_skips_publication_before_sample_end() -> None:
    meta = pd.DataFrame(
        {"signalname": ["a", "b"], "sample_end_year": [2000, 2000], "year": [2000, 2003]}
    )
    moved, skipped = era.shift_dates(meta, "year", -1)
    assert skipped == ["a"]
    assert moved["year"].tolist() == [2002]
    moved, skipped = era.shift_dates(meta, "sample_end_year", 1)
    assert skipped == ["a"]
    assert moved["sample_end_year"].tolist() == [2001]
    moved, skipped = era.shift_dates(meta, "sample_end_year", -1)
    assert skipped == [] and moved["year"].tolist() == [2000, 2003]
    with pytest.raises(StatsInputError):
        era.shift_dates(meta, "sample_start_year", 1)


def test_short_windows_counts(rng: np.random.Generator) -> None:
    meta = pd.DataFrame(
        {
            "signalname": ["a", "b"],
            "sample_start_year": [2000, 1980],
            "sample_end_year": [2000, 2000],
            "year": [2000, 2023],
        }
    )
    long = _long(meta, rng)
    flags = era.short_windows(era.dropped_panel(long, meta)).set_index("anomaly")
    assert flags.loc["a", "no_post_sample"] and not flags.loc["b", "no_post_sample"]
    assert flags.loc["a", "n_in_sample"] == 12 and not flags.loc["a", "under_12_in_sample"]
    assert flags.loc["b", "under_12_post_publication"]


def test_restrictions(panel: pd.DataFrame) -> None:
    some = era.on_signals(panel, ["s01", "s03"])
    assert sorted(some["a"].unique()) == [0, 1]
    other = panel.loc[panel["mo"] > 300]
    common = era.on_signal_months(some, other)
    assert common["mo"].min() == 301 and set(common["anomaly"]) == {"s01", "s03"}


def test_overlap_and_calendar_counts_add_up(panel: pd.DataFrame) -> None:
    assert era.overlap(panel, 2000)["n_obs"].sum() == len(panel)
    assert era.calendar_means(panel)["n_obs"].sum() == len(panel)


def test_benchmark_flags() -> None:
    base = {"sample": "x", "clustering": "month", "se_bps": 1.0, "label": "post-registration"}
    models = pd.DataFrame(
        [
            base | {"model_id": "pooled", "term": "in_sample_mean", "estimate_bps": 100.0},
            base
            | {"model_id": "pooled", "term": "b2_minus_b1", "estimate_bps": -5.0,
               "ci_low_bps": -20.0, "ci_high_bps": 10.0},
            base
            | {"model_id": "month", "term": "b2_minus_b1", "estimate_bps": -15.0,
               "ci_low_bps": -30.0, "ci_high_bps": -1.0},
        ]
    )  # fmt: skip
    out = script.add_benchmarks(models, ["sample"]).set_index("model_id")
    assert out.loc["pooled", "excludes_fall_23.7pct"]
    assert not out.loc["month", "excludes_fall_23.7pct"]
    assert out.loc["month", "excludes_fall_32pct"]
    assert not out.loc["month", "includes_zero"]


def test_same_month_difference_has_the_known_value(rng: np.random.Generator) -> None:
    meta = _meta()
    long = _long(meta, rng)
    long["ret"] += np.where(long["date"].dt.month % 2 == 0, 0.01, 0.0)
    out = script.same_month(era.dropped_panel(long, meta))
    assert set(out["control"]) == {"all unpublished", "past sample end only"}
    all_rows = out.loc[out["era"] == "all"].set_index("contrast")
    # Predictor effects differ, so the mean difference is b2 - b1 only up to their sampling.
    assert all_rows.loc["post_sample", "mean_diff_bps"] == pytest.approx((B2 - B1) * 1e4, abs=15)
    assert (out["ci_low_bps"].dropna() < out["ci_high_bps"].dropna()).all()


def test_diagnostics_recover_the_planted_effects(rng: np.random.Generator) -> None:
    meta = _meta()
    clean = era.dropped_panel(_long(meta, rng), meta)
    out = script.diagnostics(clean)
    pick = out.loc[
        (out["clustering"] == "month")
        & out["fixed_effects"].isin(["anomaly", "both"])
        & out["term"].isin(["b1", "b1_up_to_break", "b1_after_break"])
    ]
    assert np.allclose(pick["estimate_bps"], B1 * 1e4, atol=1e-6)
