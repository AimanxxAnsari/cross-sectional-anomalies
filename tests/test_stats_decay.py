"""Post-publication decay: window conventions and recovery of planted means."""

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.stats import estimate_decay, label_windows, windows_frame, windows_from_years

IN_MEAN, POST_MEAN = 0.006, 0.003


def _simulate(rng: np.random.Generator, n_anomalies: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("1960-01-31", periods=600, freq="ME")
    common = rng.normal(0.0, 0.02, 600)  # a shock shared by all anomalies in a month
    rows, wins = [], []
    for i in range(n_anomalies):
        end = 240 + 12 * (i % 5)
        pub = end + 36
        mean = np.where(
            np.arange(600) < end, IN_MEAN, np.where(np.arange(600) < pub, IN_MEAN, POST_MEAN)
        )
        ret = mean + common + rng.normal(0.0, 0.03, 600)
        # publication_date sits mid-month, so the month convention matters.
        wins.append((f"a{i}", dates[end - 1], dates[pub - 1] - pd.Timedelta(days=12)))
        rows.append(pd.DataFrame({"anomaly": f"a{i}", "date": dates, "ret": ret}))
    windows = pd.DataFrame(wins, columns=["anomaly", "sample_end", "publication_date"])
    return pd.concat(rows, ignore_index=True), windows


def test_window_convention() -> None:
    dates = pd.to_datetime(["2000-05-31", "2000-06-30", "2000-07-31", "2000-09-30", "2000-10-31"])
    panel = pd.DataFrame({"anomaly": "x", "date": dates, "ret": 0.01})
    windows = pd.DataFrame(
        {"anomaly": ["x"], "sample_end": ["2000-06-30"], "publication_date": ["2000-09-15"]}
    )
    out = label_windows(panel, windows)
    assert out["post_sample"].tolist() == [False, False, True, True, False]
    assert out["post_publication"].tolist() == [False, False, False, False, True]


def test_planted_decay_recovered(rng: np.random.Generator) -> None:
    panel, windows = _simulate(rng)
    res = estimate_decay(panel, windows)
    pooled = res.pooled
    assert abs(pooled.in_sample_mean - IN_MEAN) < 4 * pooled.in_sample_se
    assert abs(pooled.post_publication - (POST_MEAN - IN_MEAN)) < 4 * pooled.post_publication_se
    assert pooled.decay_fraction == pytest.approx(0.5, abs=0.25)
    assert pooled.n_obs == len(panel) and len(res.per_anomaly) == 40
    per = res.to_frame()
    assert per["post_publication"].mean() == pytest.approx(POST_MEAN - IN_MEAN, abs=0.001)
    assert per["in_sample_mean"].mean() == pytest.approx(IN_MEAN, abs=0.001)


def test_month_fixed_effects_pooled_fit(rng: np.random.Generator) -> None:
    panel, windows = _simulate(rng)
    plain = estimate_decay(panel, windows).pooled
    fe = estimate_decay(panel, windows, month_fixed_effects=True).pooled
    assert np.isnan(fe.in_sample_mean)
    assert abs(fe.post_publication - (POST_MEAN - IN_MEAN)) < 4 * fe.post_publication_se
    assert fe.post_publication_se > 0 and plain.post_publication_se > 0


def test_decay_errors(rng: np.random.Generator) -> None:
    panel, windows = _simulate(rng, 3)
    with pytest.raises(StatsInputError, match="missing columns"):
        estimate_decay(panel.drop(columns="ret"), windows)
    with pytest.raises(StatsInputError, match="duplicate"):
        estimate_decay(pd.concat([panel, panel.iloc[:1]]), windows)
    with pytest.raises(StatsInputError, match="NaN"):
        estimate_decay(panel.assign(ret=np.where(panel.index == 5, np.nan, panel["ret"])), windows)
    with pytest.raises(StatsInputError, match="no window"):
        estimate_decay(panel, windows.iloc[:2])
    swapped = windows.rename(
        columns={"sample_end": "publication_date", "publication_date": "sample_end"}
    )
    with pytest.raises(StatsInputError, match="after the publication"):
        estimate_decay(panel, swapped)
    short = panel[panel["date"] < "1984-01-01"]
    with pytest.raises(StatsInputError, match="need at least"):
        estimate_decay(short, windows)


def test_one_sided_p_values_and_records(rng: np.random.Generator) -> None:
    from scipy import stats

    panel, windows = _simulate(rng, 5)
    res = estimate_decay(panel, windows, alternative="less", distribution="t")
    pooled = res.pooled
    assert (pooled.alternative, pooled.distribution, pooled.clustering) == ("less", "t", "month")
    assert pooled.post_publication_p == pytest.approx(
        stats.t.cdf(pooled.post_publication_t, df=pooled.df), abs=1e-12
    )
    assert pooled.post_publication_p < 0.05  # the planted decay is negative
    two = estimate_decay(panel, windows).pooled
    assert two.post_publication_p == pytest.approx(
        2 * stats.norm.sf(abs(two.post_publication_t)), abs=1e-12
    )
    assert 0.0 <= two.post_sample_p <= 1.0


def test_two_way_clustering_option(rng: np.random.Generator) -> None:
    panel, windows = _simulate(rng, 12)
    one = estimate_decay(panel, windows).pooled
    two = estimate_decay(panel, windows, pooled_clustering="two-way").pooled
    assert two.clustering == "month and anomaly"
    assert two.post_publication == pytest.approx(one.post_publication, abs=1e-14)
    assert two.post_publication_se > 0 and two.post_publication_se != one.post_publication_se
    with pytest.raises(StatsInputError):
        estimate_decay(panel, windows, pooled_clustering="three-way")  # type: ignore[arg-type]


def test_windows_from_years_and_january_is_first_post_publication_month() -> None:
    end, pub = windows_from_years(1990, 1993)
    assert end == pd.Timestamp("1990-12-31") and pub == pd.Timestamp("1993-12-31")
    dates = pd.to_datetime(["1990-12-31", "1991-01-31", "1993-12-31", "1994-01-31"])
    panel = pd.DataFrame({"anomaly": "x", "date": dates, "ret": 0.01})
    out = label_windows(panel, windows_frame(["x"], [1990], [1993]))
    assert out["post_sample"].tolist() == [False, True, True, False]
    assert out["post_publication"].tolist() == [False, False, False, True]
    with pytest.raises(StatsInputError):
        windows_from_years(1995, 1993)
    with pytest.raises(StatsInputError):
        windows_from_years(1990.5, 1993)  # type: ignore[arg-type]


def test_anomaly_with_no_post_sample_months(rng: np.random.Generator) -> None:
    dates = pd.date_range("1980-01-31", periods=240, freq="ME")
    rows = []
    for name, pub_year in (("same", 1989), ("later", 1991)):
        mean = np.where(dates.year <= pub_year, 0.006, 0.003)
        rows.append(
            pd.DataFrame({"anomaly": name, "date": dates, "ret": mean + rng.normal(0, 0.03, 240)})
        )
    panel = pd.concat(rows, ignore_index=True)
    windows = windows_frame(["same", "later"], [1989, 1989], [1989, 1991])
    res = estimate_decay(panel, windows)
    same, later = res.per_anomaly
    assert same.n_post_sample == 0 and np.isnan(same.post_sample) and np.isnan(same.post_sample_p)
    assert same.n_in_sample == 120 and same.n_post_publication == 120
    assert abs(same.post_publication - (-0.003)) < 4 * same.post_publication_se
    assert later.n_post_sample == 24 and not np.isnan(later.post_sample)
    assert res.pooled.n_post_sample == 24
    # Post-sample months are not subject to min_obs, but in-sample and post-publication still are.
    with pytest.raises(StatsInputError, match="need at least"):
        estimate_decay(panel, windows, min_obs=121)
