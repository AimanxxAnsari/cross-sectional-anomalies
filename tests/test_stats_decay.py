"""Post-publication decay: window conventions and recovery of planted means."""

import numpy as np
import pandas as pd
import pytest

from csa.errors import StatsInputError
from csa.stats import estimate_decay, label_windows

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
