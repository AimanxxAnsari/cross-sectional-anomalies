"""Known-answer tests for csa.revision.tiny_stocks, on synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from csa import pipeline
from csa.errors import StatsInputError
from csa.revision import windows_for
from csa.revision.tiny_stocks import (
    _absorb,
    file_layout,
    gross_tests,
    h1_sample,
    pooled_fit,
    survivor_status,
)
from csa.stats import label_windows


def _family(names: list[str]) -> pd.DataFrame:
    # Publication years differ by anomaly so the dummies are not pure month effects.
    years = [1993 + 2 * k for k in range(len(names))]
    ends = [1988 + k for k in range(len(names))]
    return pd.DataFrame(
        {"signalname": names, "year": years, "sample_end_year": ends, "included_h2": True}
    )


def _panel(
    names: list[str], rng: np.random.Generator, shift: float = 0.0, shift_year: int = 1995
) -> pd.DataFrame:
    months = pd.period_range("1980-01", "2015-12", freq="M")
    rows = []
    for name in names:
        mean = 0.004
        ret = rng.normal(mean, 0.01, len(months))
        ret = ret + np.where(months > pd.Period(f"{shift_year}-12", freq="M"), shift, 0.0)
        rows.append(pd.DataFrame({"anomaly": name, "date": months.to_timestamp("M"), "ret": ret}))
    out = pd.concat(rows, ignore_index=True)
    out["month"] = pd.to_datetime(out["date"]).dt.to_period("M")
    return out


def test_pooled_fit_matches_registered_decay_test(rng: np.random.Generator) -> None:
    names = ["a", "b", "c", "d"]
    long = _panel(names, rng, shift=-0.003)
    windows = windows_for(names, _family(names))
    ref = pipeline.decay_test(long[["anomaly", "date", "ret"]], windows).pooled
    fit = pooled_fit(label_windows(long[["anomaly", "date", "ret"]], windows))
    assert fit["post_publication_coef"] == pytest.approx(ref.post_publication, rel=1e-9)
    assert fit["post_publication_se"] == pytest.approx(ref.post_publication_se, rel=1e-9)


def test_absorb_equals_dummy_regression(rng: np.random.Generator) -> None:
    # Unbalanced two-way panel: the demeaned slope must equal the least-squares dummy slope.
    rows = [(a, m) for a in range(5) for m in range(30) if (a + m) % 7 != 0]
    a_idx = np.array([r[0] for r in rows])
    m_idx = np.array([r[1] for r in rows])
    x = rng.normal(size=len(rows))
    y = 2.0 * x + 0.5 * a_idx - 0.2 * m_idx + rng.normal(scale=0.1, size=len(rows))
    dm = _absorb(np.column_stack([y, x]), [m_idx, a_idx])
    slope_fe = float(np.linalg.lstsq(dm[:, [1]], dm[:, 0], rcond=None)[0][0])
    dummies = pd.concat(
        [
            pd.get_dummies(a_idx, prefix="a", drop_first=True),
            pd.get_dummies(m_idx, prefix="m", drop_first=True),
        ],
        axis=1,
    ).astype(float)
    design = sm.add_constant(pd.concat([pd.Series(x, name="x"), dummies], axis=1))
    slope_ols = float(sm.OLS(y, design).fit().params["x"])
    assert slope_fe == pytest.approx(slope_ols, rel=1e-6)


def test_fixed_effects_remove_a_common_month_shock(rng: np.random.Generator) -> None:
    # A shock shared by all anomalies after 1995 loads on post_publication without month effects
    # and disappears with them. The true decay is zero.
    names = ["a", "b", "c", "d", "e", "f"]
    long = _panel(names, rng, shift=-0.004)
    windows = windows_for(names, _family(names))
    lab = label_windows(long[["anomaly", "date", "ret"]], windows)
    plain = pooled_fit(lab)
    fixed = pooled_fit(lab, fixed_effects="both", clustering="two-way")
    assert plain["post_publication_coef"] < -0.003
    assert abs(fixed["post_publication_coef"]) < 0.0015


def test_break_dummy_absorbs_a_calendar_shift(rng: np.random.Generator) -> None:
    names = list("abcdefgh")
    long = _panel(names, rng, shift=-0.004, shift_year=2005)
    windows = windows_for(names, _family(names))
    lab = label_windows(long[["anomaly", "date", "ret"]], windows)
    fit = pooled_fit(lab, break_year=2005)
    assert fit["calendar_break_coef"] == pytest.approx(-0.004, abs=0.0015)
    assert abs(fit["post_publication_coef"]) < 0.0015


def test_pooled_fit_rejects_unknown_options(rng: np.random.Generator) -> None:
    names = ["a", "b"]
    lab = label_windows(
        _panel(names, rng)[["anomaly", "date", "ret"]], windows_for(names, _family(names))
    )
    with pytest.raises(StatsInputError):
        pooled_fit(lab, fixed_effects="anomaly")
    with pytest.raises(StatsInputError):
        pooled_fit(lab, clustering="week")


def test_h1_sample_drops_short_anomalies(rng: np.random.Generator) -> None:
    names = ["a", "b"]
    long = _panel(names, rng)
    long = long[~((long["anomaly"] == "b") & (long["month"] > pd.Period("1996-03", freq="M")))]
    windows = windows_for(names, _family(names))
    kept, kept_windows, dropped = h1_sample(long[["anomaly", "date", "ret"]], windows, 12)
    assert dropped == ["b"]
    assert set(kept["anomaly"]) == {"a"} and list(kept_windows["anomaly"]) == ["a"]


def test_gross_tests_lists_missing_signals_and_corrects_within_file(
    rng: np.random.Generator,
) -> None:
    names = ["strong", "weak", "absent"]
    long = _panel(["strong", "weak"], rng)
    long.loc[long["anomaly"] == "strong", "ret"] += 0.02
    table, missing, short = gross_tests(long, _family(names))
    assert missing == ["absent"] and short == []
    assert set(table["signalname"]) == {"strong", "weak"}
    assert bool(table.set_index("signalname").loc["strong", "reject_by"])


def test_survivor_status_labels() -> None:
    table = pd.DataFrame({"signalname": ["a", "b"], "reject_by": [True, False]})
    out = survivor_status(table, missing=["c"], short=["d"], registered=["a", "b", "c", "d"])
    assert out["status"].tolist() == ["yes", "no", "missing", "too_short"]


def test_file_layout_reads_ports_only(tmp_path: Path) -> None:
    frame = pd.DataFrame({"signalname": ["x", "x"], "port": ["01", "LS"], "ret": [1.0, 2.0]})
    path = tmp_path / "f.parquet"
    frame.to_parquet(path)
    info = file_layout(path)
    assert info["has_LS"] is True and info["n_ports"] == 2
    frame.loc[1, "port"] = "10"
    frame.to_parquet(path)
    assert file_layout(path)["has_LS"] is False


def test_fixed_effects_collinear_design_raises(rng: np.random.Generator) -> None:
    # One shared sample end and publication year make the window dummies pure month effects.
    names = ["a", "b", "c"]
    fam = pd.DataFrame(
        {"signalname": names, "year": 1995, "sample_end_year": 1990, "included_h2": True}
    )
    lab = label_windows(_panel(names, rng)[["anomaly", "date", "ret"]], windows_for(names, fam))
    with pytest.raises(StatsInputError):
        pooled_fit(lab, fixed_effects="both")
