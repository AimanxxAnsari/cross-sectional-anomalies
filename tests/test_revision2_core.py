"""Synthetic known-answer tests for the round 2 windows and contrast modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from csa.errors import StatsInputError
from csa.revision.contrast import (
    Absorber,
    circular_block_indices,
    fit_contrast,
    fit_ols,
    month_bootstrap,
    month_multiplicities,
)
from csa.revision.decay_models import cluster_fit, demean
from csa.revision.windows2 import WINDOWS, apply_version, label_four_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import revision2_core as core

B1, B2 = -0.002, -0.005
FE_SETS = {"none": [], "anomaly": ["a"], "month": ["m"], "both": ["a", "m"]}


def _meta(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signalname": [f"s{i:02d}" for i in range(n)],
            "sample_start_year": [1982 + i % 4 for i in range(n)],
            "sample_end_year": [1988 + i % 5 for i in range(n)],
            "year": [1990 + i % 7 for i in range(n)],
        }
    )


def _panel(noise: float, seed: int = 1, pre_shift: float = 0.0) -> pd.DataFrame:
    """Unbalanced panel 1980-1999 with anomaly and month effects and known b1, b2."""
    rng = np.random.default_rng(seed)
    meta = _meta()
    dates = pd.date_range("1980-01-31", "1999-12-31", freq="ME")
    month_effect = rng.normal(0, 0.01, len(dates)) if noise else np.zeros(len(dates))
    frames = []
    for i, row in meta.iterrows():
        keep = dates[int(i) * 3 : len(dates) - (int(i) % 3) * 5]
        frames.append(pd.DataFrame({"anomaly": row["signalname"], "date": keep, "ret": 0.0}))
    lab = label_four_windows(pd.concat(frames, ignore_index=True), meta)
    pos = pd.Series(range(len(dates)), index=dates.to_period("M"))
    level = lab["anomaly"].str[1:].astype(int) * 0.0005 if noise else 0.006
    lab["ret"] = (
        level
        + month_effect[lab["month"].map(pos).to_numpy()]
        + B1 * lab["post_sample"]
        + B2 * lab["post_publication"]
        + pre_shift * lab["pre_start"]
        + rng.normal(0, noise, len(lab))
    )
    return lab


def _fit(p: pd.DataFrame, fe: str, two_way: bool = True, **kwargs: object):
    clusters = [p["m"], p["a"]] if two_way else [p["m"]]
    return fit_contrast(
        p["ret"],
        p["post_sample"],
        p["post_publication"],
        clusters,
        fe=[p[c] for c in FE_SETS[fe]],
        **kwargs,  # type: ignore[arg-type]
    )


def test_windows_are_exclusive_and_versions_differ_only_in_pre_start() -> None:
    lab = _panel(0.0)
    assert (lab[list(WINDOWS)].sum(axis=1) == 1).all()
    reg, drop, dummy = (apply_version(lab, v) for v in ("registered", "dropped", "dummy"))
    n_pre = int(lab["pre_start"].sum())
    assert n_pre > 0 and reg["pre_start"].sum() == 0
    assert len(drop) == len(lab) - n_pre and len(dummy) == len(reg) == len(lab)
    assert reg["in_sample"].sum() == drop["in_sample"].sum() + n_pre
    assert set(drop["a"]) == set(range(drop["anomaly"].nunique()))
    assert set(drop["m"]) == set(range(drop["month"].nunique()))


def test_window_boundaries_by_month() -> None:
    meta = pd.DataFrame(
        {
            "signalname": ["x"],
            "sample_start_year": [1990],
            "sample_end_year": [1991],
            "year": [1993],
        }
    )
    dates = pd.to_datetime(
        ["1989-12-31", "1990-01-31", "1991-12-31", "1992-01-31", "1993-12-31", "1994-01-31"]
    )
    lab = label_four_windows(pd.DataFrame({"anomaly": "x", "date": dates, "ret": 0.0}), meta)
    got = [next(w for w in WINDOWS if row[w]) for _, row in lab.iterrows()]
    assert got == [
        "pre_start",
        "in_sample",
        "in_sample",
        "post_sample",
        "post_sample",
        "post_publication",
    ]


@pytest.mark.parametrize("fe", list(FE_SETS))
def test_exact_recovery_on_unbalanced_panel(fe: str) -> None:
    p = apply_version(_panel(0.0, pre_shift=0.01), "dropped")
    fit = _fit(p, fe)
    assert fit.b1.estimate == pytest.approx(B1, abs=1e-10)
    assert fit.b2.estimate == pytest.approx(B2, abs=1e-10)
    assert fit.b2_minus_b1.estimate == pytest.approx(B2 - B1, abs=1e-10)


def test_recovery_with_noise_and_pre_start_dummy() -> None:
    p = apply_version(_panel(0.002, pre_shift=0.01), "dummy")
    fit = _fit(p, "both", extra={"pre_start": p["pre_start"]})
    for est, truth in ((fit.b1, B1), (fit.b2, B2)):
        assert abs(est.estimate - truth) < 4 * est.se
    assert fit.combo({"pre_start": 1.0}).estimate == pytest.approx(0.01, abs=1e-3)


@pytest.mark.parametrize("fe", list(FE_SETS))
@pytest.mark.parametrize("two_way", [False, True])
def test_matches_statsmodels_cr1(fe: str, two_way: bool) -> None:
    p = apply_version(_panel(0.01), "dropped")
    x = p[["post_sample", "post_publication"]].astype(float)
    y = p["ret"].to_numpy()
    if fe != "none":
        dm = demean(np.column_stack([y, x]), [p[c].to_numpy() for c in FE_SETS[fe]])
        y, x = dm[:, 0], pd.DataFrame(dm[:, 1:], columns=x.columns)
    clusters = [p["m"].to_numpy(), p["a"].to_numpy()][: 2 if two_way else 1]
    ref = cluster_fit(y, x, clusters, constant=fe == "none")
    mine = _fit(p, fe, two_way)
    for name in ref.params:
        got = mine.combo({name: 1.0})
        assert got.estimate == pytest.approx(ref.params[name], rel=1e-9)
        assert got.se == pytest.approx(ref.bse[name], rel=1e-9)
    assert mine.df == ref.df


@pytest.mark.parametrize("fe", list(FE_SETS))
def test_contrast_equals_reparameterised_regression(fe: str) -> None:
    p = apply_version(_panel(0.01), "dropped")
    diff = _fit(p, fe).b2_minus_b1
    alt = p.assign(post_sample=p["post_sample"] | p["post_publication"])
    other = _fit(alt, fe).b2
    for field in ("estimate", "se", "t", "p", "ci_low", "ci_high"):
        assert getattr(diff, field) == pytest.approx(getattr(other, field), rel=1e-8)


def test_two_way_with_repeated_intersection_clusters() -> None:
    rng = np.random.default_rng(3)
    g1, g2 = rng.integers(0, 15, 600), rng.integers(0, 9, 600)
    x = sm.add_constant(rng.normal(size=(600, 1)))
    y = x @ [1.0, 2.0] + rng.normal(size=15)[g1] + rng.normal(size=600)
    ref = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([g1, g2])})
    mine = fit_ols(y, x, ("const", "x"), [g1, g2])
    np.testing.assert_allclose(mine.cov, ref.cov_params(), rtol=1e-9)


def test_weighted_fixed_effects_match_wls_with_dummies() -> None:
    p = apply_version(_panel(0.01), "dropped")
    w = np.asarray(1.0 / p.groupby("a")["a"].transform("size"))
    mine = _fit(p, "both", two_way=False, weights=w)
    design = pd.concat(
        [
            p[["post_sample", "post_publication"]].astype(float),
            pd.get_dummies(p["a"], prefix="a", dtype=float),
            pd.get_dummies(p["m"], prefix="m", dtype=float, drop_first=True),
        ],
        axis=1,
    )
    ref = sm.WLS(p["ret"], design, weights=w).fit()
    assert mine.b1.estimate == pytest.approx(ref.params["post_sample"], rel=1e-8)
    assert mine.b2.estimate == pytest.approx(ref.params["post_publication"], rel=1e-8)


def test_weighted_covariance_matches_statsmodels_wls() -> None:
    p = apply_version(_panel(0.01), "dropped")
    w = np.asarray(1.0 / p.groupby("a")["a"].transform("size"))
    x = sm.add_constant(p[["post_sample", "post_publication"]].astype(float))
    ref = sm.WLS(p["ret"], x, weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": np.column_stack([p["m"], p["a"]])}
    )
    np.testing.assert_allclose(_fit(p, "none", weights=w).cov, ref.cov_params(), rtol=1e-9)


def test_absorber_handles_disconnected_blocks() -> None:
    rng = np.random.default_rng(4)
    a = np.concatenate([rng.integers(0, 5, 100), rng.integers(5, 9, 80)])
    m = np.concatenate([rng.integers(0, 20, 100), rng.integers(20, 33, 80)])
    v = rng.normal(size=(180, 2))
    np.testing.assert_allclose(Absorber([a, m], 180).transform(v), demean(v, [a, m]), atol=1e-9)


def test_unidentified_regressor_raises() -> None:
    p = apply_version(_panel(0.01), "dropped")
    with pytest.raises(StatsInputError, match="not separately identified"):
        _fit(p, "month", extra={"calendar": p["mo"]})


def test_non_psd_two_way_covariance_is_reported() -> None:
    # One observation per cluster pair and errors that cancel within every cluster.
    g1 = np.repeat(np.arange(4), 4)
    g2 = np.tile(np.arange(4), 4)
    y = np.where((g1 + g2) % 2 == 0, 1.0, -1.0)
    fit = fit_ols(y, np.ones((16, 1)), ("const",), [g1, g2])
    assert not fit.psd and fit.min_eig < 0
    assert np.isnan(fit.combo({"const": 1.0}).se)


def test_circular_blocks_are_contiguous_and_reproducible() -> None:
    idx = circular_block_indices(50, 12, 7, np.random.default_rng(5))
    assert idx.shape == (7, 50)
    steps = np.diff(idx, axis=1) % 50
    inside = np.arange(49) % 12 != 11
    assert (steps[:, inside] == 1).all()
    np.testing.assert_array_equal(idx, circular_block_indices(50, 12, 7, np.random.default_rng(5)))
    assert (month_multiplicities(idx, 50).sum(axis=1) == 50).all()


@pytest.mark.parametrize(
    ("effects", "fe"), [("none", "none"), ("unit", "anomaly"), ("both", "both")]
)
def test_bootstrap_draw_equals_duplicated_rows(effects: str, fe: str) -> None:
    p = apply_version(_panel(0.01), "dropped")
    n_months = int(p["m"].max()) + 1
    idx = circular_block_indices(n_months, 12, 3, np.random.default_rng(6))
    mult = np.vstack([np.ones(n_months), month_multiplicities(idx, n_months)])
    res = month_bootstrap(
        p["ret"],
        p[["post_sample", "post_publication"]],
        ("post_sample", "post_publication"),
        p["m"],
        p["a"],
        mult,
        effects,  # type: ignore[arg-type]
    )
    for draw, weights in enumerate(mult):
        rep = p.loc[p.index.repeat(weights[p["m"]].astype(int))]
        fit = _fit(rep, fe, two_way=False)
        got = dict(zip(res.names, res.coefs[draw], strict=True))
        assert got["post_sample"] == pytest.approx(fit.b1.estimate, abs=1e-10)
        assert got["post_publication"] == pytest.approx(fit.b2.estimate, abs=1e-10)


def test_bootstrap_counts_inestimable_draws() -> None:
    p = apply_version(_panel(0.01), "dropped")
    n_months = int(p["m"].max()) + 1
    mult = np.zeros((1, n_months))
    mult[0, :24] = 1.0  # early months only, nobody is published yet
    res = month_bootstrap(
        p["ret"],
        p[["post_sample", "post_publication"]],
        ("post_sample", "post_publication"),
        p["m"],
        p["a"],
        mult,
        "both",
    )
    assert np.isnan(res.coefs).all() and res.units_lost[0] > 0


# Script-level pieces


def _models(low: float, high: float) -> pd.DataFrame:
    rows = [("pooled", "base", "month", "in_sample_mean", 100.0, 0.0, 0.0)]
    for variant in ("base", "ends_2016_12", "equal_weight"):
        for clustering in ("month", "two-way"):
            mid = (low + high) / 2
            rows.append(("both", variant, clustering, "b2_minus_b1", mid, low, high))
    cols = ["model_id", "variant", "clustering", "term", "estimate_bps", "ci_low_bps"]
    out = pd.DataFrame(rows, columns=[*cols, "ci_high_bps"])
    return out.assign(window_version="dropped", se_bps=5.0, primary=False)


def _draws(diff: float) -> pd.DataFrame:
    frame = pd.DataFrame({"draw": range(5), "b2_minus_b1": diff, "in_sample_mean": np.nan})
    pooled = frame.assign(model="pooled", in_sample_mean=100.0)
    return pd.concat([frame.assign(model="primary"), pooled], ignore_index=True)


@pytest.mark.parametrize(
    ("low", "high", "diff", "main", "larger"),
    [
        (-20.0, 10.0, -20.0, True, True),
        (-28.0, 2.0, -28.0, False, True),
        (-40.0, -10.0, -40.0, False, False),
        (10.0, 40.0, 40.0, True, True),  # the previous interval with its sign flipped
    ],
)
def test_benchmark_table_known_answers(
    low: float, high: float, diff: float, main: bool, larger: bool
) -> None:
    out = core.benchmark_table(_models(low, high), _draws(diff))
    for name, fall, expected in (("main_23.7pct", 23.7, main), ("larger_32pct", 32.0, larger)):
        rows = out.loc[out["benchmark"] == name]
        assert rows["benchmark_fall_bps"].to_numpy() == pytest.approx(fall)
        assert (rows["excludes_fall_this_large"] == expected).all()
        summed = rows.loc[rows["interval"] == "bootstrap_varying_mean_sum"].iloc[0]
        assert summed["ci_low_bps"] == pytest.approx(diff + fall)
    analytic = out.loc[out["interval"] == "analytic_two-way"]
    assert (analytic["includes_zero"] == (low <= 0 <= high)).all()
    assert analytic["mde_2_80_se_bps"].to_numpy() == pytest.approx(14.0)


def _returns(names: list[str], dates: list[str]) -> pd.DataFrame:
    rows = [(n, pd.Timestamp(d), 0.01) for n in names for d in dates]
    return pd.DataFrame(rows, columns=["signalname", "date", "ret"])


def test_drop_pre_start_cuts_at_january_of_the_start_year() -> None:
    meta = pd.DataFrame({"signalname": ["x", "y"], "sample_start_year": [1990, 1991]})
    frame = _returns(["x", "y"], ["1989-12-31", "1990-01-31", "1991-01-31"])
    got = core.drop_pre_start(frame, meta)
    assert got.groupby("signalname")["date"].min().dt.year.tolist() == [1990, 1991]
    assert len(got) == 3


@pytest.mark.parametrize("start", [None, np.nan])
def test_drop_pre_start_refuses_a_signal_without_a_start_year(start: float | None) -> None:
    meta = pd.DataFrame({"signalname": ["x"], "sample_start_year": [1990]})
    if start is not None:
        meta = pd.DataFrame({"signalname": ["x", "y"], "sample_start_year": [1990, start]})
    with pytest.raises(StatsInputError, match="no sample start year"):
        core.drop_pre_start(_returns(["x", "y"], ["1990-01-31"]), meta)


def test_rebuild_spreads_known_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = {
        "Acronym": "Sig",
        "Stock Weight": "EW",
        "LS Quantile": 0.25,
        "Portfolio Period": 1,
        "Start Month": 6,
        "Sign": 1,
        "Filter": np.nan,
        "Quantile Filter": np.nan,
    }
    pd.DataFrame([doc]).to_csv(tmp_path / "SignalDoc.csv", index=False)
    months = [y * 100 + m for y in (1998, 1999) for m in range(1, 13)]
    panel = pd.DataFrame(
        [
            (permno, ym, float(permno), 0.10 if ym < 199901 else 0.02)
            for permno in (1, 2, 3, 4)
            for ym in months
        ],
        columns=["permno", "yyyymm", "Sig", "BidAskSpread"],
    )
    panel.to_parquet(tmp_path / "Predictors.parquet")
    monkeypatch.setattr(core, "RAW", tmp_path)
    leg = pd.DataFrame({"signalname": ["Sig"], "half_spread_in_sample": [0.0]})
    meta = pd.DataFrame(
        {"signalname": ["Sig"], "sample_start_year": [1999], "sample_end_year": [1999]}
    )
    got = core.rebuild_spreads(leg, meta).iloc[0]
    # Holding starts one month after the first signal, so 1998 has 11 months and 1999 has 12.
    assert got["months_with_spread_registered"] == 23
    assert got["months_with_spread_dropped"] == 12
    assert got["half_spread_in_sample_registered"] == pytest.approx(0.5 * (1.1 + 0.24) / 23)
    assert got["half_spread_in_sample_dropped"] == pytest.approx(0.01)
    assert got["coverage_in_sample_dropped"] == 1.0
