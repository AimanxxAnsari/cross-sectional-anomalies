"""JKP loader, I1 gate and Holm, and I2, on synthetic files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.data import DataConfig
from csa.errors import MissingSignalError, SchemaError
from csa.v2.international import (
    JKP_MAP,
    JkpSchema,
    i1_window,
    load_jkp_factor,
    run_i1,
    run_i2,
    wide_by_osap,
)


def make_jkp(
    path: Path,
    factors: tuple[str, ...] = ("ret_1_0", "niq_su", "pi_nix", "div12m_me"),
    start: str = "1995-01",
    end: str = "2026-06",
    means: dict[str, float] | None = None,
    seed: int = 3,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.period_range(start, end, freq="M").to_timestamp(how="end").normalize()
    rows = []
    for loc, wt in (("world_ex_us", "vw_cap"), ("world_ex_us", "ew"), ("usa", "vw_cap")):
        for f in factors:
            mu = (means or {}).get(f, 0.004)
            r = rng.normal(mu, 0.02, len(dates))
            for d, v in zip(dates, r, strict=True):
                rows.append((loc, f, "m", wt, 1, 40, d, v))
    df = pd.DataFrame(
        rows,
        columns=[
            "location",
            "name",
            "freq",
            "weighting",
            "direction",
            "n_countries",
            "date",
            "ret",
        ],
    )
    df.to_csv(path, index=False)
    return df


def cfg_for(tmp_path: Path) -> DataConfig:
    return DataConfig(repo_root=tmp_path, holdout_log_path=tmp_path / "logs" / "holdout.jsonl")


def test_loader_caps_at_2025_12_and_logs_first(tmp_path: Path) -> None:
    f = tmp_path / "w.csv"
    make_jkp(f)
    out = load_jkp_factor(
        f, factors=["ret_1_0", "niq_su"], reason="I1", data_config=cfg_for(tmp_path)
    )
    assert out["date"].max() == pd.Timestamp("2025-12-31")
    assert set(out["name"]) == {"ret_1_0", "niq_su"}
    # only world_ex_us vw_cap: 372 months from 1995-01 to 2025-12 per factor
    assert out.groupby("name").size().to_dict() == {"ret_1_0": 372, "niq_su": 372}
    lines = (tmp_path / "logs" / "jkp_access.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    assert rec["months_last"] == "2025-12"
    assert rec["region"] == "world_ex_us"
    assert rec["weighting"] == "vw_cap"
    assert rec["reason"] == "I1"
    assert rec["factors"] == ["ret_1_0", "niq_su"]


def test_schema_mismatch_fails_loudly_and_logs_nothing(tmp_path: Path) -> None:
    f = tmp_path / "w.csv"
    df = make_jkp(f)
    df.rename(columns={"ret": "return"}).to_csv(f, index=False)
    with pytest.raises(SchemaError, match="ret"):
        load_jkp_factor(f, factors=["ret_1_0"], reason="x", data_config=cfg_for(tmp_path))
    assert not (tmp_path / "logs").exists()
    # A config field fixes it.
    out = load_jkp_factor(
        f,
        factors=["ret_1_0"],
        reason="x",
        data_config=cfg_for(tmp_path),
        schema=JkpSchema(ret_col="return"),
    )
    assert len(out) == 372


def test_missing_factor_region_and_duplicates(tmp_path: Path) -> None:
    f = tmp_path / "w.csv"
    df = make_jkp(f)
    with pytest.raises(MissingSignalError):
        load_jkp_factor(f, factors=["nope"], reason="x", data_config=cfg_for(tmp_path))
    with pytest.raises(SchemaError):
        load_jkp_factor(
            f, factors=["ret_1_0"], region="mars", reason="x", data_config=cfg_for(tmp_path)
        )
    dup = pd.concat([df, df.iloc[:1]])
    dup.to_csv(f, index=False)
    with pytest.raises(SchemaError, match="duplicate"):
        load_jkp_factor(f, factors=["ret_1_0"], reason="x", data_config=cfg_for(tmp_path))
    assert not (tmp_path / "logs").exists()


def test_window_starts_after_publication_or_first_jkp_month() -> None:
    first = pd.Period("1995-01", "M")
    assert i1_window(first, 2005)[0] == pd.Period("2006-01", "M")
    assert i1_window(first, 1990)[0] == first  # published before JKP starts
    assert i1_window(first, 2005)[1] == pd.Period("2025-12", "M")


def panel(means: dict[str, float], seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1995-01", "2025-12", freq="M").to_timestamp(how="end").normalize()
    return pd.DataFrame({k: rng.normal(v, 0.02, len(idx)) for k, v in means.items()}, index=idx)


PUB = {"STreversal": 2000, "EarningsSurprise": 2010, "Tax": 2015, "DivYieldST": 1990}


def test_i1_windows_per_signal() -> None:
    res = run_i1(panel(dict.fromkeys(PUB, 0.004)), PUB)
    sig = res.signals.set_index("signal")
    assert sig.loc["EarningsSurprise", "window_start"] == "2011-01"
    assert sig.loc["DivYieldST", "window_start"] == "1995-01"  # first JKP month, not 1991
    assert sig.loc["Tax", "n_months"] == 120
    assert (sig["window_end"] == "2025-12").all()
    assert res.pool["n_months"] == 120  # balanced months: the shortest window


def test_gate_open_and_holm_picks_the_strong_signals() -> None:
    means = {"STreversal": 0.02, "EarningsSurprise": 0.02, "Tax": 0.0, "DivYieldST": 0.0}
    res = run_i1(panel(means, seed=11), PUB)
    sig = res.signals.set_index("signal")
    assert res.gate_reject
    assert bool(sig.loc["STreversal", "reject"]) and bool(sig.loc["EarningsSurprise", "reject"])
    assert not bool(sig.loc["Tax", "reject"])
    assert res.n_reject >= 2
    assert (sig["p_holm"] >= sig["p"]).all()


def test_gate_closed_blocks_holm_even_if_one_signal_is_significant() -> None:
    # One strong signal among noise: Holm alone would reject it, but the pooled gate does not.
    means = {"STreversal": 0.0, "EarningsSurprise": 0.0, "Tax": 0.0, "DivYieldST": 0.0}
    p = panel(means, seed=2)
    p["STreversal"] += 0.0
    res = run_i1(p, PUB)
    sig = res.signals
    # Force the situation directly: make one very strong, the other three negative so the pool
    # mean is below zero.
    p2 = panel(
        {"STreversal": 0.03, "EarningsSurprise": -0.02, "Tax": -0.02, "DivYieldST": -0.02}, 7
    )
    res2 = run_i1(p2, PUB)
    assert not res2.gate_reject
    assert bool(res2.signals.set_index("signal").loc["STreversal", "holm_significant"])
    assert res2.n_reject == 0
    assert not res2.signals["reject"].any()
    assert len(sig) == 4


def test_holm_adjusts_over_the_four(rng: np.random.Generator) -> None:
    res = run_i1(panel(dict.fromkeys(PUB, 0.006), seed=21), PUB)
    p = res.signals["p"].to_numpy()
    order = np.argsort(p)
    expected = np.minimum(np.maximum.accumulate(p[order] * (4 - np.arange(4))), 1.0)
    got = res.signals["p_holm"].to_numpy()[order]
    assert got == pytest.approx(expected)


def test_i2_pre_minus_post_and_short_pre_window() -> None:
    idx = pd.period_range("1995-01", "2025-12", freq="M").to_timestamp(how="end").normalize()
    rng = np.random.default_rng(1)
    base = pd.DataFrame(
        {
            "STreversal": rng.normal(0.01, 0.001, len(idx)),
            "Tax": rng.normal(0.01, 0.001, len(idx)),
        },
        index=idx,
    )
    # STreversal: sample ends 1997, published 2000 -> pre window is 1998-2000, 36 months.
    base.loc["1998-01-01":"2000-12-31", "STreversal"] = 0.03
    # Tax: sample ends 2004, published 2005 -> pre window is 12 months, too short.
    us = pd.DataFrame(
        {
            "signalname": ["STreversal", "Tax"],
            "in_sample_mean": [0.03, 0.004],
            "post_sample": [0.02, 0.001],
            "post_publication": [0.005, 0.0005],
            "alternative": ["less", "less"],
        }
    )
    out = run_i2(
        base,
        {"STreversal": 2000, "Tax": 2005},
        {"STreversal": 1997, "Tax": 2004},
        us,
    ).set_index("signal")
    assert out.loc["STreversal", "n_pre"] == 36
    assert out.loc["STreversal", "exus_pre_bps"] == pytest.approx(300.0)
    assert out.loc["STreversal", "exus_diff_bps"] == pytest.approx(
        out.loc["STreversal", "exus_pre_bps"] - out.loc["STreversal", "exus_post_bps"]
    )
    assert out.loc["STreversal", "us_diff_bps"] == pytest.approx(150.0)
    assert np.isnan(out.loc["Tax", "exus_diff_bps"])
    assert "12 months" in out.loc["Tax", "exus_reason"]
    assert out.loc["Tax", "us_diff_bps"] == pytest.approx(5.0)
    # The v1 coefficients are changes from the in-sample mean, so the US means add it back.
    assert out.loc["STreversal", "us_pre_bps"] == pytest.approx(500.0)
    assert out.loc["STreversal", "us_post_bps"] == pytest.approx(350.0)


def test_wide_by_osap_orders_and_renames(tmp_path: Path) -> None:
    f = tmp_path / "w.csv"
    make_jkp(f)
    out = load_jkp_factor(
        f, factors=list(JKP_MAP.values()), reason="x", data_config=cfg_for(tmp_path)
    )
    wide = wide_by_osap(out)
    assert list(wide.columns) == list(JKP_MAP.keys())
    assert wide.index.max() == pd.Timestamp("2025-12-31")
