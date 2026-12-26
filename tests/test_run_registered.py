"""End-to-end test of scripts/run_registered.py on synthetic fixtures only (no real data)."""

import dataclasses
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from csa.registered import REGISTERED

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_registered.py"
N_PRED, N_PLANTED, N_PASS, N_FAIL, N_PLACEBO = 30, 5, 10, 10, 20
PUB_YEAR, END_YEAR = 2000, 1998
TURNOVER, PLANTED_BPS, DEC_SENTINEL = 0.3, 100.0, 0.5
HIGH_START, N_BOOT = 1985, 200
HOLDOUT_MONTHS = pd.period_range("2024-01", "2025-12", freq="M")


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_registered", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_registered"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ports(names: list[str], means: dict[str, tuple[float, float]], gen) -> pd.DataFrame:
    """Percent LS returns 1985-01 to 2025-12; means are (in-sample, post-publication) decimals."""
    dates = pd.date_range("1985-01-31", "2025-12-31", freq="ME")
    frames = []
    for n in names:
        m_in, m_post = means[n]
        pub = pd.Timestamp(PUB_YEAR, 12, 31)
        mean = np.where(dates <= pub, m_in, m_post)
        ret = mean + gen.normal(0.0, 0.03, len(dates))
        ret[dates >= "2024-01-01"] = DEC_SENTINEL  # must never be read
        frames.append(
            pd.DataFrame(
                {
                    "signalname": n,
                    "port": "LS",
                    "date": dates.date,
                    "ret": ret * 100.0,
                    "signallag": 1.0,
                    "Nlong": 100,
                    "Nshort": 100,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def run_out(runner: ModuleType, tmp_path_factory: pytest.TempPathFactory):
    gen = np.random.default_rng(7)
    tmp = tmp_path_factory.mktemp("fixture")
    names = [f"S{i:02d}" for i in range(N_PRED)]
    spreads = {n: 0.004 + 0.0004 * i for i, n in enumerate(names[: N_PASS + N_FAIL])}
    means = {}
    for i, n in enumerate(names):
        post = PLANTED_BPS / 1e4 if i < N_PLANTED else 0.0
        # Cheaper to trade, larger decay; planted signals keep the same decay as the others.
        in_sample = 0.025 - 1.5 * spreads.get(n, 0.008) + post
        means[n] = (in_sample, post)
    _ports(names, means, gen).to_parquet(tmp / "ports.parquet")
    placebos = [f"P{i:02d}" for i in range(N_PLACEBO)]
    _ports(placebos, {p: (0.0, 0.0) for p in placebos}, gen).to_parquet(tmp / "placebo.parquet")

    family = pd.DataFrame(
        {
            "signalname": names,
            "year": PUB_YEAR,
            "sample_end_year": END_YEAR,
            "included_h2": [n != names[-1] for n in names],
        }
    )
    family.to_csv(tmp / "family.csv", index=False)
    doc = pd.DataFrame(
        {
            "Acronym": placebos,
            "Cat.Signal": "Placebo",
            "Predictability in OP": "x",
            "Year": PUB_YEAR,
            "SampleStartYear": 1985,
            "SampleEndYear": END_YEAR,
            "Stock Weight": "EW",
            "LS Quantile": 0.2,
            "Quantile Filter": np.nan,
            "Portfolio Period": 1.0,
            "Filter": np.nan,
            "Cat.Form": "continuous",
        }
    )
    doc.to_csv(tmp / "SignalDoc.csv", index=False)
    status = ["pass"] * N_PASS + ["fail"] * N_FAIL + ["unsupported"] * (N_PRED - N_PASS - N_FAIL)
    pd.DataFrame({"signalname": names, "status": status}).to_csv(tmp / "val.csv", index=False)
    legs = pd.DataFrame(
        {
            "signalname": list(spreads),
            "status": ["pass"] * N_PASS + ["fail"] * N_FAIL,
            "half_spread_in_sample": list(spreads.values()),
        }
    )
    legs.to_csv(tmp / "legs.csv", index=False)
    months = pd.date_range("1985-01-31", "2023-12-31", freq="ME")
    rows = [
        {
            "signalname": n,
            "month": m,
            "turnover": TURNOVER,
            "half_spread": spreads[n],
            "cost": TURNOVER * spreads[n],
            "status": "ok",
        }
        for n in list(spreads)
        for m in months
    ]
    pd.DataFrame(rows).to_parquet(tmp / "costs.parquet")
    paths = {
        "returns": tmp / "ports.parquet",
        "placebo_returns": tmp / "placebo.parquet",
        "signal_doc": tmp / "SignalDoc.csv",
        "family": tmp / "family.csv",
        "validation": tmp / "val.csv",
        "costs": tmp / "costs.parquet",
        "leg_spreads": tmp / "legs.csv",
        "out_dir": tmp / "out",
    }
    frames = runner.run(paths, n_boot=N_BOOT)
    return paths, frames


EXPECTED = [
    "h1_decay_per_anomaly",
    "h1_decay_pooled",
    "h2_gross",
    "h2_summary",
    "h3_net_primary",
    "h3_net_secondary",
    "h3_summary",
    "h3_excluded",
    "h4",
    "placebo_h2",
    "placebo_summary",
    "run_settings",
]


def test_end_to_end_writes_every_file(run_out) -> None:
    paths, frames = run_out
    for stem in EXPECTED:
        f = paths["out_dir"] / f"{stem}.csv"
        assert f.exists() and f.stat().st_size > 0, stem
        assert set(frames) >= set(EXPECTED)
    h2 = pd.read_csv(paths["out_dir"] / "h2_gross.csv")
    for col in ("mean_bps", "t", "p", "p_by", "p_bh", "p_holm", "p_rw", "reject_rw", "survives"):
        assert col in h2.columns
    assert len(h2) == N_PRED - 1  # the excluded signal is not tested
    assert "S29" not in set(h2["signalname"])


def test_planted_post_publication_effects_recovered(run_out) -> None:
    _, frames = run_out
    h2 = frames["h2_gross"].set_index("signalname")
    planted = h2.iloc[:N_PLANTED]
    assert planted["survives"].all()
    assert planted["reject_rw"].sum() >= N_PLANTED - 1
    assert (planted["mean_bps"] - PLANTED_BPS).abs().max() < 40
    nulls = h2.iloc[N_PLANTED:]
    assert nulls["survives"].sum() <= 1
    summ = frames["h2_summary"].set_index("item")["value"]
    assert float(summ["survivors_by"]) >= N_PLANTED
    assert summ["best_anomaly_by_sharpe"] in set(h2.index[:N_PLANTED])
    assert float(summ["dsr_n_trials"]) == N_PRED - 1


def test_planted_decay_detected_in_h1(run_out) -> None:
    _, frames = run_out
    pooled = frames["h1_decay_pooled"].iloc[0]
    assert pooled["post_publication"] < 0
    assert pooled["post_publication_p"] < 0.01
    assert pooled["alternative"] == "less" and pooled["distribution"] == "t"
    assert len(frames["h1_decay_per_anomaly"]) == N_PRED - 1


def test_net_is_below_gross_and_break_even_formula(run_out) -> None:
    _, frames = run_out
    for label in ("primary", "secondary"):
        res = frames[f"h3_net_{label}"]
        assert (res["mean_bps"] < res["gross_mean_bps"]).all()
        spreads = {f"S{i:02d}": 0.004 + 0.0004 * i for i in range(N_PASS + N_FAIL)}
        expected_cost_bps = res["signalname"].map(spreads) * TURNOVER * 1e4
        np.testing.assert_allclose(
            res["gross_mean_bps"] - res["mean_bps"], expected_cost_bps, rtol=1e-9
        )
        # c* = mean gross / mean two-sided turnover, in bps per unit traded.
        np.testing.assert_allclose(
            res["break_even_cost_bps"], res["gross_mean_bps"] / TURNOVER, rtol=1e-9
        )
    assert len(frames["h3_net_primary"]) == N_PASS
    assert len(frames["h3_net_secondary"]) == N_FAIL
    prim = frames["h3_net_primary"].set_index("signalname")
    assert prim.iloc[:N_PLANTED]["survives"].all()  # 100 bps gross, 4 to 6 bps cost


def test_h4_negative_slope_and_secondary_labelled(run_out) -> None:
    _, frames = run_out
    h4 = frames["h4"]
    prim = h4[h4["model"] == "primary"].iloc[0]
    assert prim["estimate"] < 0 and prim["p_less"] < 0.05
    assert prim["n"] == N_PASS + N_FAIL
    sec = h4[h4["model"] == "secondary_with_pass_dummy"]
    assert set(sec["term"]) == {"spread", "passed"}
    assert prim["cov_type"] == REGISTERED.h4_cov_type


def test_placebos_run_separately_and_rarely_survive(run_out) -> None:
    _, frames = run_out
    plc = frames["placebo_h2"]
    assert len(plc) == N_PLACEBO and set(plc["signalname"]).isdisjoint(
        frames["h2_gross"]["signalname"]
    )
    summ = frames["placebo_summary"].set_index("item")["value"]
    assert float(summ["survivors_by"]) <= 1
    assert float(summ["family_size"]) == N_PLACEBO


def test_no_holdout_month_in_any_output(run_out) -> None:
    paths, frames = run_out
    for stem in ("h2_gross", "h3_net_primary", "h3_net_secondary", "placebo_h2"):
        last = pd.PeriodIndex(frames[stem]["last_month"]).max()
        assert last <= pd.Period("2023-12", freq="M"), stem
    # The holdout sentinel return (50 percent a month) would show up as a huge mean.
    assert frames["h2_gross"]["mean_bps"].abs().max() < 500
    for stem in (e for e in EXPECTED if e != "run_settings"):  # settings list the sealed months
        text = (paths["out_dir"] / f"{stem}.csv").read_text()
        assert not re.search(r"\b202[45]-\d\d", text), stem


def test_run_settings_record_registered_values(run_out, runner: ModuleType) -> None:
    _, frames = run_out
    s = frames["run_settings"].set_index("setting")
    assert s.loc["alternative", "value"] == "greater"
    assert s.loc["distribution", "value"] == "t"
    assert float(s.loc["fdr_q", "value"]) == REGISTERED.fdr_q
    assert int(s.loc["seed", "value"]) == REGISTERED.seed
    assert int(s.loc["romano_wolf_n_boot", "value"]) == N_BOOT
    assert bool(s.loc["romano_wolf_n_boot", "differs_from_registered"])
    default = runner.settings_frame(REGISTERED).set_index("setting")
    assert not default["differs_from_registered"].any()
    assert runner.main.__doc__
    assert dataclasses.replace(REGISTERED).romano_wolf_n_boot == 10_000


def test_script_never_touches_the_holdout_loader_or_raw_estimators() -> None:
    text = SCRIPT.read_text()
    assert "load_holdout_returns" not in text
    for forbidden in ("newey_west_mean(", "estimate_decay(", "romano_wolf(", "adjust_pvalues("):
        assert forbidden not in text, forbidden
    # Only the spec override carries a replication count; no estimator call passes its own.
    assert not re.search(r"\bn_boot=", text)
