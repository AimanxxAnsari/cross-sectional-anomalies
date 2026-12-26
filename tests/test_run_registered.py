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
from synthetic_study import (
    N_FAIL,
    N_PASS,
    N_PLACEBO,
    N_PLANTED,
    N_PRED,
    PLANTED_BPS,
    TURNOVER,
    build_inputs,
)

from csa.registered import REGISTERED

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_registered.py"
N_BOOT = 200


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_registered", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_registered"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run_out(runner: ModuleType, tmp_path_factory: pytest.TempPathFactory):
    paths = build_inputs(tmp_path_factory.mktemp("fixture"))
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
    "h1_dropped",
    "placebo_excluded",
    "h3_dropped_months",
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


def test_new_outputs_names_filled_share_and_header_only_files(run_out) -> None:
    paths, frames = run_out
    res = frames["h3_net_primary"]
    assert np.allclose(res["mean_filled_share"], 0.02)
    for stem, cols in (
        ("h1_dropped", ["signalname", "reason"]),
        ("h3_dropped_months", ["family", "signalname", "month"]),
        ("placebo_excluded", ["signalname", "reason"]),
    ):
        text = (paths["out_dir"] / f"{stem}.csv").read_text().splitlines()
        assert text[0].split(",")[: len(cols)] == cols
        assert len(text) == 1  # nothing was dropped in the clean fixture


def test_dropped_names_and_months_are_written(runner: ModuleType) -> None:
    spec = REGISTERED
    months = pd.period_range("2005-01", "2023-12", freq="M")
    gross = pd.DataFrame(
        np.random.default_rng(1).normal(0.003, 0.03, (len(months), 3)),
        index=months,
        columns=["A", "B", "C"],
    )
    rows = []
    for name in ("A", "B", "C"):
        keep = months if name != "C" else months[:20]  # C has too few cost months
        for m in keep:
            if name == "B" and m in (months[3], months[4]):
                continue  # two months without a cost
            rows.append((name, m, 0.001, 0.2, 0.0))
    costs = pd.DataFrame(rows, columns=["signalname", "month", "cost", "turnover", "filled_share"])
    res, _, excluded, lost = runner.run_h3_family(gross, costs, ["A", "B", "C", "Z"], spec)
    assert set(res["signalname"]) == {"A", "B"}
    assert set(excluded["signalname"]) == {"C", "Z"}
    b_lost = lost[lost["signalname"] == "B"]["month"].tolist()
    assert b_lost == [str(months[3]), str(months[4])]
    assert set(lost["signalname"]) == {"B", "C"}


def test_h1_exclusions_list_names(runner: ModuleType) -> None:
    spec = REGISTERED
    months = pd.date_range("1990-01-31", "2010-12-31", freq="ME")
    gen = np.random.default_rng(2)
    long = pd.concat(
        [
            pd.DataFrame(
                {"anomaly": n, "date": months[s:], "ret": gen.normal(0, 0.03, len(months) - s)}
            )
            for n, s in (("OK", 0), ("LATE", 230))  # LATE has no in-sample months
        ]
    )
    windows = runner.windows_for(
        ["OK", "LATE"],
        pd.DataFrame({"signalname": ["OK", "LATE"], "year": 2000, "sample_end_year": 1998}),
    )
    _, _, dropped = runner.filter_h1_sample(long, windows, spec.decay_min_obs)
    assert dropped["signalname"].tolist() == ["LATE"]
    assert "reason" in dropped.columns
