"""scripts/v2_run_look.py end to end on synthetic files. Nothing real is read."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SIGNALS = ("A", "B", "ShortInterest", "VolumeTrend")


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("v2_run_look", SCRIPTS / "v2_run_look.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_run_look"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_release(path: Path, end: str = "2026-12", drop_b: bool = False, seed: int = 4) -> None:
    rows = []
    for k, s in enumerate(SIGNALS):
        # Same values for the same month whatever the end date, so two releases can be compared.
        rng = np.random.default_rng([seed, k])
        full = rng.normal(0.8, 2.0, (200, 2))
        dates = pd.period_range("2015-01", end, freq="M")
        for i, d in enumerate(dates):
            if drop_b and s == "B" and d >= pd.Period("2026-01", "M"):
                continue
            ts = d.to_timestamp() + pd.Timedelta(days=27)
            rows.append((s, "LS", ts, full[i, 0]))
            rows.append((s, "01", ts, full[i, 1]))
    pd.DataFrame(rows, columns=["signalname", "port", "date", "ret"]).to_csv(path, index=False)


def make_support(tmp_path: Path) -> dict[str, Path]:
    pool = tmp_path / "pool.csv"
    pd.DataFrame({"signalname": list(SIGNALS), "included": True}).to_csv(pool, index=False)
    rng = np.random.default_rng(9)
    idx = pd.period_range("2000-01", periods=200, freq="M").to_timestamp(how="end").normalize()
    noise = pd.DataFrame(rng.normal(0.004, 0.02, (200, 4)), index=idx, columns=list(SIGNALS))
    noise.index.name = "date"
    noise_path = tmp_path / "noise.csv"
    noise.to_csv(noise_path)
    return {"pool": pool, "noise": noise_path}


CAL = ["--n-paths", "60", "--n-boot", "99"]


def test_calibrate_then_run_writes_the_look_and_logs(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)
    sup = make_support(tmp_path)
    cuts = tmp_path / "cuts.json"
    root = ["--repo-root", str(tmp_path)]
    assert (
        mod.main(
            [
                *root,
                "calibrate",
                "--noise-panel",
                str(sup["noise"]),
                "--members",
                ",".join(SIGNALS),
                "--out",
                str(cuts),
                *CAL,
            ]
        )
        == 0
    )
    pd.DataFrame(
        {
            "signalname": list(SIGNALS),
            "v1_sharpe": 0.8,
            "posterior_mean": 0.5,
            "posterior_sd": 0.2,
            "pi_low_12": -1.0,
            "pi_high_12": 2.0,
        }
    ).to_csv(tmp_path / "eb.csv", index=False)
    idx = pd.period_range("2026-01", periods=12, freq="M").to_timestamp(how="end").normalize()
    costs = pd.DataFrame(
        [(s, d, 0.001, 0.5) for s in ("ShortInterest", "VolumeTrend") for d in idx],
        columns=["signalname", "date", "cost", "turnover"],
    )
    costs.to_csv(tmp_path / "costs.csv", index=False)
    out = tmp_path / "out"
    code = mod.main(
        [
            *root,
            "run",
            "--release",
            str(rel),
            "--look",
            "1",
            "--cutoffs",
            str(cuts),
            "--pool",
            str(sup["pool"]),
            "--narrow-pool",
            str(sup["pool"]),
            "--reason",
            "test look",
            "--out-dir",
            str(out),
            "--eb-posteriors",
            str(tmp_path / "eb.csv"),
            "--costs-csv",
            str(tmp_path / "costs.csv"),
        ]
    )
    assert code == 0
    row = pd.read_csv(out / "v2_look1.csv").iloc[0]
    assert row["n_months"] == 12
    assert row["last_month"] == "2026-12"
    assert row["seed"] == 20261225
    assert row["count"] <= 100
    assert (out / "v2_look1_e1.csv").exists()
    net = pd.read_csv(out / "v2_look1_net.csv")
    assert set(net["signal"]) == {"ShortInterest", "VolumeTrend"}
    assert (net["decision"] == "none (descriptive)").all()
    log = [
        json.loads(x)
        for x in (tmp_path / "logs" / "forward_unlocks.jsonl").read_text().splitlines()
    ]
    assert len(log) == 1
    assert log[0]["look"] == 1


def test_run_refuses_before_opening_when_the_pool_shrank(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel, drop_b=True)  # B has no 2026 months
    sup = make_support(tmp_path)
    cuts = tmp_path / "cuts.json"
    root = ["--repo-root", str(tmp_path)]
    mod.main(
        [
            *root,
            "calibrate",
            "--noise-panel",
            str(sup["noise"]),
            "--members",
            ",".join(SIGNALS),
            "--out",
            str(cuts),
            *CAL,
        ]
    )
    code = mod.main(
        [
            *root,
            "run",
            "--release",
            str(rel),
            "--look",
            "1",
            "--cutoffs",
            str(cuts),
            "--pool",
            str(sup["pool"]),
            "--narrow-pool",
            str(sup["pool"]),
            "--reason",
            "x",
            "--out-dir",
            str(tmp_path / "o"),
        ]
    )
    assert code == 2
    assert not (tmp_path / "logs" / "forward_unlocks.jsonl").exists()
    # Recalibrate for the reduced pool, and then it runs.
    small = tmp_path / "small.json"
    mod.main(
        [
            *root,
            "calibrate",
            "--noise-panel",
            str(sup["noise"]),
            "--members",
            "A,ShortInterest,VolumeTrend",
            "--out",
            str(small),
            *CAL,
        ]
    )
    code = mod.main(
        [
            *root,
            "run",
            "--release",
            str(rel),
            "--look",
            "1",
            "--cutoffs",
            str(small),
            "--pool",
            str(sup["pool"]),
            "--narrow-pool",
            str(sup["pool"]),
            "--reason",
            "x",
            "--out-dir",
            str(tmp_path / "o"),
        ]
    )
    assert code == 0
    row = pd.read_csv(tmp_path / "o" / "v2_look1.csv").iloc[0]
    assert row["members"] == "A;ShortInterest;VolumeTrend"
    assert row["dropped"] == "B:ended before 2026-01"


def test_too_few_months_exits_nonzero_and_logs_nothing(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel, end="2026-08")
    sup = make_support(tmp_path)
    cuts = tmp_path / "cuts.json"
    root = ["--repo-root", str(tmp_path)]
    mod.main(
        [
            *root,
            "calibrate",
            "--noise-panel",
            str(sup["noise"]),
            "--members",
            ",".join(SIGNALS),
            "--out",
            str(cuts),
            *CAL,
        ]
    )
    code = mod.main(
        [
            *root,
            "run",
            "--release",
            str(rel),
            "--look",
            "1",
            "--cutoffs",
            str(cuts),
            "--pool",
            str(sup["pool"]),
            "--narrow-pool",
            str(sup["pool"]),
            "--reason",
            "x",
            "--out-dir",
            str(tmp_path / "o"),
        ]
    )
    # Every signal has 8 forward months, fewer than 12, so all are dropped and the pool differs.
    assert code == 2
    assert not (tmp_path / "logs" / "forward_unlocks.jsonl").exists()


def test_membership_and_revision_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel, drop_b=True)
    sup = make_support(tmp_path)
    root = ["--repo-root", str(tmp_path)]
    assert (
        mod.main(
            [
                *root,
                "membership",
                "--release",
                str(rel),
                "--pool",
                str(sup["pool"]),
                "--narrow-pool",
                str(sup["pool"]),
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "dropped: B (ended before 2026-01)" in text
    assert "triggers look 1" in text
    assert not (tmp_path / "logs").exists()  # dates only, nothing logged
    fam = pd.DataFrame({"signalname": list(SIGNALS), "year": 2016})
    fam.to_csv(tmp_path / "family.csv", index=False)
    old = tmp_path / "old.csv"
    make_release(old, end="2025-12")
    new = tmp_path / "new.csv"
    make_release(new, drop_b=False)
    out = tmp_path / "rev.csv"
    code = mod.main(
        [
            *root,
            "revision",
            "--new",
            str(new),
            "--old",
            str(old),
            "--reason",
            "rev",
            "--family",
            str(tmp_path / "family.csv"),
            "--pool",
            str(sup["pool"]),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    tab = pd.read_csv(out)
    assert (tab["r2"] > 0.999).all()
    assert not tab["changed"].any()
    assert len((tmp_path / "logs" / "v2_revision_checks.jsonl").read_text().splitlines()) == 2


def test_run_refuses_a_look_that_is_not_the_triggered_one(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)  # 12 balanced months: triggers look 1 only
    sup = make_support(tmp_path)
    cuts = tmp_path / "cuts.json"
    root = ["--repo-root", str(tmp_path)]
    mod.main(
        [*root, "calibrate", "--noise-panel", str(sup["noise"]), "--members",
         ",".join(SIGNALS), "--out", str(cuts), *CAL]
    )  # fmt: skip
    base = [
        *root,
        "run",
        "--release",
        str(rel),
        "--cutoffs",
        str(cuts),
        "--pool",
        str(sup["pool"]),
        "--narrow-pool",
        str(sup["pool"]),
    ]
    base += ["--reason", "x", "--out-dir", str(tmp_path / "o")]
    assert mod.main([*base, "--look", "2"]) == 2
    assert mod.main([*base, "--look", "1", "--looks-run", "1"]) == 2
    assert not (tmp_path / "logs" / "forward_unlocks.jsonl").exists()


def test_membership_applies_changed_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)
    sup = make_support(tmp_path)
    args = ["--repo-root", str(tmp_path), "membership", "--release", str(rel)]
    args += ["--pool", str(sup["pool"]), "--narrow-pool", str(sup["pool"]), "--changed", "A"]
    assert mod.main(args) == 0
    text = capsys.readouterr().out
    assert "dropped: A (definition changed)" in text
    assert "triggers look 1" in text


def add_short_wide_member(release: Path, name: str = "W", months: int = 10) -> None:
    """Append a signal that has only some forward months, so it breaks the wide balance."""
    frame = pd.read_csv(release, parse_dates=["date"])
    dates = pd.period_range("2026-01", periods=months, freq="M")
    rows = [(name, "LS", d.to_timestamp() + pd.Timedelta(days=27), 0.5) for d in dates]
    extra = pd.DataFrame(rows, columns=["signalname", "port", "date", "ret"])
    pd.concat([frame, extra]).to_csv(release, index=False)


def make_wide_pool(tmp_path: Path, extra: str = "W") -> Path:
    wide = tmp_path / "wide.csv"
    pd.DataFrame({"signalname": [*SIGNALS, extra], "included": True}).to_csv(wide, index=False)
    return wide


def run_args(
    tmp_path: Path, rel: Path, cuts: Path, pool: Path, narrow: Path, look: str
) -> list[str]:
    return [
        "--repo-root", str(tmp_path), "run", "--release", str(rel), "--look", look,
        "--cutoffs", str(cuts), "--pool", str(pool), "--narrow-pool", str(narrow),
        "--reason", "x", "--out-dir", str(tmp_path / "o"),
    ]  # fmt: skip


def test_wide_run_below_the_narrow_trigger_is_refused(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel, end="2027-12")  # 24 balanced months: narrow triggers look 2
    sup = make_support(tmp_path)
    wide = make_wide_pool(tmp_path, extra="B")  # same members, the wide file just differs
    cuts = tmp_path / "cuts.json"
    mod.main(
        ["--repo-root", str(tmp_path), "calibrate", "--noise-panel", str(sup["noise"]),
         "--members", ",".join(SIGNALS), "--out", str(cuts), *CAL]
    )  # fmt: skip
    code = mod.main(run_args(tmp_path, rel, cuts, wide, sup["pool"], "1"))
    assert code == 2
    assert not (tmp_path / "logs" / "forward_unlocks.jsonl").exists()
    assert not (tmp_path / "o").exists()


def test_wide_pool_short_of_balanced_months_is_not_run(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)  # narrow has 12 balanced months, look 1
    add_short_wide_member(rel, "W", months=10)  # wide has only 10 balanced months
    sup = make_support(tmp_path)
    wide = make_wide_pool(tmp_path)
    cuts = tmp_path / "cuts.json"
    mod.main(
        ["--repo-root", str(tmp_path), "calibrate", "--noise-panel", str(sup["noise"]),
         "--members", ",".join(SIGNALS), "--out", str(cuts), *CAL]
    )  # fmt: skip
    code = mod.main(run_args(tmp_path, rel, cuts, wide, sup["pool"], "1"))
    assert code == 0
    assert not (tmp_path / "logs").exists()  # nothing logged, no returns opened
    row = pd.read_csv(tmp_path / "o" / "v2_look1_wide.csv").iloc[0]
    assert row["status"] == "not run"
    assert "10 balanced months, need 12" in row["reason"]
    assert not (tmp_path / "o" / "v2_look1.csv").exists()


def test_membership_reports_whether_the_wide_pool_can_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)
    add_short_wide_member(rel, "W", months=10)
    sup = make_support(tmp_path)
    wide = make_wide_pool(tmp_path)
    args = ["--repo-root", str(tmp_path), "membership", "--release", str(rel)]
    assert mod.main([*args, "--pool", str(wide), "--narrow-pool", str(sup["pool"])]) == 0
    text = capsys.readouterr().out
    assert "narrow pool triggers look 1" in text
    assert "not run (10 balanced months, need 12)" in text


def test_narrow_run_is_unchanged_with_a_separate_wide_pool_present(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)
    add_short_wide_member(rel, "W", months=10)
    sup = make_support(tmp_path)
    cuts = tmp_path / "cuts.json"
    mod.main(
        ["--repo-root", str(tmp_path), "calibrate", "--noise-panel", str(sup["noise"]),
         "--members", ",".join(SIGNALS), "--out", str(cuts), *CAL]
    )  # fmt: skip
    code = mod.main(run_args(tmp_path, rel, cuts, sup["pool"], sup["pool"], "1"))
    assert code == 0
    row = pd.read_csv(tmp_path / "o" / "v2_look1.csv").iloc[0]
    assert row["n_months"] == 12
    assert row["members"] == ";".join(SIGNALS)


def _membership_args(tmp_path: Path, sup: dict[str, Path], rel: Path) -> list[str]:
    return [
        "--repo-root",
        str(tmp_path),
        "membership",
        "--release",
        str(rel),
        "--pool",
        str(sup["pool"]),
        "--narrow-pool",
        str(sup["pool"]),
    ]


def _run_args(tmp_path: Path, sup: dict[str, Path], rel: Path, cuts: Path) -> list[str]:
    return [
        "--repo-root",
        str(tmp_path),
        "run",
        "--release",
        str(rel),
        "--look",
        "1",
        "--cutoffs",
        str(cuts),
        "--pool",
        str(sup["pool"]),
        "--narrow-pool",
        str(sup["pool"]),
        "--reason",
        "test look",
        "--out-dir",
        str(tmp_path / "out"),
    ]


def test_membership_record_and_run_checks(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel, drop_b=True)
    sup = make_support(tmp_path)
    rec = tmp_path / "rec.csv"
    assert mod.main([*_membership_args(tmp_path, sup, rel), "--membership-out", str(rec)]) == 0
    row = pd.read_csv(rec, dtype=str, keep_default_na=False).iloc[0]
    assert len(row["release_sha256"]) == 64
    assert row["release_last_month"] == "2026-12"
    assert row["kept"] == "A;ShortInterest;VolumeTrend"
    assert row["dropped"] == "B:ended before 2026-01"
    assert row["narrow_trigger"] == "1"
    assert not (tmp_path / "logs").exists()
    cuts = tmp_path / "cuts.json"
    members = "A,ShortInterest,VolumeTrend"
    cal = ["--repo-root", str(tmp_path), "calibrate", "--noise-panel", str(sup["noise"])]
    assert mod.main([*cal, "--members", members, "--out", str(cuts), *CAL]) == 0
    base = _run_args(tmp_path, sup, rel, cuts)
    # A record that disagrees with the pool refuses before any log.
    bad = tmp_path / "bad.csv"
    pd.DataFrame([{**row.to_dict(), "kept": "A;B"}]).to_csv(bad, index=False)
    assert mod.main([*base, "--drop", "B", "--membership", str(bad)]) == 2
    assert not (tmp_path / "logs").exists()
    # A previous record that dropped B needs B in --drop.
    assert mod.main([*base, "--previous-membership", str(rec)]) == 2
    assert not (tmp_path / "logs").exists()
    ok = [*base, "--drop", "B", "--membership", str(rec), "--previous-membership", str(rec)]
    assert mod.main(ok) == 0
    out = pd.read_csv(tmp_path / "out" / "v2_look1.csv").iloc[0]
    assert out["mirrored_max_count"] == 17  # narrow, look 1, from the committed lower file
    assert out["mirrored_count"] >= 1
    assert out["n_blocks"] == 1


def test_calibrate_lower_tail_writes_a_json_that_run_can_use(tmp_path: Path) -> None:
    mod = load_script()
    rel = tmp_path / "rel.csv"
    make_release(rel)
    sup = make_support(tmp_path)
    cal = ["--repo-root", str(tmp_path), "calibrate", "--noise-panel", str(sup["noise"])]
    members = ",".join(SIGNALS)
    up, low = tmp_path / "up.json", tmp_path / "low.json"
    assert mod.main([*cal, "--members", members, "--out", str(up), *CAL]) == 0
    assert mod.main([*cal, "--members", members, "--out", str(low), "--tail", "lower", *CAL]) == 0
    got = json.loads(low.read_text())["cutoffs"]["max_count"]
    assert len(got) == 3
    base = _run_args(tmp_path, sup, rel, up)
    assert mod.main([*base, "--cutoffs-lower", str(low)]) == 0
    out = pd.read_csv(tmp_path / "out" / "v2_look1.csv").iloc[0]
    assert out["mirrored_max_count"] == got[0]
