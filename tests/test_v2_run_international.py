"""scripts/v2_run_international.py end to end on a synthetic JKP file."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FACTORS = {
    "STreversal": "ret_1_0",
    "EarningsSurprise": "niq_su",
    "Tax": "pi_nix",
    "DivYieldST": "div12m_me",
}


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "v2_run_international", SCRIPTS / "v2_run_international.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_run_international"] = mod
    spec.loader.exec_module(mod)
    return mod


def write_inputs(tmp_path: Path) -> Path:
    rng = np.random.default_rng(8)
    dates = pd.period_range("1995-01", "2026-03", freq="M").to_timestamp(how="end").normalize()
    rows = []
    for f in FACTORS.values():
        for d in dates:
            rows.append(("world_ex_us", f, "m", "vw_cap", 1, 40, d, rng.normal(0.006, 0.02)))
    path = tmp_path / "jkp.csv"
    pd.DataFrame(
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
    ).to_csv(path, index=False)
    pd.DataFrame(
        {
            "signalname": list(FACTORS),
            "year": [2000, 2010, 2015, 1990],
            "sample_end_year": [1998, 2008, 2012, 1988],
        }
    ).to_csv(tmp_path / "family.csv", index=False)
    pd.DataFrame(
        {
            "signalname": list(FACTORS),
            "in_sample_mean": 0.012,
            "post_sample": 0.01,
            "post_publication": 0.004,
            "alternative": "less",
        }
    ).to_csv(tmp_path / "us.csv", index=False)
    return path


def test_script_writes_tables_and_logs_first(tmp_path: Path) -> None:
    mod = load_script()
    jkp = write_inputs(tmp_path)
    out = tmp_path / "out"
    code = mod.main(
        [
            "--jkp-file",
            str(jkp),
            "--reason",
            "I1 once",
            "--family",
            str(tmp_path / "family.csv"),
            "--us",
            str(tmp_path / "us.csv"),
            "--out-dir",
            str(out),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    sig = pd.read_csv(out / "v2_i1_signals.csv")
    assert set(sig["signal"]) == set(FACTORS)
    assert (sig["window_end"] == "2025-12").all()
    assert sig["source"].str.contains("CC BY-NC 4.0").all()
    pool = pd.read_csv(out / "v2_i1_pool.csv")
    assert bool(pool.loc[0, "gate_reject"])
    i2 = pd.read_csv(out / "v2_i2.csv")
    assert len(i2) == 4
    rec = json.loads((tmp_path / "logs" / "jkp_access.jsonl").read_text().splitlines()[0])
    assert rec["months_last"] == "2025-12"


def test_script_exits_nonzero_on_a_schema_mismatch(tmp_path: Path) -> None:
    mod = load_script()
    jkp = write_inputs(tmp_path)
    pd.read_csv(jkp).drop(columns=["n_countries"]).to_csv(jkp, index=False)
    code = mod.main(
        [
            "--jkp-file",
            str(jkp),
            "--reason",
            "x",
            "--family",
            str(tmp_path / "family.csv"),
            "--us",
            str(tmp_path / "us.csv"),
            "--out-dir",
            str(tmp_path / "o"),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert code == 2
    assert not (tmp_path / "logs").exists()
