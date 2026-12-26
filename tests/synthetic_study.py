"""Synthetic study inputs shared by the script tests (no real data anywhere)."""

from pathlib import Path

import numpy as np
import pandas as pd

N_PRED, N_PLANTED, N_PASS, N_FAIL, N_PLACEBO = 30, 5, 10, 10, 20
PUB_YEAR, END_YEAR = 2000, 1998
TURNOVER, PLANTED_BPS, DEC_SENTINEL = 0.3, 100.0, 0.5
FILLED = 0.02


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


def build_inputs(tmp: Path) -> dict[str, Path]:
    """Write fake ports, placebo ports, family, SignalDoc, validation, costs and leg spreads."""
    gen = np.random.default_rng(7)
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
            "Predictability in OP": ["indirect"] * (N_PLACEBO - 4) + ["4_not"] * 4,
            "LongDescription": [
                "Quarterly version" if i % 5 == 0 else "Some placebo" for i in range(N_PLACEBO)
            ],
            "Evidence Summary": [
                "HXZ variant" if i % 2 == 0 else "t=0.3" for i in range(N_PLACEBO)
            ],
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
            "filled_share": FILLED,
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
    return paths
