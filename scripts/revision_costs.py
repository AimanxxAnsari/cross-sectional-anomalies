"""W3 (post-registration): H4 with controls, cost status, signal check, holdout power, US momentum.

Run: uv run python scripts/revision_costs.py [--n-paths 2000] [--n-boot 10000]

Every number is written to results/revision_costs_*.csv. Returns come only from the locked
loader (nothing after 2023-12). Signals and published signallag are read with a date filter
that stops at 2023-12. The holdout is never opened: the power simulation uses the v1 pre-2024
net series of ShortInterest only. All of this is post-registration work.

Outputs:
  revision_costs_h4.csv             registered H4 reproduced, then the controls (labelled)
  revision_costs_status.csv         validated / unvalidated / no cost for the gross survivors
  revision_costs_signal_check.csv   rebuilt leg average signal against the published signallag
  revision_costs_signal_summary.csv match counts out of the validated signals
  revision_costs_power.csv          simulated and analytic power of the registered H5 test
  revision_costs_us_momentum.csv    French UMD, 2003-01 to 2023-12
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from csa.costs.membership import build_membership, rules_from_signal_doc
from csa.data import load_returns
from csa.data.config import REPO_ROOT
from csa.registered import REGISTERED
from csa.revision import load_factors, mean_row
from csa.revision.costs_power import (
    compare_to_published,
    cost_status,
    h4_ols_rows,
    leg_signal_means,
    normal_power,
    simulate_holdout_power,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_registered as rr

log = logging.getLogger("revision_costs")

SEED = 20261227
LABEL = "post-registration"
BPS = 1e4
LAST_YYYYMM = 202312
LAST_DATE = pd.Timestamp("2023-12-31")
MOM_START, MOM_END = pd.Period("2003-01", "M"), pd.Period("2023-12", "M")
POWER_MULTIPLES = (0.0, 0.5, 1.0, 1.5, 2.0)
SIGNAL_LAGS = (1, 0)
# "signed" is the primary reading; "unsigned" was a first guess that does not fit, kept on record.
CONVENTIONS = ("signed", "unsigned")
CLOSE_REL = 0.10  # a stricter, magnitude check reported beside the sign and direction match
RAW = REPO_ROOT / "data" / "raw"
OUT = REPO_ROOT / "results"


def run_h4(returns: pd.DataFrame, family: pd.DataFrame, leg: pd.DataFrame) -> pd.DataFrame:
    """Registered H4 reproduced exactly, then the controls. Reproduction diff is in the output."""
    spec = REGISTERED
    data = rr.h4_inputs(returns, family, leg, spec)
    names = data.index.tolist()
    table = rr.decay_bps_table(
        rr.to_long(returns, names), rr.windows_for(names, family), spec.decay_min_obs
    )
    data["in_sample_mean_bps"] = table["in_sample_mean_bps"]
    val = data[data["passed"] == 1.0]
    rows: list[dict[str, object]] = []
    specs = [
        ("registered", data, ["spread_bps"], "all rebuilt (60)"),
        ("control_in_sample_mean", data, ["spread_bps", "in_sample_mean_bps"], "all rebuilt (60)"),
        (
            "control_in_sample_mean_and_pass",
            data,
            ["spread_bps", "in_sample_mean_bps", "passed"],
            "all rebuilt (60)",
        ),
        ("registered_validated_only", val, ["spread_bps"], "validated only"),
        (
            "control_in_sample_mean_validated_only",
            val,
            ["spread_bps", "in_sample_mean_bps"],
            "validated only",
        ),
    ]
    for label, frame, cols, sample in specs:
        rows += h4_ols_rows(frame, cols, label, sample)
    out = pd.DataFrame(rows)
    out.insert(0, "label", LABEL)
    ref = pd.read_csv(OUT / "h4.csv")
    reg = ref.loc[ref["model"] == "primary"].iloc[0]
    mine = out[(out["model"] == "registered") & (out["term"] == "spread_bps")].iloc[0]
    out["registered_check_slope_diff"] = float(mine["estimate"] - reg["estimate"])
    out["registered_check_t_diff"] = float(mine["t"] - reg["t"])
    return out


def run_status(family_h2: pd.DataFrame) -> pd.DataFrame:
    """Cost status of the registered gross BY survivors."""
    gross = pd.read_csv(OUT / "h2_gross.csv")
    surv = gross.loc[gross["reject_by"], "signalname"].tolist()
    validation = pd.read_csv(OUT / "turnover_validation.csv")
    costs = rr.read_costs(REPO_ROOT / "data" / "interim" / "costs_monthly.parquet")
    out = cost_status(surv, validation, set(costs["signalname"]))
    out.insert(0, "label", LABEL)
    return out


def _read_panel(signal: str) -> pd.DataFrame:
    """One signal column up to 2023-12 (predicate pushdown, so later months are not loaded)."""
    tbl = pq.read_table(
        RAW / "Predictors.parquet",
        columns=["permno", "yyyymm", signal],
        filters=[("yyyymm", "<=", LAST_YYYYMM)],
    )
    out: pd.DataFrame = tbl.to_pandas().rename(columns={signal: "value"})
    return out


def _read_published(signals: list[str]) -> pd.DataFrame:
    """Published signallag by month and port for the named signals, up to 2023-12."""
    tbl = pq.read_table(
        RAW / "PredictorPortsFull.parquet",
        columns=["signalname", "port", "date", "signallag"],
        filters=[("signalname", "in", signals)],
    )
    df = tbl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    df = df.loc[(df["date"] <= LAST_DATE) & (df["port"] != "LS")].copy()
    df["month"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
    result: pd.DataFrame = df
    return result


def run_signal_check() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuilt leg average signal against published signallag, for every validated signal.

    Published signallag sits on the quantile portfolios, matched on the holding
    month. Lags 1 (the pipeline default) and 0 are reported.
    """
    validation = pd.read_csv(OUT / "turnover_validation.csv")
    names = validation.loc[validation["status"] == "pass", "signalname"].tolist()
    doc = pd.read_csv(RAW / "SignalDoc.csv").set_index("Acronym")
    pub_all = _read_published(names)
    rows = []
    for name in names:
        row = cast(pd.Series, doc.loc[name]).copy()
        row["Acronym"] = name
        panel = _read_panel(name)
        pub = pub_all.loc[pub_all["signalname"] == name, ["month", "port", "signallag"]]
        top_port = max(pub["port"].unique())
        for lag in SIGNAL_LAGS:
            rules = rules_from_signal_doc(row, signal_lag=lag)
            members = build_membership(panel, rules)
            rebuilt = leg_signal_means(panel, members, lag)
            for convention in CONVENTIONS:
                res = compare_to_published(rebuilt, pub, rules.sign, top_port, convention)
                rows.append(
                    {
                        "label": LABEL,
                        "signalname": name,
                        "signal_lag": lag,
                        "convention": convention,
                        "sign": rules.sign,
                        "top_port": top_port,
                        **res,
                    }
                )
        log.info("signal check done for %s", name)
    detail = pd.DataFrame(rows)
    detail["match"] = detail["sign_match"] & detail["direction_match"]
    detail["close_match"] = (
        detail["match"]
        & (detail["median_rel_diff_long"] <= CLOSE_REL)
        & (detail["median_rel_diff_short"] <= CLOSE_REL)
    )
    summ = (
        detail.groupby(["convention", "signal_lag"])
        .agg(
            n_signals=("match", "size"),
            n_match=("match", "sum"),
            n_close_match=("close_match", "sum"),
            n_sign_match=("sign_match", "sum"),
            n_direction_match=("direction_match", "sum"),
        )
        .reset_index()
    )
    summ.insert(0, "label", LABEL)
    return detail, summ


def shortinterest_net() -> pd.Series:
    """ShortInterest v1 net series (gross minus cost) on its post-publication months."""
    fam = pd.read_csv(OUT / "family.csv")
    h2 = fam.loc[fam["included_h2"].astype(bool)].reset_index(drop=True)
    names = h2["signalname"].tolist()
    returns = load_returns(RAW / "PredictorPortsFull.parquet")
    long = rr.to_long(returns, names)
    gross = rr.post_publication_wide(long, rr.windows_for(names, h2))
    costs = rr.read_costs(REPO_ROOT / "data" / "interim" / "costs_monthly.parquet")
    net, _, _, _ = rr.net_and_gross_wide(gross[["ShortInterest"]], costs)
    return net["ShortInterest"].dropna()


def run_power(n_paths: int, n_boot: int) -> pd.DataFrame:
    """Power of the registered H5 test by simulation, plus an analytic reference."""
    net = shortinterest_net()
    mean, sd = float(net.mean()), float(net.std(ddof=1))
    h3 = pd.read_csv(OUT / "h3_net_primary.csv")
    ref_mean_bps = float(h3.loc[h3["signalname"] == "ShortInterest", "mean_bps"].to_numpy()[0])
    block = REGISTERED.holdout_block_length
    months = 24
    rows = []
    for mult in POWER_MULTIPLES:
        sim = simulate_holdout_power(
            mean * mult,
            sd,
            n_months=months,
            n_paths=n_paths,
            n_boot=n_boot,
            block_length=block,
            seed=SEED,
        )
        se = sd / np.sqrt(months)
        rows.append(
            {
                "label": LABEL,
                "scenario": "v1 net mean x multiple" if mult else "null (size)",
                "mean_multiple": mult,
                "mean_bps": mean * mult * BPS,
                "sd_bps": sd * BPS,
                "n_months": months,
                "block_length": block,
                "seed": SEED,
                **sim,
                "analytic_normal_power": normal_power(mean * mult, se),
                "v1_net_months": float(len(net)),
                "v1_net_mean_bps_check": mean * BPS,
                "h3_net_primary_mean_bps": ref_mean_bps,
                "n_boot_registered": REGISTERED.holdout_n_boot,
            }
        )
        log.info("power multiple %.1f: %.4f", mult, sim["rejection_rate"])
    return pd.DataFrame(rows)


def run_us_momentum() -> pd.DataFrame:
    """French UMD over 2003-01 to 2023-12: mean, Newey-West t, annualised Sharpe."""
    mom = load_factors()["Mom"]
    mom = mom.loc[(mom.index >= MOM_START) & (mom.index <= MOM_END)]
    row = mean_row(mom)
    sharpe = float(mom.mean() / mom.std(ddof=1) * np.sqrt(12))
    return pd.DataFrame(
        [
            {
                "label": LABEL,
                "series": "US momentum factor (French Mom, long-short, before costs)",
                "first_month": str(mom.index.min()),
                "last_month": str(mom.index.max()),
                "n_months": len(mom),
                **row,
                "mean_pct_a_year": row["estimate_bps"] * 12 / 100.0,
                "sharpe_annualised": sharpe,
                "test": "one-sided greater, Newey-West, registered lag rule",
            }
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-paths", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=REGISTERED.holdout_n_boot)
    ap.add_argument("--only", choices=["h4", "status", "signal", "power", "momentum"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(exist_ok=True)

    def want(k: str) -> bool:
        return args.only in (None, k)

    if want("h4"):
        fam = pd.read_csv(OUT / "family.csv")
        ret = load_returns(RAW / "PredictorPortsFull.parquet")
        leg = pd.read_csv(OUT / "leg_spreads.csv")
        run_h4(ret, fam, leg).to_csv(OUT / "revision_costs_h4.csv", index=False)
    if want("status"):
        run_status(pd.read_csv(OUT / "family.csv")).to_csv(
            OUT / "revision_costs_status.csv", index=False
        )
    if want("signal"):
        detail, summ = run_signal_check()
        detail.to_csv(OUT / "revision_costs_signal_check.csv", index=False)
        summ.to_csv(OUT / "revision_costs_signal_summary.csv", index=False)
    if want("power"):
        run_power(args.n_paths, args.n_boot).to_csv(OUT / "revision_costs_power.csv", index=False)
    if want("momentum"):
        run_us_momentum().to_csv(OUT / "revision_costs_us_momentum.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
