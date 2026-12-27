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
  revision_costs_membership.csv     per signal and leg: share of months within 5% of signallag
  revision_costs_membership_summary.csv  how many signals agree
  revision_costs_power.csv          simulated and analytic power of the registered H5 test, plus
                                    the months needed for 80% power and the power at that length
  revision_costs_us_momentum.csv    US momentum 2003-01 to 2023-12: main repo monthly file and
                                    Part 1 daily file, side by side
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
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
    annual_from_monthly,
    compare_to_published,
    cost_status,
    daily_to_monthly,
    h4_ols_rows,
    leg_agreement,
    leg_signal_means,
    months_needed,
    normal_power,
    parse_daily_factor,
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
PART1_MOM_DAILY = (
    REPO_ROOT.parent / "momentum-trading-strategy" / "factors" / "F-F_Momentum_Factor_daily_CSV.zip"
)
TARGET_POWER = 0.8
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


def run_membership() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of comparable months within 5% of the published signallag, per validated signal.

    Same rebuild as the signal check (signed convention, one-month signal lag). Months are
    classified once per leg: published infinite, published missing, rebuilt missing, comparable.
    """
    validation = pd.read_csv(OUT / "turnover_validation.csv")
    names = validation.loc[validation["status"] == "pass", "signalname"].tolist()
    family = pd.read_csv(OUT / "family.csv")
    windows = rr.windows_for(names, family).set_index("anomaly")
    pub_month = pd.to_datetime(windows["publication_date"])
    doc = pd.read_csv(RAW / "SignalDoc.csv").set_index("Acronym")
    pub_all = _read_published(names)
    rows = []
    for name in names:
        row = cast(pd.Series, doc.loc[name]).copy()
        row["Acronym"] = name
        panel = _read_panel(name)
        pub = pub_all.loc[pub_all["signalname"] == name, ["month", "port", "signallag"]]
        top_port = max(pub["port"].unique())
        rules = rules_from_signal_doc(row, signal_lag=1)
        members = build_membership(panel, rules)
        rebuilt = leg_signal_means(panel, members, 1)
        cut = int(pub_month[name].year * 12 + pub_month[name].month - 1)
        res = leg_agreement(rebuilt, pub, rules.sign, top_port, cut)
        rows.append({"label": LABEL, "signalname": name, "sign": rules.sign, **res})
        log.info("membership done for %s", name)
    detail = pd.DataFrame(rows)
    for leg in ("long", "short"):
        detail[f"not_comparable_{leg}"] = (
            detail[f"published_months_{leg}"] - detail[f"comparable_{leg}"]
        )
        detail[f"why_not_comparable_{leg}"] = [
            _why(
                r[f"published_infinite_{leg}"],
                r[f"published_missing_{leg}"],
                r[f"rebuilt_missing_{leg}"],
            )
            for _, r in detail.iterrows()
        ]
    summ = pd.DataFrame(
        [
            {
                "label": LABEL,
                "n_signals": len(detail),
                "n_agree": int(detail["agree"].sum()),
                "tolerance": 0.05,
                "min_share_both_legs": 0.96,
                "n_with_any_not_comparable": int(
                    (
                        (detail["not_comparable_long"] > 0) | (detail["not_comparable_short"] > 0)
                    ).sum()
                ),
                "signals_not_agreeing": ";".join(detail.loc[~detail["agree"], "signalname"]),
            }
        ]
    )
    return detail, summ


def _why(inf: float, nan: float, rebuilt: float) -> str:
    """Plain-text reason counts for the months that could not be compared."""
    parts = []
    if inf:
        parts.append(f"{int(inf)} published average infinite")
    if nan:
        parts.append(f"{int(nan)} published average missing")
    if rebuilt:
        parts.append(f"{int(rebuilt)} rebuilt average missing")
    return "; ".join(parts) if parts else "none"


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


def run_power(n_paths: int, n_boot: int, n_paths_long: int) -> pd.DataFrame:
    """Power of the registered H5 test by simulation, plus an analytic reference."""
    net = shortinterest_net()
    mean, sd = float(net.mean()), float(net.std(ddof=1))
    h3 = pd.read_csv(OUT / "h3_net_primary.csv")
    ref_mean_bps = float(h3.loc[h3["signalname"] == "ShortInterest", "mean_bps"].to_numpy()[0])
    block = REGISTERED.holdout_block_length
    months = 24
    rows: list[dict[str, object]] = []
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
    rows += _months_needed_rows(mean, sd, ref_mean_bps, len(net), block, n_paths_long, n_boot)
    return pd.DataFrame(rows)


def _months_needed_rows(
    mean: float,
    sd: float,
    ref_mean_bps: float,
    v1_months: int,
    block: int,
    n_paths: int,
    n_boot: int,
) -> list[dict[str, object]]:
    """Months for 80% power at the in-sample net effect, then simulated power at that length."""
    exact = months_needed(mean, sd, power=TARGET_POWER)
    n = int(np.ceil(exact))
    common = {
        "label": LABEL,
        "mean_multiple": 1.0,
        "mean_bps": mean * BPS,
        "sd_bps": sd * BPS,
        "n_months": n,
        "block_length": block,
        "seed": SEED,
        "v1_net_months": float(v1_months),
        "v1_net_mean_bps_check": mean * BPS,
        "h3_net_primary_mean_bps": ref_mean_bps,
        "n_boot_registered": REGISTERED.holdout_n_boot,
        "months_needed_exact": exact,
    }
    analytic = normal_power(mean, sd / np.sqrt(n))
    sim = simulate_holdout_power(
        mean, sd, n_months=n, n_paths=n_paths, n_boot=n_boot, block_length=block, seed=SEED
    )
    log.info(
        "months needed %.2f; simulated power at %d months: %.4f", exact, n, sim["rejection_rate"]
    )
    return [
        {
            **common,
            "scenario": "months needed for 80% power (one-sided 5%, normal approximation)",
            "analytic_normal_power": analytic,
        },
        {
            **common,
            "scenario": "simulated power at the months needed (registered bootstrap)",
            **sim,
            "analytic_normal_power": analytic,
        },
    ]


def _momentum_row(
    source: str, vintage: str, monthly: pd.Series, reference: pd.Series | None
) -> dict[str, object]:
    """One momentum row: Newey-West test on the monthly series plus both annual figures."""
    row = mean_row(monthly)
    out: dict[str, object] = {
        "label": LABEL,
        "series": "US momentum factor (French Mom, long-short, before costs)",
        "first_month": str(monthly.index.min()),
        "last_month": str(monthly.index.max()),
        "n_months": len(monthly),
        **row,
        "mean_pct_a_year": row["estimate_bps"] * 12 / 100.0,
        "sharpe_annualised": float(monthly.mean() / monthly.std(ddof=1) * np.sqrt(12)),
        "test": "one-sided greater, Newey-West, registered lag rule",
        "source": source,
        "crsp_vintage": vintage,
        **annual_from_monthly(monthly),
    }
    if reference is None:
        out.update({"max_abs_diff_to_main_bps": 0.0, "n_months_differ_over_1bp": 0.0})
        out["corr_with_main"] = 1.0
    else:
        d = (monthly - reference).abs() * BPS
        out["max_abs_diff_to_main_bps"] = float(d.max())
        out["n_months_differ_over_1bp"] = float((d > 1.0).sum())
        out["corr_with_main"] = float(monthly.corr(reference))
    return out


def _window(s: pd.Series) -> pd.Series:
    return s.loc[(s.index >= MOM_START) & (s.index <= MOM_END)]


def run_us_momentum() -> pd.DataFrame:
    """US momentum 2003-01 to 2023-12 from two pinned French files, side by side.

    Row 1 (kept as before): this repo's monthly Mom file. Rows 2 and 3: Part 1's daily momentum
    file, turned into months by compounding and by summing, to separate the data source from the
    compounding choice. Part 1's file is read only up to 2023-12-31.
    """
    main = _window(load_factors()["Mom"])
    with zipfile.ZipFile(PART1_MOM_DAILY) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    daily = parse_daily_factor(text, LAST_YYYYMM * 100 + 31)
    rows = [_momentum_row("main repo monthly file", "202610", main, None)]
    for how, name in (
        ("compound", "Part 1 daily file, compounded to months"),
        ("sum", "Part 1 daily file, summed to months"),
    ):
        rows.append(_momentum_row(name, "202609", _window(daily_to_monthly(daily, how)), main))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-paths", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=REGISTERED.holdout_n_boot)
    ap.add_argument("--n-paths-long", type=int, default=2000)
    ap.add_argument("--only", choices=["h4", "status", "signal", "membership", "power", "momentum"])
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
        run_power(args.n_paths, args.n_boot, args.n_paths_long).to_csv(
            OUT / "revision_costs_power.csv", index=False
        )
    if want("membership"):
        detail, summ = run_membership()
        detail.to_csv(OUT / "revision_costs_membership.csv", index=False)
        summ.to_csv(OUT / "revision_costs_membership_summary.csv", index=False)
    if want("momentum"):
        run_us_momentum().to_csv(OUT / "revision_costs_us_momentum.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
