"""Run the registered H1 to H4 tests and the placebo control, writing tidy CSVs to results/.

Run: uv run python scripts/run_registered.py
Every test setting comes from csa.registered.REGISTERED through csa.pipeline. The only override
is --n-boot, which exists so the tests can run quickly; any value other than the registered one
is written to results/run_settings.csv. Returns come from the locked loader, so no month from
2024 onward is ever read. Inputs are decimals per month; outputs in bps are marked in the name.

Outputs (all in --out-dir):
  h1_decay_per_anomaly.csv, h1_decay_pooled.csv   H1 on the H2 family
  h1_dropped.csv, placebo_excluded.csv, h3_dropped_months.csv   names left out, with reasons
  h2_gross.csv, h2_summary.csv                    H2 per anomaly and family summary
  h3_net_primary.csv, h3_net_secondary.csv, h3_excluded.csv, h3_summary.csv
  h4.csv                                          H4 regression (primary and labelled secondary)
  placebo_h2.csv, placebo_summary.csv             negative control, never mixed into the family
  run_settings.csv                                the registered settings that were used
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

from csa import pipeline
from csa.data import load_returns
from csa.data.config import REPO_ROOT
from csa.data.family import read_signaldoc_predictors
from csa.errors import StatsInputError
from csa.registered import REGISTERED, RegisteredSpec
from csa.stats import (
    deflated_sharpe_ratio,
    label_windows,
    sharpe_ratio,
    windows_frame,
)

log = logging.getLogger("run_registered")

# Column names of the input files. Change them here if a producer renames a column.
SIGNAL = "signalname"
FAMILY_INCLUDED_H2 = "included_h2"
FAMILY_SAMPLE_END = "sample_end_year"
FAMILY_YEAR = "year"
VALIDATION_STATUS = "status"
STATUS_PASS = "pass"
STATUS_FAIL = "fail"
COSTS_MONTH = "month"
COSTS_COST = "cost"
COSTS_TURNOVER = "turnover"
COSTS_FILLED = "filled_share"
SPREAD_IN_SAMPLE = "half_spread_in_sample"
SPREAD_STATUS = "status"

BPS = 1e4
CORRECTIONS = ("by", "bh", "holm")

DEFAULT_PATHS = {
    "returns": REPO_ROOT / "data" / "raw" / "PredictorPortsFull.parquet",
    "placebo_returns": REPO_ROOT / "data" / "raw" / "PlaceboPortsFull.parquet",
    "signal_doc": REPO_ROOT / "data" / "raw" / "SignalDoc.csv",
    "family": REPO_ROOT / "results" / "family.csv",
    "validation": REPO_ROOT / "results" / "turnover_validation.csv",
    "costs": REPO_ROOT / "data" / "interim" / "costs_monthly.parquet",
    "leg_spreads": REPO_ROOT / "results" / "leg_spreads.csv",
    "out_dir": REPO_ROOT / "results",
}


# ---------------------------------------------------------------------------------------------
# Panels and windows
# ---------------------------------------------------------------------------------------------


def to_long(returns: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Long panel (anomaly, date, ret) for the named signals, from the locked loader output."""
    sub = returns.loc[returns[SIGNAL].isin(names), [SIGNAL, "date", "ret"]]
    out = sub.rename(columns={SIGNAL: "anomaly"}).reset_index(drop=True)
    out["ret"] = out["ret"].astype(float)
    return out


def windows_for(names: list[str], meta: pd.DataFrame) -> pd.DataFrame:
    """Windows frame from each anomaly's sample end year and publication year."""
    m = meta.set_index(SIGNAL).loc[names]
    return windows_frame(
        names, m[FAMILY_SAMPLE_END].astype(int).tolist(), m[FAMILY_YEAR].astype(int).tolist()
    )


def post_publication_wide(long: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Wide (months x anomalies) panel of post-publication returns, NaN where not observed."""
    lab = label_windows(long, windows)
    post = lab.loc[lab["post_publication"]]
    wide = post.pivot_table(
        index="month", columns="anomaly", values="ret", aggfunc="first", dropna=False
    ).sort_index()
    return wide[[a for a in windows["anomaly"] if a in wide.columns]]


def filter_h1_sample(
    long: pd.DataFrame, windows: pd.DataFrame, min_obs: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Drop anomalies with fewer than min_obs in-sample or post-publication months."""
    lab = label_windows(long, windows)
    grp = lab.groupby("anomaly")
    n_post = grp["post_publication"].sum()
    n_in = grp.size() - n_post - grp["post_sample"].sum()
    keep = n_post.index[(n_post >= min_obs) & (n_in >= min_obs)]
    names = sorted(set(windows["anomaly"]) - set(keep))
    dropped = pd.DataFrame(
        {
            SIGNAL: names,
            "reason": f"fewer than {min_obs} in-sample or post-publication months",
            "n_in_sample": [int(n_in.get(a, 0)) for a in names],
            "n_post_publication": [int(n_post.get(a, 0)) for a in names],
        }
    )
    return (
        long[long["anomaly"].isin(keep)].reset_index(drop=True),
        windows[windows["anomaly"].isin(keep)].reset_index(drop=True),
        dropped,
    )


# ---------------------------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------------------------


def run_h1(
    long: pd.DataFrame, windows: pd.DataFrame, spec: RegisteredSpec
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H1 through pipeline.decay_test. Returns (per_anomaly, pooled, dropped names)."""
    long, windows, dropped = filter_h1_sample(long, windows, spec.decay_min_obs)
    res = pipeline.decay_test(long, windows, spec)
    per = res.to_frame()
    per.index.name = SIGNAL
    per = per.reset_index()
    per["in_sample_mean_bps"] = per["in_sample_mean"] * BPS
    per["post_publication_bps"] = per["post_publication"] * BPS
    pooled = pd.DataFrame([dataclasses.asdict(res.pooled)])
    pooled["post_publication_bps"] = pooled["post_publication"] * BPS
    pooled["in_sample_mean_bps"] = pooled["in_sample_mean"] * BPS
    pooled["n_anomalies"] = len(per)
    pooled["n_dropped_min_obs"] = len(dropped)
    return per, pooled, dropped


# ---------------------------------------------------------------------------------------------
# H2 and H3: mean tests with the registered corrections
# ---------------------------------------------------------------------------------------------


def evaluate_family(wide: pd.DataFrame, spec: RegisteredSpec) -> pd.DataFrame:
    """Newey-West tests, BY, BH, Holm and Romano-Wolf for one family of return series.

    wide holds months x anomalies (NaN where not observed). Output is indexed by signal name.
    """
    mt = pipeline.mean_tests(wide, spec)
    rw = pipeline.romano_wolf_family(wide, spec)
    num = [c for c in ("mean", "se", "t", "p", "p_by", "p_bh", "p_holm", "lags", "n_months")]
    out = mt[num].astype(float)
    for c in ("reject_by", "reject_bh", "reject_holm", "survives", "approximate"):
        out[c] = mt[c].astype(bool)
    out["p_rw"] = rw["p_rw"]
    out["reject_rw"] = rw["reject_rw"].astype(bool)
    out["mean_bps"] = out["mean"] * BPS
    out["se_bps"] = out["se"] * BPS
    out["n_months"] = out["n_months"].astype(int)
    out["lags"] = out["lags"].astype(int)
    out["first_month"] = [wide[c].dropna().index.min() for c in wide.columns]
    out["last_month"] = [wide[c].dropna().index.max() for c in wide.columns]
    out.index.name = SIGNAL
    return out


def sharpe_summary(wide: pd.DataFrame, spec: RegisteredSpec) -> dict[str, float | str]:
    """Deflated Sharpe ratio of the best anomaly by Sharpe, with n_trials = family size."""
    sharpes = {}
    for name, col in wide.items():
        x = col.dropna().to_numpy(dtype=float)
        sharpes[name] = sharpe_ratio(x, spec.periods_per_year).per_period
    best = max(sharpes, key=lambda k: sharpes[k])
    dsr = deflated_sharpe_ratio(
        wide[best].dropna().to_numpy(dtype=float),
        np.array(list(sharpes.values())),
        spec.periods_per_year,
    )
    return {
        "best_anomaly_by_sharpe": str(best),
        "best_sharpe_annualised": dsr.sharpe.annualised,
        "dsr_n_trials": float(dsr.n_trials),
        "dsr_expected_max_sharpe_annualised": dsr.expected_max_annualised,
        "dsr_psr_vs_zero": dsr.psr_vs_zero,
        "dsr_deflated": dsr.deflated,
    }


def family_counts(res: pd.DataFrame) -> dict[str, float]:
    """Family size and survivor counts under every correction."""
    return {
        "family_size": float(len(res)),
        "n_approximate_below_120_months": float(res["approximate"].sum()),
        "n_positive_mean": float((res["mean"] > 0).sum()),
        "mean_of_means_bps": float(res["mean_bps"].mean()),
        "median_mean_bps": float(res["mean_bps"].median()),
        "n_uncorrected_p_below_q": float((res["p"] < REGISTERED.fdr_q).sum()),
        "survivors_by": float(res["reject_by"].sum()),
        "survivors_bh": float(res["reject_bh"].sum()),
        "survivors_holm": float(res["reject_holm"].sum()),
        "survivors_romano_wolf": float(res["reject_rw"].sum()),
    }


def run_h2(
    long: pd.DataFrame, windows: pd.DataFrame, spec: RegisteredSpec
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H2: gross post-publication tests on the family. Returns (per anomaly, summary rows)."""
    wide = post_publication_wide(long, windows)
    res = evaluate_family(wide, spec)
    items = {**family_counts(res), **sharpe_summary(wide, spec)}
    summary = pd.DataFrame({"item": list(items), "value": list(items.values())})
    return res.reset_index(), summary


# ---------------------------------------------------------------------------------------------
# H3
# ---------------------------------------------------------------------------------------------


def read_costs(path: Path) -> pd.DataFrame:
    """Monthly costs with a Period month column."""
    costs = pd.read_parquet(path)
    need = {SIGNAL, COSTS_MONTH, COSTS_COST, COSTS_TURNOVER}
    missing = need - set(costs.columns)
    if missing:
        raise StatsInputError(f"costs file is missing columns {sorted(missing)}")
    costs = costs.copy()
    costs[COSTS_MONTH] = pd.PeriodIndex(pd.to_datetime(costs[COSTS_MONTH]), freq="M")
    if costs.duplicated([SIGNAL, COSTS_MONTH]).any():
        raise StatsInputError("costs has duplicate (signal, month) rows")
    return costs


def _cost_wide(costs: pd.DataFrame, column: str, like: pd.DataFrame) -> pd.DataFrame:
    wide = costs.pivot_table(
        index=COSTS_MONTH, columns=SIGNAL, values=column, aggfunc="first", dropna=False
    )
    return wide.reindex(index=like.index, columns=like.columns)


def net_and_gross_wide(
    gross: pd.DataFrame, costs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Net returns, gross returns, turnover and filled share on the months where a cost exists.

    All four are months x anomalies with NaN elsewhere, so they share one observation pattern.
    Net = gross minus cost (both decimals per month). filled_share is the share of traded
    weight whose stock had no spread and was given the trade-weighted mean spread.
    """
    cost = _cost_wide(costs, COSTS_COST, gross)
    turn = _cost_wide(costs, COSTS_TURNOVER, gross)
    filled = _cost_wide(costs, COSTS_FILLED, gross)
    ok = cost.notna() & turn.notna() & gross.notna()
    return (gross - cost).where(ok), gross.where(ok), turn.where(ok), filled.where(ok)


def break_even_bps(gross: pd.DataFrame, turnover: pd.DataFrame) -> pd.Series:
    """c* = mean gross return / mean two-sided turnover, in bps per unit traded.

    Both means are over the same months (those with a cost). NaN if mean turnover is not > 0.
    """
    g = gross.mean(axis=0)
    t = turnover.mean(axis=0)
    out = (g / t.where(t > 0)) * BPS
    out.name = "break_even_cost_bps"
    return out


def run_h3_family(
    gross_wide: pd.DataFrame, costs: pd.DataFrame, names: list[str], spec: RegisteredSpec
) -> tuple[pd.DataFrame | None, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Net tests for one family.

    Returns (results or None, summary rows, excluded signals, post-publication months that had a
    gross return but no cost, which are left out of the net test).
    """
    cols = [n for n in names if n in gross_wide.columns]
    net, gross, turn, filled = net_and_gross_wide(gross_wide[cols], costs)
    lost = gross_wide[cols].notna() & net.isna()
    dropped_months = pd.DataFrame(
        [(c, str(m)) for c in cols for m in lost.index[lost[c]]], columns=[SIGNAL, "month"]
    )
    n_net = net.notna().sum()
    short = n_net.index[n_net < spec.min_post_publication_months]
    excluded = pd.DataFrame(
        {
            SIGNAL: [n for n in names if n not in cols] + list(short),
            "reason": ["not in the H2 family"] * (len(names) - len(cols))
            + [f"fewer than {spec.min_post_publication_months} post-publication months with a cost"]
            * len(short),
        }
    )
    keep = [c for c in cols if c not in set(short)]
    if not keep:
        return None, pd.DataFrame({"item": [], "value": []}), excluded, dropped_months
    res = evaluate_family(net[keep], spec).reset_index()
    res["gross_mean_bps"] = gross[keep].mean().to_numpy() * BPS
    res["mean_turnover"] = turn[keep].mean().to_numpy()
    res["mean_filled_share"] = filled[keep].mean().to_numpy()
    res["break_even_cost_bps"] = break_even_bps(gross[keep], turn[keep]).to_numpy()
    counts = family_counts(res.set_index(SIGNAL))
    counts["median_break_even_cost_bps"] = float(res["break_even_cost_bps"].median())
    counts["mean_gross_bps_same_months"] = float(res["gross_mean_bps"].mean())
    summary = pd.DataFrame({"item": list(counts), "value": list(counts.values())})
    return res, summary, excluded, dropped_months


# ---------------------------------------------------------------------------------------------
# H4
# ---------------------------------------------------------------------------------------------


def decay_bps_table(long: pd.DataFrame, windows: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    """In-sample mean, post-publication mean and decay (in-sample minus post), in bps a month."""
    lab = label_windows(long, windows)
    in_sample = ~(lab["post_sample"] | lab["post_publication"])
    ins = lab.loc[in_sample].groupby("anomaly")["ret"].agg(["mean", "size"])
    post = lab.loc[lab["post_publication"]].groupby("anomaly")["ret"].agg(["mean", "size"])
    out = pd.DataFrame(
        {
            "in_sample_mean_bps": ins["mean"] * BPS,
            "post_publication_mean_bps": post["mean"] * BPS,
            "n_in_sample": ins["size"],
            "n_post_publication": post["size"],
        }
    )
    out = out.dropna()
    out = out[(out["n_in_sample"] >= min_obs) & (out["n_post_publication"] >= min_obs)].copy()
    out["decay_bps"] = out["in_sample_mean_bps"] - out["post_publication_mean_bps"]
    out.index.name = SIGNAL
    return out


def pass_dummy_regression(
    decay_bps: pd.Series, spread_bps: pd.Series, passed: pd.Series, spec: RegisteredSpec
) -> list[dict[str, float | str]]:
    """Secondary H4: decay on spread plus a pass/fail validation dummy (HC3, one-sided spread)."""
    df = pd.concat({"decay": decay_bps, "spread": spread_bps, "passed": passed}, axis=1).dropna()
    if len(df) < 4:
        raise StatsInputError("need at least 4 anomalies for the control regression")
    x = sm.add_constant(df[["spread", "passed"]].astype(float))
    fit = sm.OLS(df["decay"], x).fit(cov_type=spec.h4_cov_type)
    rows: list[dict[str, float | str]] = []
    for term in ("spread", "passed"):
        t = float(fit.params[term] / fit.bse[term])
        rows.append(
            {
                "term": term,
                "estimate": float(fit.params[term]),
                "se": float(fit.bse[term]),
                "t": t,
                "p_less": float(sps.t.cdf(t, df=fit.df_resid)),
                "n": float(len(df)),
            }
        )
    return rows


def h4_inputs(
    returns: pd.DataFrame, meta: pd.DataFrame, leg_spreads: pd.DataFrame, spec: RegisteredSpec
) -> pd.DataFrame:
    """One row per H4 signal: decay_bps, spread_bps (in-sample half-spread) and passed (0 or 1)."""
    names = leg_spreads[SIGNAL].tolist()
    missing = [n for n in names if n not in set(meta[SIGNAL]) or n not in set(returns[SIGNAL])]
    if missing:
        raise StatsInputError(f"H4 signals missing from the family or the returns: {missing[:5]}")
    long = to_long(returns, names)
    table = decay_bps_table(long, windows_for(names, meta), spec.decay_min_obs)
    spreads = leg_spreads.set_index(SIGNAL)
    out = pd.DataFrame(
        {
            "decay_bps": table["decay_bps"],
            "spread_bps": spreads[SPREAD_IN_SAMPLE].astype(float) * BPS,
            "passed": (spreads[SPREAD_STATUS] == STATUS_PASS).astype(float),
        }
    ).dropna()
    out.index.name = SIGNAL
    return out


def run_h4(
    returns: pd.DataFrame,
    meta: pd.DataFrame,
    leg_spreads: pd.DataFrame,
    spec: RegisteredSpec,
) -> pd.DataFrame:
    """H4 on all rebuilt signals: primary (spread only) and secondary (with a pass dummy)."""
    data = h4_inputs(returns, meta, leg_spreads, spec)
    spread_bps = data["spread_bps"]
    use = data.index
    prim = pipeline.cost_decay_regression(data.loc[use, "decay_bps"], spread_bps.loc[use], spec)
    rows: list[dict[str, object]] = [
        {
            "model": "primary",
            "term": "spread",
            "estimate": prim["slope"],
            "se": prim["se"],
            "t": prim["t"],
            "p_less": prim["p_less"],
            "n": prim["n"],
            "cov_type": spec.h4_cov_type,
            "units": "decay in bps a month on in-sample average leg half-spread in bps",
        }
    ]
    for r in pass_dummy_regression(
        data.loc[use, "decay_bps"], spread_bps.loc[use], data.loc[use, "passed"], spec
    ):
        rows.append(
            {
                "model": "secondary_with_pass_dummy",
                **r,
                "cov_type": spec.h4_cov_type,
                "units": "decay in bps a month; spread in bps; passed is 1 if turnover validated",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Placebos
# ---------------------------------------------------------------------------------------------


def run_placebos(
    placebo_returns: pd.DataFrame, placebo_meta: pd.DataFrame, spec: RegisteredSpec
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The H2 test on placebo signals with at least the registered post-publication months.

    Returns (results, summary rows, names left out and why).
    """
    in_file = set(placebo_returns[SIGNAL])
    names = [n for n in placebo_meta[SIGNAL] if n in in_file]
    long = to_long(placebo_returns, names)
    windows = windows_for(names, placebo_meta)
    wide = post_publication_wide(long, windows)
    n_post = wide.notna().sum()
    wide = wide.loc[:, n_post >= spec.min_post_publication_months]
    left_out = [n for n in placebo_meta[SIGNAL] if n not in in_file]
    short = [n for n in names if n not in wide.columns]
    excluded = pd.DataFrame(
        {
            SIGNAL: left_out + short,
            "reason": ["not in the placebo returns file"] * len(left_out)
            + [f"fewer than {spec.min_post_publication_months} post-publication months"]
            * len(short),
            "n_post_publication_months": [0] * len(left_out)
            + [int(n_post.get(n, 0)) for n in short],
        }
    )
    res = evaluate_family(wide, spec)
    counts = family_counts(res)
    counts["n_placebos_in_signaldoc"] = float(len(placebo_meta))
    counts["n_placebos_excluded_short"] = float(len(names) - len(res))
    summary = pd.DataFrame({"item": list(counts), "value": list(counts.values())})
    return res.reset_index(), summary, excluded


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------


def settings_frame(spec: RegisteredSpec) -> pd.DataFrame:
    """The settings used, with a flag for any that differ from REGISTERED."""
    rows = []
    for f in dataclasses.fields(spec):
        used, registered = getattr(spec, f.name), getattr(REGISTERED, f.name)
        rows.append(
            {
                "setting": f.name,
                "value": str(used),
                "registered_value": str(registered),
                "differs_from_registered": used != registered,
            }
        )
    rows.append(
        {
            "setting": "distribution_of_nw_pvalues",
            "value": spec.distribution,
            "registered_value": REGISTERED.distribution,
            "differs_from_registered": spec.distribution != REGISTERED.distribution,
        }
    )
    return pd.DataFrame(rows)


def run(paths: dict[str, Path], n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    """Run everything and write the CSVs. Returns the frames keyed by file stem."""
    spec = REGISTERED
    if n_boot is not None:
        spec = dataclasses.replace(spec, romano_wolf_n_boot=n_boot)
    out_dir = Path(paths["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {"run_settings": settings_frame(spec)}

    family = pd.read_csv(paths["family"])
    h2_meta = family.loc[family[FAMILY_INCLUDED_H2].astype(bool)].reset_index(drop=True)
    h2_names = h2_meta[SIGNAL].tolist()
    returns = load_returns(Path(paths["returns"]))
    log.info("loaded %d return rows, last month %s", len(returns), returns["date"].max())
    long = to_long(returns, h2_names)
    windows = windows_for(h2_names, h2_meta)

    h1_per, out["h1_decay_pooled"], out["h1_dropped"] = run_h1(long, windows, spec)
    out["h1_decay_per_anomaly"] = h1_per
    h2, out["h2_summary"] = run_h2(long, windows, spec)
    out["h2_gross"] = h2

    validation = pd.read_csv(paths["validation"]).set_index(SIGNAL)[VALIDATION_STATUS]
    costs = read_costs(Path(paths["costs"]))
    gross_wide = post_publication_wide(long, windows)
    summaries, excluded, lost_months = [], [], []
    for label, status in (("primary", STATUS_PASS), ("secondary", STATUS_FAIL)):
        names = validation.index[validation == status].tolist()
        res, summ, exc, lost = run_h3_family(gross_wide, costs, names, spec)
        if res is not None:
            out[f"h3_net_{label}"] = res
        summ.insert(0, "family", label)
        summaries.append(summ)
        exc.insert(0, "family", label)
        excluded.append(exc)
        lost.insert(0, "family", label)
        lost_months.append(lost)
    out["h3_dropped_months"] = pd.concat(lost_months, ignore_index=True)
    out["h3_summary"] = pd.concat(summaries, ignore_index=True)
    out["h3_excluded"] = pd.concat(excluded, ignore_index=True)

    leg = pd.read_csv(paths["leg_spreads"])
    out["h4"] = run_h4(returns, family, leg, spec)

    p_ret = load_returns(Path(paths["placebo_returns"]))
    p_meta = read_signaldoc_predictors(paths["signal_doc"], "Placebo")
    out["placebo_h2"], out["placebo_summary"], out["placebo_excluded"] = run_placebos(
        p_ret, p_meta, spec
    )

    for stem, frame in out.items():
        frame.to_csv(out_dir / f"{stem}.csv", index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for key, default in DEFAULT_PATHS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=Path, default=default)
    ap.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="TESTS ONLY: Romano-Wolf replications. Default is the registered 10,000.",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = {k: getattr(args, k) for k in DEFAULT_PATHS}
    frames = run(paths, args.n_boot)
    print(f"wrote {len(frames)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
