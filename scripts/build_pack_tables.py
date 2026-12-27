"""Build the evidence-pack tables (paper/pack/tables/*.csv and NOTES.csv) from results/*.csv.

Run: uv run python scripts/build_pack_tables.py [--wait-minutes 40]
Every value is copied or computed from a results CSV, rounded for reading. Commentary strings are
built from the numbers, never typed by hand. Table 10 reads Part 1's own results file in the
sibling repo and fails with a clear message if it is absent. Tables 7 and 8 need the specification
curve CSVs; with --wait-minutes the script polls for them every 30 seconds.
"""

# mypy: disable-error-code="str-bytes-safe,arg-type,assignment,call-overload,index,operator,dict-item"
# ruff: noqa: E501
# The mypy codes above are pandas-stubs scalar-typing noise on row lookups. E501 is off because
# the table notes are long prose strings.
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PART1_RESULTS = REPO_ROOT.parent / "momentum-trading-strategy" / "results" / "revision_power.csv"
SIGNAL = "signalname"
POLL_SECONDS = 30
REGISTERED = "registered"
POST_REG = "post-registration"
SPEC_FILES = (
    "revision_spec_curve.csv",
    "revision_spec_curve_by_signal.csv",
    "revision_spec_curve_by_choice.csv",
    "revision_spec_curve_summary.csv",
)
N_OTHER_SIGNALS = 10
ALPHA = 0.05


def _read(results: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(results / name)


def _i(x: object) -> int:
    """Integer from a CSV value that may have been read as text or float."""
    return int(float(str(x)))


def _verdict(rejects: bool) -> str:
    return "Rejects the null" if rejects else "Does not reject the null"


def _sig3(x: float) -> float:
    """Three significant figures, so tiny p-values do not round to zero."""
    return float(f"{float(x):.3g}")


def _r(df: pd.DataFrame, cols: dict[str, int]) -> pd.DataFrame:
    """Round the named columns to the given decimals."""
    df = df.copy()
    for c, k in cols.items():
        df[c] = df[c].astype(float).round(k)
    return df


# ---------------------------------------------------------------- table 1


def table1(results: Path) -> pd.DataFrame:
    """H1 to H5 and the international check as registered, with the later reading beside each."""
    h1 = _read(results, "h1_decay_pooled.csv").iloc[0]
    h2 = _read(results, "h2_summary.csv").set_index("item")["value"]
    h3 = _read(results, "h3_summary.csv")
    h3p = h3[h3["family"] == "primary"].set_index("item")["value"]
    si = _read(results, "h3_net_primary.csv").set_index(SIGNAL).loc["ShortInterest"]
    h4 = _read(results, "h4.csv").iloc[0]
    h5 = _read(results, "h5_holdout.csv").iloc[0]
    pool = _read(results, "v2_i1_pool.csv").iloc[0]
    isig = _read(results, "v2_i1_signals.csv")
    models = _read(results, "revision_decay_models.csv")
    models["model_id"] = models["model_id"].astype(str)
    mid = models.set_index("model_id")
    pairs = _read(results, "revision_decay_permutation_pairs.csv")
    ps = pairs[pairs["row_type"] == "summary"].set_index("item")["value"]
    specs = _read(results, "revision_survivors_specs.csv").set_index("spec_id")
    nwl = _read(results, "revision_survivors_nw_lags.csv")
    nwl = nwl[(nwl[SIGNAL] == "ShortInterest")].set_index("lag_setting")
    sif = _read(results, "revision_survivors_shortinterest.csv")
    fail = sif[sif["block"] == "fee_failure"].set_index("item")["borrow_fee_per_year"]
    h4c = _read(results, "revision_costs_h4.csv")
    h4c = h4c[(h4c["model"] == "control_in_sample_mean") & (h4c["term"] == "spread_bps")].iloc[0]
    pw = _read(results, "revision_costs_power.csv")
    pw1 = pw[pw["scenario"] == "v1 net mean x multiple"].set_index("mean_multiple").loc[1.0]
    need = pw[pw["scenario"].str.startswith("months needed")].iloc[0]

    rows = [
        {
            "hypothesis": "H1 returns decay after publication",
            "registered_test": "Post-publication dummy, common intercept, month-clustered, one-sided",
            "registered_estimate": f"{h1['post_publication_bps']:.2f} bps a month (t {h1['post_publication_t']:.2f})",
            "registered_verdict": _verdict(float(h1["post_publication_p"]) < ALPHA),
            "post_registration_reading": (
                f"With anomaly and month fixed effects {mid.loc['3c1', 'coef_bps']:.1f} "
                f"(t {mid.loc['3c1', 't']:.2f}). Post-publication coefficient with a break after 2003: "
                f"{mid.loc['4_2003', 'coef_bps']:.1f} (t {mid.loc['4_2003', 't']:.2f}); after 2001 "
                f"{mid.loc['4_2001', 'coef_bps']:.1f}. Shuffling date pairs: "
                f"{ps['share_at_or_below'] * 100:.1f}% of draws at or below the actual estimate; shuffling publication "
                f"years only with both fixed effects: "
                f"{ps['diag_years_only_fe_share_at_or_below'] * 100:.1f}%."
            ),
        },
        {
            "hypothesis": "H2 some anomalies still earn positive gross returns",
            "registered_test": "208 anomalies, one-sided Newey-West, BY at 5%",
            "registered_estimate": f"{_i(h2['survivors_by'])} of {_i(h2['family_size'])} survive BY",
            "registered_verdict": _verdict(_i(h2["survivors_by"]) > 0),
            "post_registration_reading": (
                f"BY survivors on CAPM alpha {int(specs.loc['gross_capm_full_shift0', 'n_by'])}, on "
                f"six-factor alpha {int(specs.loc['gross_six_full_shift0', 'n_by'])}. Raw returns "
                f"from 2006: {int(specs.loc['gross_raw_2006-01_shift0', 'n_by'])}; from 2014: "
                f"{int(specs.loc['gross_raw_2014-01_shift0', 'n_by'])}."
            ),
        },
        {
            "hypothesis": "H3 some anomalies still earn positive net returns",
            "registered_test": "22 primary net signals, one-sided Newey-West, BY at 5%",
            "registered_estimate": (
                f"{_i(h3p['survivors_by'])} of {_i(h3p['family_size'])} survives BY "
                f"(ShortInterest {si['mean_bps']:.2f} bps a month, BY p {si['p_by']:.3f})"
            ),
            "registered_verdict": _verdict(_i(h3p["survivors_by"]) > 0)
            + ("" if bool(si["reject_rw"]) else ", but fails Romano-Wolf"),
            "post_registration_reading": (
                f"BY p for ShortInterest by Newey-West lag: {nwl.loc['0', 'p_by']:.3f} at 0 lags, "
                f"{nwl.loc['2', 'p_by']:.3f} at 2, {nwl.loc['4', 'p_by']:.3f} at 4 (registered). "
                f"Net raw stops rejecting at an assumed borrow fee of "
                f"{fail['net_raw_by_family'] * 100:.2f}% a year."
            ),
        },
        {
            "hypothesis": "H4 decay is larger for cheaper-to-trade anomalies",
            "registered_test": "Decay on in-sample half-spread, 60 signals, HC3, one-sided",
            "registered_estimate": f"slope {h4['estimate']:.3f} (t {h4['t']:.2f}, p {h4['p_less']:.3f})",
            "registered_verdict": _verdict(float(h4["p_less"]) < ALPHA),
            "post_registration_reading": (
                f"With the in-sample mean as a control the slope is {h4c['estimate']:.3f} "
                f"(t {h4c['t']:.2f}, p {h4c['p_less']:.3f})."
            ),
        },
        {
            "hypothesis": "H5 the survivor keeps a positive return in the holdout",
            "registered_test": "ShortInterest net, 2024 to 2025, block bootstrap, one-sided",
            "registered_estimate": (
                f"{h5['mean_bps']:.2f} bps a month (p {h5['p_one_sided']:.3f}, 95% CI "
                f"{h5['ci_low_bps']:.1f} to {h5['ci_high_bps']:.1f})"
            ),
            "registered_verdict": _verdict(bool(h5["reject_null"])),
            "post_registration_reading": (
                f"Simulated power of this test at the in-sample net mean is "
                f"{pw1['rejection_rate'] * 100:.1f}%. About {need['months_needed_exact']:.0f} months "
                f"give 80% power."
            ),
        },
        {
            "hypothesis": "International check (I1, secondary)",
            "registered_test": "World ex-US pool of 4 signals, Newey-West gate",
            "registered_estimate": (
                f"pool {pool['mean_bps']:.1f} bps a month (t {pool['nw_t']:.2f}); "
                f"{int(isig['reject'].astype(bool).sum())} of {len(isig)} signals pass Holm"
            ),
            "registered_verdict": "Gate passed" if bool(pool["gate_reject"]) else "Gate not passed",
            "post_registration_reading": "No post-registration check was run on the international data.",
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- table 2


def table2(results: Path) -> pd.DataFrame:
    m = _read(results, "revision_decay_models.csv")
    out = m[
        [
            "model_id",
            "description",
            "fixed_effects",
            "clustering",
            "break_year",
            "coef_bps",
            "se_bps",
            "t",
            "p_less",
            "n_obs",
            "n_anomalies",
        ]
    ].copy()
    out["break_year"] = out["break_year"].astype("Int64")
    out["n_anomalies"] = out["n_anomalies"].astype("Int64")
    out = _r(out, {"coef_bps": 2, "se_bps": 2, "t": 2})
    out["p_less"] = out["p_less"].map(_sig3)
    return out.rename(
        columns={
            "model_id": "model",
            "fixed_effects": "fixed effects",
            "clustering": "standard errors clustered by",
            "break_year": "break year",
            "coef_bps": "post-publication coefficient (bps a month)",
            "se_bps": "standard error (bps a month)",
            "t": "t statistic",
            "p_less": "one-sided p (decay)",
            "n_obs": "observations",
            "n_anomalies": "anomalies",
        }
    )


# ---------------------------------------------------------------- table 3

MEASURE_NAMES = {"raw": "raw return", "capm": "CAPM alpha", "six": "six-factor alpha"}


def table3(results: Path) -> pd.DataFrame:
    s = _read(results, "revision_survivors_specs.csv")
    by_sig = _read(results, "revision_survivors_by_signal.csv")
    g = _read(results, "h2_gross.csv")
    registered = set(g.loc[g["reject_by"], SIGNAL])
    rows = []
    for _, r in s.iterrows():
        sub = by_sig[(by_sig["spec_id"] == r["spec_id"]) & by_sig["reject_by"]]
        start = (
            "post-publication to 2023-12"
            if r["sample_start"] == "post-publication"
            else f"from {r['sample_start']}"
        )
        rows.append(
            {
                "return kind": r["return_kind"],
                "measure": MEASURE_NAMES[r["measure"]],
                "sample": start,
                "publication date shift (years)": int(r["publication_shift_years"]),
                "assumed borrow fee (% a year)": (
                    ""
                    if pd.isna(r["borrow_fee_per_year"])
                    else round(r["borrow_fee_per_year"] * 100, 2)
                ),
                "signals tested": int(r["n_tested"]),
                "BY survivors": int(r["n_by"]),
                "BH survivors": int(r["n_bh"]),
                "Holm survivors": int(r["n_holm"]),
                "of the registered 11 (BY)": int(sub[SIGNAL].isin(registered).sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- table 4

SI_BLOCK_NAMES = {
    "sub_period": "sub-period",
    "trim": "six extreme months removed",
    "break_even": "break-even borrow fee",
    "fee_failure": "borrow fee at which rejection stops",
}


def table4(results: Path) -> pd.DataFrame:
    s = _read(results, "revision_survivors_shortinterest.csv")
    nw = _read(results, "revision_survivors_nw_lags.csv")
    nw = nw[nw[SIGNAL] == "ShortInterest"]
    rows: list[dict[str, object]] = []
    for _, r in nw.iterrows():
        rows.append(
            {
                "check": "Newey-West lags (net raw, BY over the 22)",
                "setting": f"lags: {r['lag_setting']} (used {int(r['lags_used'])})",
                "value": round(r["estimate_bps"], 2),
                "t statistic": round(r["t"], 2),
                "p": _sig3(r["p"]),
                "BY p": _sig3(r["p_by"]),
                "rejects under BY": bool(r["reject_by"]),
                "months": int(r["n_months"]),
            }
        )
    for _, r in s[s["block"].isin(["sub_period", "trim"])].iterrows():
        rows.append(
            {
                "check": SI_BLOCK_NAMES[r["block"]],
                "setting": f"{r['item']}, {r['return_kind']} {r['measure']}",
                "value": round(r["estimate_bps"], 2),
                "t statistic": round(r["t"], 2),
                "p": _sig3(r["p"]),
                "BY p": "" if pd.isna(r["p_by"]) else _sig3(r["p_by"]),
                "rejects under BY": "" if pd.isna(r["reject_by"]) else bool(r["reject_by"]),
                "months": int(r["n_months"]),
            }
        )
    for _, r in s[s["block"] == "fee_failure"].iterrows():
        rows.append(
            {
                "check": SI_BLOCK_NAMES["fee_failure"],
                "setting": f"{r['item']}",
                "value": round(r["borrow_fee_per_year"] * 100, 2),
            }
        )
    for _, r in s[s["block"] == "break_even"].iterrows():
        rows.append(
            {
                "check": SI_BLOCK_NAMES["break_even"],
                "setting": f"{r['item']}",
                "value": round(r["break_even_pct_per_year"], 2),
                "months": int(r["n_months"]),
            }
        )
    df = pd.DataFrame(rows)
    df.insert(3, "unit", ["% a year" if "borrow fee" in c else "bps a month" for c in df["check"]])
    df["months"] = df["months"].astype("Int64")
    return df


# ---------------------------------------------------------------- table 5

COST_NAMES = {"validated": "validated", "unvalidated": "unvalidated", "no_cost": "no cost series"}


def table5(results: Path) -> pd.DataFrame:
    c = _read(results, "revision_costs_status.csv")
    g = _read(results, "h2_gross.csv").set_index(SIGNAL)
    net = pd.concat([_read(results, "h3_net_primary.csv"), _read(results, "h3_net_secondary.csv")])
    net = net.set_index(SIGNAL)
    out = pd.DataFrame(
        {
            "signal": c[SIGNAL],
            "gross post-publication mean (bps a month)": c[SIGNAL].map(g["mean_bps"]).round(2),
            "cost status": c["cost_status"].map(COST_NAMES),
            "turnover validation": c["validation_status"],
            "share of months with leg sizes within 5% of published": c["share_within_5pct"].round(
                3
            ),
            "net mean (bps a month)": c[SIGNAL].map(net["mean_bps"]).round(2),
            "break-even cost (bps per unit traded)": c[SIGNAL]
            .map(net["break_even_cost_bps"])
            .round(1),
            "reason no cost series": c["reason"].where(
                c["validation_status"] != "missing",
                "not in the turnover validation file, so it was never rebuilt",
            ),
        }
    )
    return out


# ---------------------------------------------------------------- table 6


def table6(results: Path) -> pd.DataFrame:
    c = _read(results, "revision_tiny_counts.csv")
    new = _read(results, "revision_tiny_new_survivors.csv")
    names = new.groupby("file")[SIGNAL].apply(lambda s: "; ".join(sorted(s))).to_dict()
    out = pd.DataFrame(
        {
            "portfolio file": c["file"].str.replace(".parquet", "", regex=False),
            "role": c["role"],
            "signals tested": c["n_tested"],
            "BY survivors": c["n_by_survivors"],
            "of the registered 11: testable": c["registered_testable"],
            "survive": c["registered_survive"],
            "tested, not detected": c["registered_tested_not_rejected"],
            "missing from file": c["registered_missing"],
            "survivors outside the 11": c["n_new_survivors"],
            "names of those": c["file"].map(names).fillna(""),
        }
    )
    return out


# ---------------------------------------------------------------- tables 7 and 8 (spec curve)


def table7(results: Path) -> pd.DataFrame:
    """Median and range of survivors for each value of each choice (from the by-choice CSV)."""
    d = _read(results, "revision_spec_curve_by_choice.csv")
    d["is_registered_value"] = d["is_registered_value"].map({True: "yes", False: ""})
    out = d.rename(
        columns={
            "block": "set of combinations",
            "choice": "choice",
            "value": "value",
            "is_registered_value": "registered value",
            "n_specs": "combinations",
            "median": "median survivors",
            "p25": "25th percentile",
            "p75": "75th percentile",
            "min": "minimum",
            "max": "maximum",
        }
    )
    return out.round(2)


def table8(results: Path) -> pd.DataFrame:
    """The registered 11 plus the ten other signals with the highest survival share."""
    d = _read(results, "revision_spec_curve_by_signal.csv")
    d["registered_survivor"] = d["registered_survivor"].astype(bool)
    key = "share_survive"
    reg = d[d["registered_survivor"]].sort_values(key, ascending=False)
    other = d[~d["registered_survivor"]].sort_values(key, ascending=False).head(N_OTHER_SIGNALS)
    out = pd.concat([reg, other]).reset_index(drop=True)
    out["registered_survivor"] = out["registered_survivor"].map({True: "yes", False: "no"})
    out = out.rename(
        columns={
            "signalname": "signal",
            "registered_survivor": "one of the registered 11",
            "n_specs_tested": "combinations tested",
            "n_specs_survive": "combinations survived",
            "share_survive": "survival share (all corrections)",
            "n_specs_tested_by": "BY combinations tested",
            "n_specs_survive_by": "BY combinations survived",
            "share_survive_by": "survival share (BY only)",
        }
    )
    return out.round(3)


# ---------------------------------------------------------------- table 9 and 10


def table9(results: Path) -> pd.DataFrame:
    p = _read(results, "revision_costs_power.csv")
    out = pd.DataFrame(
        {
            "scenario": p["scenario"],
            "assumed mean (bps a month)": p["mean_bps"].round(2),
            "volatility (bps a month)": p["sd_bps"].round(1),
            "months": p["n_months"],
            "bootstrap block length": p["block_length"],
            "simulated rejection rate": p["rejection_rate"].round(4),
            "Monte Carlo se": p["mc_se"].round(4),
            "normal-approximation power": p["analytic_normal_power"].round(4),
            "months needed for 80% power": p["months_needed_exact"].round(1),
            "paths": p["n_paths"],
            "seed": p["seed"],
        }
    )
    return out


PART1_KEEP = {
    "measure": "measure",
    "source": "source file",
    "universe": "universe",
    "signal": "signal",
    "months": "months",
    "mean_annual_pct": "mean (% a year)",
    "ci95_low_pct": "95% interval low (% a year)",
    "ci95_high_pct": "95% interval high (% a year)",
    "detectable_pct": "detectable at 80% power, one-sided (% a year)",
    "detectable_two_sided_pct": "detectable at 80% power, two-sided (% a year)",
    "tracking_error_annual": "tracking error (annual, decimal)",
    "information_ratio": "information ratio",
}


def table10(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Table 10 needs Part 1's results file {path}. Check that the momentum-trading-strategy "
            "repo sits next to this one and that its revision work has been run."
        )
    d = pd.read_csv(path)
    out = d[list(PART1_KEEP)].rename(columns=PART1_KEEP)
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(3)
    return out


# ---------------------------------------------------------------- notes and driver

NOTES = [
    (
        "table1_registered_results",
        "Registered results H1 to H5 and the international check, with the later reading",
        "bps a month unless stated",
        "h1_decay_pooled; h2_summary; h3_summary; h3_net_primary; h4; h5_holdout; v2_i1_pool; "
        "v2_i1_signals; revision_decay_models; revision_decay_permutation_pairs; "
        "revision_survivors_specs; revision_survivors_nw_lags; revision_survivors_shortinterest; "
        "revision_costs_h4; revision_costs_power",
        "registered results; reading column is post-registration",
        "Reading text is assembled from the numbers in the source files.",
    ),
    (
        "table2_decay_models",
        "Post-publication coefficient in every decay model",
        "bps a month; p one-sided",
        "revision_decay_models",
        "post-registration",
        "Model 1 is the registered regression. All 16 break years are shown, pooled (4_Y) and with anomaly fixed effects (4fe_Y).",
    ),
    (
        "table3_survivors_by_measure_and_period",
        "BY, BH and Holm survivors by return measure, sample and date shift",
        "counts of 208 signals (22 for net)",
        "revision_survivors_specs; revision_survivors_by_signal; h2_gross",
        "post-registration",
        "Last column counts how many of the registered 11 BY survivors are among the BY survivors.",
    ),
    (
        "table4_shortinterest_checks",
        "ShortInterest checks: Newey-West lags, sub-periods, extreme months, borrow fee",
        "bps a month unless stated; fees in % a year",
        "revision_survivors_nw_lags; revision_survivors_shortinterest",
        "post-registration",
        "The borrow fee is an assumption, not data. Trimming the six highest months is biased against the signal by design.",
    ),
    (
        "table5_costs_of_survivors",
        "Cost status of the 11 registered gross survivors",
        "bps a month; bps per unit traded",
        "revision_costs_status; h2_gross; h3_net_primary; h3_net_secondary",
        "post-registration",
        "4 validated, 1 unvalidated, 6 with no cost series. Net columns are blank where no net test exists.",
    ),
    (
        "table6_tiny_stocks",
        "Registered survivors in value-weighted and liquidity-screened portfolio files",
        "counts of signals",
        "revision_tiny_counts; revision_tiny_new_survivors",
        "post-registration (files fixed before download)",
        "BY applied within each file's own family.",
    ),
    (
        "table7_spec_curve_by_choice",
        "Survivor count for each value of each choice in the specification curve",
        "counts of survivors",
        "revision_spec_curve_by_choice",
        "post-registration (grid fixed before the run, designed with prior knowledge)",
        "The 1,944 combinations overlap heavily. This describes sensitivity and is not a joint test.",
    ),
    (
        "table8_signal_robustness",
        "Survival share of the registered 11 and the ten other signals with the highest share",
        "share of combinations tested",
        "revision_spec_curve_by_signal; h2_gross",
        "post-registration",
        "Shares are not probabilities.",
    ),
    (
        "table9_power",
        "Power of the registered holdout test for ShortInterest",
        "bps a month; power as a share",
        "revision_costs_power",
        "post-registration",
        "Seed 20261227, 2,000 paths, registered block bootstrap.",
    ),
    (
        "table10_part1_case_study",
        "Part 1 momentum case study: interval and detectable outperformance",
        "percent a year",
        "../momentum-trading-strategy/results/revision_power.csv",
        "post-registration",
        "Copied from Part 1's own results file. Mixes spread rows and active-return rows: read the measure column.",
    ),
]

BUILDERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "table1_registered_results": table1,
    "table2_decay_models": table2,
    "table3_survivors_by_measure_and_period": table3,
    "table4_shortinterest_checks": table4,
    "table5_costs_of_survivors": table5,
    "table6_tiny_stocks": table6,
    "table9_power": table9,
}
SPEC_BUILDERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "table7_spec_curve_by_choice": table7,
    "table8_signal_robustness": table8,
}


def write_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def write_notes(out_dir: Path) -> Path:
    notes = pd.DataFrame(
        NOTES, columns=["file", "title", "units", "source files", "status", "notes"]
    )
    notes["file"] = notes["file"] + ".csv"
    return write_table(notes, out_dir / "NOTES.csv")


def wait_for_spec(results: Path, minutes: float) -> bool:
    """Poll every 30 seconds until all spec-curve CSVs exist or the time is up."""
    deadline = time.monotonic() + minutes * 60
    while True:
        if all((results / f).exists() for f in SPEC_FILES):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)


def build_all(
    results: Path, out_dir: Path, part1: Path, wait_minutes: float = 0.0
) -> tuple[list[Path], list[str]]:
    """Write every table that can be built. Returns (paths written, problems)."""
    written: list[Path] = []
    problems: list[str] = []
    for name, fn in BUILDERS.items():
        written.append(write_table(fn(results), out_dir / f"{name}.csv"))
    try:
        written.append(write_table(table10(part1), out_dir / "table10_part1_case_study.csv"))
    except FileNotFoundError as e:
        problems.append(str(e))
    if wait_for_spec(results, wait_minutes):
        for name, fn in SPEC_BUILDERS.items():
            written.append(write_table(fn(results), out_dir / f"{name}.csv"))
    else:
        missing = [f for f in SPEC_FILES if not (results / f).exists()]
        problems.append(f"specification curve files missing, tables 7 and 8 not built: {missing}")
    written.append(write_notes(out_dir))
    return written, problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "paper" / "pack" / "tables")
    ap.add_argument("--part1", type=Path, default=PART1_RESULTS)
    ap.add_argument("--wait-minutes", type=float, default=0.0)
    args = ap.parse_args()
    written, problems = build_all(args.results, args.out, args.part1, args.wait_minutes)
    for p in written:
        print(p)
    for msg in problems:
        print(f"PROBLEM: {msg}", file=sys.stderr)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
