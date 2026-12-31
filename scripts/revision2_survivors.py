"""Revision round 2, section 6 (B1 to B6) and the reference check. Post-registration.

Run: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
     uv run --no-sync python scripts/revision2_survivors.py

Most tables are read from results/*.csv that earlier runs wrote, and each output names its
source file in a source_file column. Only B4 reads returns, through csa.revision.panel, which
cuts every month after 2023-12 on read. The holdout, logs/, the JKP file and
data/raw/Predictors.parquet are never opened.

Outputs (results/, each labelled post-registration):
  revision2_survivors_gross_net.csv        B1, the 11 gross survivors
  revision2_survivors_net22.csv            B1, the 22 predictors with a net estimate
  revision2_survivors_shortinterest.csv    B2, ShortInterest p-values by lag and trimming
  revision2_survivors_grid.csv             B3, specification grid and zero-survivor counts
  revision2_survivors_weighting.csv        B4, paired differences with the original portfolio
  revision2_survivors_reporting.csv        B5, Romano-Wolf, EarningsSurprise, dCPVolSpread,
                                           DSR, H4 and detectable effects
  revision2_survivors_cost_checks.csv      B6, what the cost checks compare
  revision2_survivors_reference_check.csv  every number quoted in section 6 of the plan
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from csa.data.config import REPO_ROOT
from csa.errors import StatsInputError
from csa.registered import REGISTERED
from csa.revision.panel import (
    RETURNS_PATH,
    load_family,
    load_long,
    post_publication_wide,
    windows_for,
)
from csa.revision.survivors2 import (
    one_sided_mde_bps,
    read_result,
    spec_grid,
    two_sided_mde_bps,
    weighting_table,
    zero_by_start,
)

log = logging.getLogger("revision2_survivors")
RES = REPO_ROOT / "results"
RAW = REPO_ROOT / "data" / "raw"
LABEL = "post-registration"
SIGNAL = "signalname"
SI = "ShortInterest"
Q = REGISTERED.fdr_q
HOLDOUT_MONTHS = 24
RW_REGISTERED_SEED = 20261225

# Source files, all in results/ unless the name says otherwise.
H2_GROSS = "h2_gross.csv"
H2_SUMMARY = "h2_summary.csv"
H3_NET = "h3_net_primary.csv"
H3_SUMMARY = "h3_summary.csv"
NET_RAW = "revision_survivors_net.csv"
SPECS = "revision_survivors_specs.csv"
NW_LAGS = "revision_survivors_nw_lags.csv"
SHORT_INT = "revision_survivors_shortinterest.csv"
SPEC_CURVE = "revision_spec_curve.csv"
RW_SEEDS = "exploratory_rw_seeds.csv"
RW_SEEDS_SUM = "exploratory_rw_seeds_survivors.csv"
DSR_TOP5 = "exploratory_dsr_top5.csv"
H4 = "h4.csv"
COSTS_H4 = "revision_costs_h4.csv"
COSTS_POWER = "revision_costs_power.csv"
COSTS_STATUS = "revision_costs_status.csv"
TURNOVER_VAL = "turnover_validation.csv"
TURNOVER_VAL_SUM = "turnover_validation_summary.csv"
MEMBERSHIP = "revision_costs_membership.csv"
MEMBERSHIP_SUM = "revision_costs_membership_summary.csv"
TINY_GROSS = "revision_tiny_gross.csv"

# The five alternative files and what changes in each. The screen files change the universe,
# so they are not called weighting effects.
ALT_KIND: dict[str, str] = {
    "PredictorAltPorts_DecilesVW.parquet": "weighting (value-weighted deciles)",
    "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet": "universe (size screen)",
    "PredictorAltPorts_LiqScreen_Price_gt_5.parquet": "universe (price screen)",
    "PredictorAltPorts_LiqScreen_NYSEonly.parquet": "universe (NYSE-only screen)",
    "PredictorAltPorts_LiqScreen_VWforce.parquet": (
        "value-weighted on the screened universe [NEEDS VERIFICATION of construction]"
    ),
}


def _write(frame: pd.DataFrame, name: str) -> Path:
    """Write one results table and check that it carries the label and source columns."""
    for col in ("label", "source_file"):
        if col not in frame.columns:
            raise StatsInputError(f"{name} is missing the {col} column")
    path = RES / name
    frame.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path.name, len(frame))
    return path


def _stamp(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add the label column, and fill source_file where a row does not name its own source.

    Rows that already name their source (for example one alternative file in B4) keep it.
    """
    out = frame.copy()
    out.insert(0, "label", LABEL)
    if "source_file" in out.columns:
        out["source_file"] = out["source_file"].fillna(source)
    else:
        out["source_file"] = source
    return out


def gross_names(specs: pd.DataFrame, h2: pd.DataFrame) -> list[str]:
    """The gross survivors, checked to agree between the specification file and the H2 file."""
    row = specs.loc[specs["spec_id"] == "gross_raw_full_shift0"]
    if row.empty:
        raise StatsInputError("gross_raw_full_shift0 is not in the specification file")
    from_specs = sorted(str(row["survivors"].iloc[0]).split(";"))
    from_h2 = sorted(h2.loc[h2["survives"].astype(bool), SIGNAL].astype(str))
    if from_specs != from_h2:
        raise StatsInputError(f"gross survivors disagree: {from_specs} vs {from_h2}")
    return from_h2


def net_tables(
    h3: pd.DataFrame,
    net_raw: pd.DataFrame,
    tval: pd.DataFrame,
    gross: list[str],
) -> pd.DataFrame:
    """The 22 predictors with a net estimate: net mean, same-month gross, cost and turnover.

    Cost in bps a month is the gross mean on the same months minus the net mean. h3 must
    cover the same months as the net-raw rows; the check columns say so for each predictor.
    """
    raw = net_raw.loc[net_raw["spec_id"] == "net_raw_full_shift0"].set_index(SIGNAL)
    h3i = h3.set_index(SIGNAL)
    tv = tval.set_index(SIGNAL)
    names = h3i.index
    out = pd.DataFrame({"signalname": names})
    out["net_mean_bps"] = h3i["mean_bps"].to_numpy()
    out["gross_mean_bps_same_months"] = raw.loc[names, "gross_mean_bps_same_months"].to_numpy()
    out["cost_bps_a_month"] = out["gross_mean_bps_same_months"] - out["net_mean_bps"]
    out["gross_mean_bps_h3"] = h3i["gross_mean_bps"].to_numpy()
    out["same_months_check_gross"] = np.isclose(
        out["gross_mean_bps_h3"], out["gross_mean_bps_same_months"], atol=1e-6
    )
    out["n_months_h3"] = h3i["n_months"].to_numpy().astype(int)
    out["n_months_net_raw"] = raw.loc[names, "n_months"].to_numpy().astype(int)
    out["same_months_check_count"] = out["n_months_h3"] == out["n_months_net_raw"]
    out["first_month"] = h3i["first_month"].to_numpy()
    out["last_month"] = h3i["last_month"].to_numpy()
    out["mean_turnover"] = h3i["mean_turnover"].to_numpy()
    out["break_even_cost_bps"] = h3i["break_even_cost_bps"].to_numpy()
    out["net_p_by"] = raw.loc[names, "p_by"].to_numpy()
    out["net_reject_by"] = raw.loc[names, "reject_by"].astype(bool).to_numpy()
    out["net_family"] = "22 net predictors, raw mean, one-sided Newey-West, BY at 5%"
    # revision_costs_status.csv only covers the gross survivors, so the 22 are checked against
    # the pass rows of turnover_validation.csv, which is what defines the net set.
    out["validation_status"] = tv.loc[names, "status"].to_numpy()
    if not bool((out["validation_status"] == "pass").all()):
        raise StatsInputError("a net predictor is not a validation pass in turnover_validation.csv")
    pass_set = set(tv.index[tv["status"] == "pass"].astype(str))
    if pass_set != set(names.astype(str)):
        raise StatsInputError(
            "the pass set in turnover_validation.csv differs from the 22 net predictors"
        )
    out["share_within_5pct_turnover_validation"] = tv.loc[names, "share_within_5pct"].to_numpy()
    out["gross_survivor"] = out["signalname"].isin(gross)
    return out.sort_values(SIGNAL).reset_index(drop=True)


def _blank_reason(name: str, st: pd.DataFrame, tv: pd.DataFrame) -> str:
    """Why a gross survivor has no net result, from the status and validation files."""
    if name not in st.index:
        return "not in revision_costs_status.csv"
    row = st.loc[name]
    parts = [f"cost status {row['cost_status']}", f"validation {row['validation_status']}"]
    reason = row.get("reason")
    if isinstance(reason, str) and reason:
        parts.append(reason)
    if name not in tv.index:
        parts.append("not in turnover_validation.csv (no reason recorded) [NEEDS VERIFICATION]")
    return "; ".join(parts)


def gross_net_table(
    h2: pd.DataFrame,
    net22: pd.DataFrame,
    status: pd.DataFrame,
    tval: pd.DataFrame,
    gross: list[str],
) -> pd.DataFrame:
    """B1: the 11 gross survivors with gross mean, net mean, turnover, cost and net result."""
    st = status.set_index(SIGNAL)
    tv = tval.set_index(SIGNAL)
    n22 = net22.set_index("signalname")
    g = h2.set_index(SIGNAL)
    rows = []
    for name in gross:
        has = name in n22.index
        row: dict[str, Any] = {
            "signalname": name,
            "gross_mean_bps": float(cast(float, g.loc[name, "mean_bps"])),
            "gross_n_months": int(cast(int, g.loc[name, "n_months"])),
            "gross_first_month": g.loc[name, "first_month"],
            "gross_last_month": g.loc[name, "last_month"],
            "has_net_estimate": has,
        }
        if has:
            row.update(
                {
                    "gross_mean_bps_same_months": n22.loc[name, "gross_mean_bps_same_months"],
                    "net_mean_bps": n22.loc[name, "net_mean_bps"],
                    "cost_bps_a_month": n22.loc[name, "cost_bps_a_month"],
                    "mean_turnover": n22.loc[name, "mean_turnover"],
                    "net_p_by": n22.loc[name, "net_p_by"],
                    "net_result": (
                        "net survivor (BY)"
                        if n22.loc[name, "net_reject_by"]
                        else "not a net survivor (BY)"
                    ),
                    "blank_reason": "",
                }
            )
        else:
            row["blank_reason"] = _blank_reason(name, st, tv)
        rows.append(row)
    return pd.DataFrame(rows)


def shortinterest_table(nw: pd.DataFrame, si: pd.DataFrame) -> pd.DataFrame:
    """B2: ShortInterest BY p-values at each Newey-West lag, the registered rule and trimming."""
    rows: list[dict[str, Any]] = []
    for setting in ("0", "2", "4", "8", "12", "18", "registered"):
        fam = nw.loc[nw["lag_setting"].astype(str) == setting]
        sub = fam.loc[fam[SIGNAL] == SI].iloc[0]
        rows.append(
            {
                "block": "lag",
                "item": "registered rule" if setting == "registered" else f"lag {setting}",
                "lags_used": int(sub["lags_used"]),
                "estimate_bps": float(sub["estimate_bps"]),
                "se_bps": float(sub["se_bps"]),
                "t": float(sub["t"]),
                "p_one_sided": float(sub["p"]),
                "p_by": float(sub["p_by"]),
                "reject_by": bool(sub["reject_by"]),
                "family_size": int(fam.shape[0]),
                "family": "22 net predictors, raw mean, BY at 5% over the 22 at this lag",
            }
        )
    trim = si.loc[si["block"] == "trim"]
    for item in ("drop_top6", "drop_bottom6"):
        for measure in ("raw", "capm"):
            sub = trim.loc[(trim["item"] == item) & (trim["measure"] == measure)].iloc[0]
            rows.append(
                {
                    "block": "trim" if item == "drop_top6" else "trim_mirror",
                    "item": f"{item} {measure}",
                    "lags_used": np.nan,
                    "estimate_bps": float(sub["estimate_bps"]),
                    "se_bps": float(sub["se_bps"]),
                    "t": np.nan,
                    "p_one_sided": float(sub["p"]),
                    "p_by": float(sub["p_by"]),
                    "reject_by": bool(sub["p_by"] < Q),
                    "family_size": 22,
                    "family": "22 net predictors with only ShortInterest trimmed, BY at 5%",
                }
            )
    return pd.DataFrame(rows)


def grid_table(spec: pd.DataFrame) -> pd.DataFrame:
    """B3: grid of survivor counts by measure and correction, then zero-survivor counts."""
    grid = spec_grid(spec)
    grid["block"] = "grid"
    grid["note"] = np.where(
        grid["correction"] == "pooled",
        "pools BY, BH and Holm (all three corrections)",
        "one correction",
    )
    zero = zero_by_start(spec)
    zero["block"] = "zero_by_start"
    zero["note"] = np.where(
        zero["correction"] == "pooled",
        "zero survivors, pooling BY, BH and Holm",
        "zero survivors, one correction",
    )
    return pd.concat([grid, zero], ignore_index=True)


def own_month_checks(
    orig: pd.DataFrame,
    alts: dict[str, pd.DataFrame],
    h2: pd.DataFrame,
    tiny: pd.DataFrame,
    gross: list[str],
) -> pd.DataFrame:
    """Own-month means against the earlier tables, to show the same months are being used."""
    h2i = h2.set_index(SIGNAL)
    rows: list[dict[str, Any]] = []
    for name in gross:
        own = orig[name].dropna()
        rows.append(
            _own_row(
                "PredictorPortsFull.parquet",
                name,
                own,
                float(cast(float, h2i.loc[name, "mean_bps"])),
                H2_GROSS,
            )
        )
        for file, alt in alts.items():
            if name not in alt.columns:
                continue
            ref = tiny.loc[(tiny["file"] == file) & (tiny[SIGNAL] == name), "estimate_bps"]
            earlier = float(ref.iloc[0]) if len(ref) else np.nan
            rows.append(_own_row(file, name, alt[name].dropna(), earlier, TINY_GROSS))
    return pd.DataFrame(rows)


def _own_row(file: str, name: str, own: pd.Series, earlier: float, source: str) -> dict[str, Any]:
    """One own-month check row: the mean on the series own months and the earlier mean."""
    mean = float(own.mean() * 1e4)
    diff = abs(mean - earlier)
    return {
        "block": "own_month_check",
        "file": file,
        "signalname": name,
        "own_n_months": int(own.size),
        "own_mean_bps": mean,
        "earlier_mean_bps": earlier,
        "abs_diff_bps": diff,
        "reproduces": bool(diff < 1e-4),
        "earlier_source": source,
    }


def file_sentence(table: pd.DataFrame, file: str) -> str:
    """One sentence per file, written from its numbers. A non-rejection is not equality."""
    sub = table.loc[(table["block"] == "signal") & (table["file"] == file)]
    tested = sub.loc[sub["status"] == "tested"]
    rejected = tested.loc[tested["p_by_m11"] < Q, SIGNAL].tolist()
    missing = sub.loc[sub["status"] != "tested", SIGNAL].tolist()
    head = f"{file} ({ALT_KIND[file]}): {len(tested)} of {len(sub)} gross survivors tested"
    rej = f"BY over all eleven rejects for {', '.join(rejected) if rejected else 'none'}"
    miss = f"not tested: {', '.join(missing) if missing else 'none'}"
    tail = (
        "A difference that is not rejected is not evidence that the two portfolios "
        "have the same mean."
    )
    return f"{head}; {rej}; {miss}. {tail}"


def weighting_outputs(names: list[str], h2: pd.DataFrame, tiny: pd.DataFrame) -> pd.DataFrame:
    """B4: load returns through the loader, test each alternative against the original."""
    family = load_family()
    windows = windows_for(names, family)
    orig = post_publication_wide(load_long(names, path=RETURNS_PATH), windows)
    alts: dict[str, pd.DataFrame] = {}
    sources: dict[str, str] = {}
    for file in ALT_KIND:
        alts[file] = post_publication_wide(load_long(names, path=RAW / file), windows)
        sources[file] = f"{file} (data/raw); {RETURNS_PATH.name}"
    checks = own_month_checks(orig, alts, h2, tiny, names)
    table = weighting_table(orig, alts, names, source_by_file=sources)
    table.insert(0, "block", "signal")
    table["file_kind"] = table["file"].map(ALT_KIND)
    table["sign_convention"] = "original minus alternative; positive means the original earns more"
    sentences = []
    for file in ALT_KIND:
        sentences.append(
            {
                "block": "file_summary",
                "file": file,
                "item": file,
                "note": file_sentence(table, file),
                "source_file": f"{file} (data/raw)",
            }
        )
    return pd.concat([table, pd.DataFrame(sentences), checks], ignore_index=True)


def reporting_table(
    h2_sum: pd.DataFrame,
    rw_sum: pd.DataFrame,
    rw: pd.DataFrame,
    h2: pd.DataFrame,
    dsr_top5: pd.DataFrame,
    h4: pd.DataFrame,
    costs_h4: pd.DataFrame,
    power: pd.DataFrame,
    nw: pd.DataFrame,
) -> pd.DataFrame:
    """B5: Romano-Wolf by seed, EarningsSurprise, dCPVolSpread, DSR, H4 p-values and power."""
    recs: list[dict[str, Any]] = []

    def add(
        item: str, value: object, unit: str, source: str, note: str, convention: str = ""
    ) -> None:
        recs.append(
            {
                "item": item,
                "value": value,
                "unit": unit,
                "convention": convention,
                "note": note,
                "source_file": source,
            }
        )

    h2v = h2_sum.set_index("item")["value"]
    reg = rw_sum.loc[(rw_sum["family"] == "h2") & (rw_sum["seed_role"] == "registered")]
    alt = rw_sum.loc[(rw_sum["family"] == "h2") & (rw_sum["seed_role"] == "alternative")]
    add(
        "romano_wolf_h2_registered_seed",
        int(reg["n_rw_survivors"].iloc[0]),
        "count of 208",
        RW_SEEDS_SUM,
        f"seed {RW_REGISTERED_SEED}; {H2_SUMMARY} gives {int(float(h2v['survivors_romano_wolf']))}",
        "one-sided signed max-t stepdown, block bootstrap",
    )
    for _, r in alt.iterrows():
        add(
            f"romano_wolf_h2_alt_seed_{int(r['seed'])}",
            int(r["n_rw_survivors"]),
            "count of 208",
            RW_SEEDS_SUM,
            "exploratory alternative seed, not the registered one",
        )
    counts = [int(c) for c in rw_sum.loc[rw_sum["family"] == "h2", "n_rw_survivors"]]
    add(
        "romano_wolf_h2_all_seeds_min",
        min(counts),
        "count of 208",
        RW_SEEDS_SUM,
        "registered and alternatives",
    )
    add(
        "romano_wolf_h2_all_seeds_max",
        max(counts),
        "count of 208",
        RW_SEEDS_SUM,
        "registered and alternatives",
    )
    es = rw.loc[(rw["family"] == "h2") & (rw[SIGNAL] == "EarningsSurprise")]
    add(
        "EarningsSurprise_passes_alt_seeds",
        int(es.loc[es["seed_role"] == "alternative", "reject_rw"].astype(bool).sum()),
        "seeds of 10",
        RW_SEEDS,
        "exploratory alternative seeds",
    )
    add(
        "EarningsSurprise_passes_all_seeds",
        int(es["reject_rw"].astype(bool).sum()),
        "seeds of 11",
        RW_SEEDS,
        "registered seed plus 10 alternatives",
    )
    dcp = h2.loc[h2[SIGNAL] == "dCPVolSpread"].iloc[0]
    add(
        "dCPVolSpread_months",
        int(dcp["n_months"]),
        "months",
        H2_GROSS,
        f"{dcp['first_month']} to {dcp['last_month']}; a short window",
        "post-publication months",
    )
    d_top = dsr_top5.loc[dsr_top5[SIGNAL] == "SmileSlope"].iloc[0]
    add(
        "SmileSlope_dsr_deflated",
        float(h2v["dsr_deflated"]),
        "probability",
        H2_SUMMARY,
        f"best by annualised Sharpe: {h2v['best_anomaly_by_sharpe']}; "
        f"{int(float(h2v['dsr_n_trials']))} trials; "
        f"{DSR_TOP5} gives {float(d_top['dsr_deflated']):.6f} for the same statistic",
        "registered: PREREGISTRATION.md section 7 (Sharpe-ratio screens)",
    )
    h4p = h4.loc[(h4["model"] == "primary") & (h4["term"] == "spread")].iloc[0]
    reg_h4 = costs_h4.loc[costs_h4["model"] == "registered"].iloc[0]
    add(
        "H4_p_one_sided",
        float(h4p["p_less"]),
        "probability",
        H4,
        "registered H4, one-sided test",
        "one-sided",
    )
    add(
        "H4_p_two_sided",
        2.0 * float(h4p["p_less"]),
        "probability",
        H4,
        f"2 x one-sided; {COSTS_H4} gives {float(reg_h4['p_two_sided']):.6f}",
        "two-sided = 2 x one-sided",
    )
    recs.extend(power_rows(power, nw))
    return pd.DataFrame(recs)


def power_rows(power: pd.DataFrame, nw: pd.DataFrame) -> list[dict[str, Any]]:
    """Detectable-effect figures, each with its convention, from the power file and NW errors."""
    out: list[dict[str, Any]] = []

    def add(item: str, value: float, unit: str, source: str, note: str, convention: str) -> None:
        out.append(
            {
                "item": item,
                "value": value,
                "unit": unit,
                "convention": convention,
                "note": note,
                "source_file": source,
            }
        )

    null = power.loc[power["scenario"].str.startswith("null")].iloc[0]
    sd_hold = float(null["sd_bps"])
    months = power.loc[power["scenario"].str.startswith("months needed")].iloc[0]
    add(
        "holdout_months_for_80pct_power",
        float(months["n_months"]),
        "months",
        COSTS_POWER,
        "registered H5 test at the in-sample net mean, normal approximation",
        "one-sided 5%, 80% power, normal approximation",
    )
    sim = power.loc[power["scenario"].str.startswith("simulated power")].iloc[0]
    add(
        "holdout_simulated_power_at_that_length",
        float(sim["rejection_rate"]),
        "probability",
        COSTS_POWER,
        "registered bootstrap at that length",
        "one-sided 5%",
    )
    se_hold = sd_hold / math.sqrt(HOLDOUT_MONTHS)
    add(
        "holdout_mde_one_sided",
        one_sided_mde_bps(se_hold),
        "bps a month",
        COSTS_POWER,
        f"computed here from sd {sd_hold:.2f} bps and {HOLDOUT_MONTHS} months (SE {se_hold:.2f})",
        "one-sided 5%, 80% power (2.49 x SE)",
    )
    add(
        "holdout_mde_two_sided",
        two_sided_mde_bps(se_hold),
        "bps a month",
        COSTS_POWER,
        f"computed here from sd {sd_hold:.2f} bps and {HOLDOUT_MONTHS} months (SE {se_hold:.2f})",
        "two-sided 5%, 80% power (2.80 x SE)",
    )
    reg = nw.loc[(nw["lag_setting"].astype(str) == "registered") & (nw[SIGNAL] == SI)].iloc[0]
    se_full = float(reg["se_bps"])
    add(
        "ShortInterest_mde_one_sided",
        one_sided_mde_bps(se_full),
        "bps a month",
        NW_LAGS,
        f"computed here from the registered NW SE {se_full:.2f} bps",
        "one-sided 5%, 80% power (2.49 x SE)",
    )
    add(
        "ShortInterest_mde_two_sided",
        two_sided_mde_bps(se_full),
        "bps a month",
        NW_LAGS,
        f"computed here from the registered NW SE {se_full:.2f} bps",
        "two-sided 5%, 80% power (2.80 x SE)",
    )
    return out


def cost_check_table(
    tv_sum: pd.DataFrame, memb: pd.DataFrame, memb_sum: pd.DataFrame
) -> pd.DataFrame:
    """B6: what the two cost checks compare, their counts, and the membership result for 22."""
    rows: list[dict[str, Any]] = [
        {
            "block": "what_is_compared",
            "item": "turnover_validation",
            "value": "rebuilt long and short leg sizes against published Nlong and Nshort",
            "note": "sizes, not turnover; src/csa/costs/validate.py",
            "source_file": TURNOVER_VAL,
        },
        {
            "block": "what_is_compared",
            "item": "membership",
            "value": "rebuilt leg-average signal against published signallag, "
            "share of months within 5%",
            "note": "indirect evidence on membership, not a stock-by-stock comparison; "
            "scripts/revision_costs.py run_membership",
            "source_file": MEMBERSHIP,
        },
    ]
    for _, r in tv_sum.loc[tv_sum["dimension"] == "status"].iterrows():
        rows.append(
            {
                "block": "validation_count",
                "item": str(r["level"]),
                "value": int(r["n_total"]),
                "note": "predictors in the status dimension",
                "source_file": TURNOVER_VAL_SUM,
            }
        )
    ms = memb_sum.iloc[0]
    rows.append(
        {
            "block": "membership_summary",
            "item": "signals agreeing",
            "value": f"{int(ms['n_agree'])} of {int(ms['n_signals'])}",
            "note": f"tolerance {ms['tolerance']}; not agreeing: {ms['signals_not_agreeing']}",
            "source_file": MEMBERSHIP_SUM,
        }
    )
    for _, r in memb.iterrows():
        rows.append(
            {
                "block": "membership_22",
                "item": r[SIGNAL],
                "value": "agree" if bool(r["agree"]) else "do not agree",
                "share_long": r["share_long"],
                "share_short": r["share_short"],
                "not_comparable_long": r["not_comparable_long"],
                "not_comparable_short": r["not_comparable_short"],
                "note": (
                    f"long: {r['why_not_comparable_long']}; short: {r['why_not_comparable_short']}"
                ),
                "source_file": MEMBERSHIP,
            }
        )
    return pd.DataFrame(rows)


def reference_check(
    h2: pd.DataFrame,
    h2_sum: pd.DataFrame,
    h3: pd.DataFrame,
    h3_sum: pd.DataFrame,
    net22: pd.DataFrame,
    gn: pd.DataFrame,
    nw: pd.DataFrame,
    si: pd.DataFrame,
    spec: pd.DataFrame,
    rep: pd.DataFrame,
    memb_sum: pd.DataFrame,
) -> pd.DataFrame:
    """Every number quoted in section 6 of the plan, checked at the quoted rounding.

    A check passes only if the value we compute, rounded to the decimals the plan uses, equals
    the quoted figure. Nothing is adjusted to match.
    """
    rec: list[dict[str, Any]] = []
    rv = rep.set_index("item")["value"]

    def check(where: str, quoted: float, value: float, dec: int, source: str, note: str) -> None:
        ok = bool(round(float(value), dec) == round(float(quoted), dec))
        rec.append(
            {
                "plan_section": where,
                "quoted": quoted,
                "value": float(value),
                "decimals": dec,
                "reproduced": ok,
                "source_file": source,
                "note": note,
            }
        )

    gross_n = int(h2["survives"].astype(bool).sum())
    fam = int(float(cast(float, h2_sum.set_index("item").loc["family_size", "value"])))
    check("B1", 11, gross_n, 0, H2_GROSS, "gross survivors")
    check("B1", 208, fam, 0, H2_SUMMARY, "family size of the earlier H2 test")
    net_surv = int(
        float(
            h3_sum.loc[
                (h3_sum["family"] == "primary") & (h3_sum["item"] == "survivors_by"), "value"
            ].iloc[0]
        )
    )
    check(
        "B1", 1, net_surv, 0, H3_SUMMARY, "net survivors (BY) of the 22 (family_size in same file)"
    )
    check("B1", 22, len(net22), 0, H3_NET, "predictors with a net estimate")
    for name, quoted in (("SmileSlope", -51), ("AnalystRevision", -153), ("dCPVolSpread", -161)):
        v = float(net22.loc[net22[SIGNAL] == name, "net_mean_bps"].iloc[0])
        check("B1", quoted, v, 0, H3_NET, f"net mean of {name}, bps a month")
    n_neg = int((gn.loc[gn["has_net_estimate"].astype(bool), "net_mean_bps"] < 0).sum())
    n_with = int(gn["has_net_estimate"].astype(bool).sum())
    check(
        "B1",
        3,
        n_neg,
        0,
        H3_NET,
        "plan says three gross survivors have negative net means; among the "
        f"{n_with} of 11 with a net estimate, "
        f"{n_neg} do, and the other {11 - n_with} have no net estimate",
    )
    for lag, quoted_p in (
        ("0", 0.396),
        ("2", 0.117),
        ("4", 0.045),
        ("8", 0.026),
        ("12", 0.025),
        ("18", 0.012),
    ):
        v = float(
            nw.loc[(nw["lag_setting"].astype(str) == lag) & (nw[SIGNAL] == SI), "p_by"].iloc[0]
        )
        check("B2", quoted_p, v, 3, NW_LAGS, f"BY p for ShortInterest at lag {lag}, family of 22")
    trim = si.loc[(si["block"] == "trim") & (si["item"] == "drop_top6") & (si["measure"] == "raw")]
    check(
        "B2",
        0.75,
        float(trim["p_by"].iloc[0]),
        2,
        SHORT_INT,
        "BY p without the six best net months, raw",
    )
    dropped = si.loc[(si["block"] == "trim_dropped") & (si["item"] == "drop_top6")]
    check("B2", 6, len(dropped), 0, SHORT_INT, "number of best months removed")
    grid = spec_grid(spec)
    raw_pool = grid.loc[(grid["measure"] == "raw") & (grid["correction"] == "pooled")].iloc[0]
    capm_pool = grid.loc[(grid["measure"] == "capm") & (grid["correction"] == "pooled")].iloc[0]
    six_pool = grid.loc[(grid["measure"] == "six") & (grid["correction"] == "pooled")].iloc[0]
    check(
        "B3",
        2,
        raw_pool["median"],
        0,
        SPEC_CURVE,
        "median survivors, raw, pooling three corrections",
    )
    check(
        "B3",
        13,
        capm_pool["median"],
        0,
        SPEC_CURVE,
        "median survivors, CAPM, pooling three corrections",
    )
    check(
        "B3",
        10,
        six_pool["median"],
        0,
        SPEC_CURVE,
        "median survivors, six-factor, pooling three corrections",
    )
    raw_by = grid.loc[(grid["measure"] == "raw") & (grid["correction"] == "by")].iloc[0]
    check("B3", 216, raw_by["n_specs"], 0, SPEC_CURVE, "raw-return specifications with BY")
    check(
        "B3", 9, raw_by["n_ge_11"], 0, SPEC_CURVE, "raw BY specifications with 11 or more survivors"
    )
    zero_all = int((spec["n_survivors"] == 0).sum())
    check(
        "B3", 142, zero_all, 0, SPEC_CURVE, "zero-survivor specifications, pooling BY, BH and Holm"
    )
    zs = zero_by_start(spec)
    zp = zs.loc[
        (zs["correction"] == "pooled") & zs["sample_start"].isin(["2006-01", "2014-01"]),
        "n_zero_specs",
    ]
    check(
        "B3",
        131,
        int(zp.sum()),
        0,
        SPEC_CURVE,
        "zero-survivor specifications starting in 2006 or 2014, pooled",
    )
    check(
        "B5",
        8,
        rv["romano_wolf_h2_registered_seed"],
        0,
        RW_SEEDS_SUM,
        "Romano-Wolf count, registered seed",
    )
    seven = (
        int(rv["romano_wolf_h2_all_seeds_min"]) == 7
        and int(rv["romano_wolf_h2_all_seeds_max"]) == 8
    )
    rec.append(
        {
            "plan_section": "B5",
            "quoted": "7 to 8",
            "value": f"{int(rv['romano_wolf_h2_all_seeds_min'])} to "
            f"{int(rv['romano_wolf_h2_all_seeds_max'])}",
            "decimals": 0,
            "reproduced": seven,
            "source_file": RW_SEEDS_SUM,
            "note": "range over the registered and 10 alternative seeds",
        }
    )
    check(
        "B5",
        6,
        rv["EarningsSurprise_passes_alt_seeds"],
        0,
        RW_SEEDS,
        "EarningsSurprise passes, 10 alternative seeds",
    )
    check("B5", 97, rv["dCPVolSpread_months"], 0, H2_GROSS, "dCPVolSpread months")
    check(
        "B5",
        0.970,
        rv["SmileSlope_dsr_deflated"],
        3,
        H2_SUMMARY,
        "SmileSlope deflated Sharpe ratio",
    )
    check("B5", 0.097, rv["H4_p_two_sided"], 3, H4, "H4 p-value, two-sided")
    check(
        "B6",
        21,
        int(memb_sum.iloc[0]["n_agree"]),
        0,
        MEMBERSHIP_SUM,
        "membership agrees for 21 of 22",
    )
    check("B6", 22, int(memb_sum.iloc[0]["n_signals"]), 0, MEMBERSHIP_SUM, "membership signals")
    return pd.DataFrame(rec)


def main() -> None:
    """Run B1 to B6 and the reference check, and write each results table."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    h2 = read_result(
        RES / H2_GROSS, [SIGNAL, "mean_bps", "n_months", "first_month", "last_month", "survives"]
    )
    h2_sum = read_result(RES / H2_SUMMARY, ["item", "value"])
    h3 = read_result(
        RES / H3_NET,
        [
            SIGNAL,
            "mean_bps",
            "gross_mean_bps",
            "n_months",
            "first_month",
            "last_month",
            "mean_turnover",
            "break_even_cost_bps",
            "survives",
        ],
    )
    h3_sum = read_result(RES / H3_SUMMARY, ["family", "item", "value"])
    net_raw = read_result(
        RES / NET_RAW,
        ["spec_id", SIGNAL, "gross_mean_bps_same_months", "n_months", "p_by", "reject_by"],
    )
    specs = read_result(RES / SPECS, ["spec_id", "survivors"])
    nw = read_result(
        RES / NW_LAGS,
        [
            SIGNAL,
            "lag_setting",
            "estimate_bps",
            "se_bps",
            "t",
            "p",
            "lags_used",
            "p_by",
            "reject_by",
        ],
    )
    si = read_result(
        RES / SHORT_INT, ["block", "item", "measure", "estimate_bps", "se_bps", "p", "p_by"]
    )
    spec = read_result(
        RES / SPEC_CURVE, ["measure", "correction", "n_survivors", "n_tested", "sample_start"]
    )
    rw = read_result(RES / RW_SEEDS, ["family", "seed_role", "seed", SIGNAL, "reject_rw", "p_rw"])
    rw_sum = read_result(RES / RW_SEEDS_SUM, ["family", "seed_role", "seed", "n_rw_survivors"])
    dsr = read_result(RES / DSR_TOP5, [SIGNAL, "dsr_deflated"])
    h4 = read_result(RES / H4, ["model", "term", "p_less"])
    costs_h4 = read_result(RES / COSTS_H4, ["model", "p_two_sided"])
    power = read_result(RES / COSTS_POWER, ["scenario", "sd_bps", "n_months", "rejection_rate"])
    status = read_result(RES / COSTS_STATUS, [SIGNAL, "validation_status", "cost_status", "reason"])
    tval = read_result(RES / TURNOVER_VAL, [SIGNAL, "status", "share_within_5pct"])
    tv_sum = read_result(RES / TURNOVER_VAL_SUM, ["dimension", "level", "n_total"])
    memb = read_result(
        RES / MEMBERSHIP,
        [
            SIGNAL,
            "agree",
            "share_long",
            "share_short",
            "not_comparable_long",
            "not_comparable_short",
            "why_not_comparable_long",
            "why_not_comparable_short",
        ],
    )
    memb_sum = read_result(RES / MEMBERSHIP_SUM, ["n_signals", "n_agree", "signals_not_agreeing"])
    tiny = read_result(RES / TINY_GROSS, ["file", SIGNAL, "estimate_bps"])
    gross = gross_names(specs, h2)
    net22 = net_tables(h3, net_raw, tval, gross)
    gn = gross_net_table(h2, net22, status, tval, gross)
    _write(
        _stamp(gn, f"{H2_GROSS}; {H3_NET}; {NET_RAW}; {COSTS_STATUS}; {TURNOVER_VAL}"),
        "revision2_survivors_gross_net.csv",
    )
    _write(
        _stamp(net22, f"{H3_NET}; {NET_RAW}; {COSTS_STATUS}; {TURNOVER_VAL}"),
        "revision2_survivors_net22.csv",
    )
    _write(
        _stamp(shortinterest_table(nw, si), f"{NW_LAGS}; {SHORT_INT}"),
        "revision2_survivors_shortinterest.csv",
    )
    _write(_stamp(grid_table(spec), SPEC_CURVE), "revision2_survivors_grid.csv")

    wt = weighting_outputs(gross, h2, tiny)
    _write(
        _stamp(wt, f"{RETURNS_PATH.name}; {', '.join(ALT_KIND)}; {H2_GROSS}; {TINY_GROSS}"),
        "revision2_survivors_weighting.csv",
    )

    rep = reporting_table(h2_sum, rw_sum, rw, h2, dsr, h4, costs_h4, power, nw)
    _write(
        _stamp(
            rep,
            f"{H2_SUMMARY}; {RW_SEEDS}; {RW_SEEDS_SUM}; {H4}; {COSTS_H4}; {COSTS_POWER}; "
            f"{NW_LAGS}; {H2_GROSS}",
        ),
        "revision2_survivors_reporting.csv",
    )
    _write(
        _stamp(
            cost_check_table(tv_sum, memb, memb_sum),
            f"{TURNOVER_VAL}; {MEMBERSHIP}; {MEMBERSHIP_SUM}",
        ),
        "revision2_survivors_cost_checks.csv",
    )
    ref = reference_check(h2, h2_sum, h3, h3_sum, net22, gn, nw, si, spec, rep, memb_sum)
    _write(
        _stamp(ref, "see the source_file column per row"), "revision2_survivors_reference_check.csv"
    )
    log.info("reference check: %d of %d reproduced", int(ref["reproduced"].sum()), len(ref))


if __name__ == "__main__":
    main()
