"""Write docs/findings.md from results/*.csv. Every number comes from a CSV value, by code.

Run: uv run python scripts/write_findings.py
The text around the numbers is fixed, and the choice between "supported", "weak" and "not
supported" is made by the functions below from the p-values, never typed by hand. The
exploratory section is built from results/exploratory_*.csv and is kept apart and labelled.
Nothing here reads returns or touches the holdout.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNAL = "signalname"
PRE_REGISTRATION = "../PREREGISTRATION.md"
WEAK_BAND = 0.8  # a p-value above WEAK_BAND * alpha but below alpha is called weak
UNLOCK_LOG = Path("logs") / "holdout_unlocks.jsonl"
EXPLORATORY_FILES = (
    "exploratory_dsr_top5",
    "exploratory_placebo_groups",
    "exploratory_cost_sensitivity",
    "exploratory_cost_rebuild_check",
    "exploratory_h4_robustness",
)
CORE_FILES = (
    "run_settings",
    "family_summary",
    "h1_decay_pooled",
    "h1_decay_per_anomaly",
    "h2_gross",
    "h2_summary",
    "h3_net_primary",
    "h3_net_secondary",
    "h3_summary",
    "h4",
    "placebo_summary",
    "placebo_h2",
    "turnover_validation_summary",
    "size_prereg",
    "power_prereg",
)

log = logging.getLogger("write_findings")


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------


def num(x: float, digits: int = 2) -> str:
    """Format a number with a fixed count of decimals."""
    return f"{float(x):.{digits}f}"


def count(x: float) -> str:
    """Format a whole number."""
    return f"{round(float(x))}"


def pct(share: float, digits: int = 0) -> str:
    """Format a share in [0, 1] as a percent."""
    return f"{100.0 * float(share):.{digits}f}%"


def pval(p: float) -> str:
    """Format a p-value: three decimals, or in scientific form when tiny."""
    return f"{float(p):.3f}" if float(p) >= 0.001 else f"{float(p):.1e}"


def md_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame of preformatted strings as a markdown table."""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.to_numpy()]
    return "\n".join(lines)


def item(table: pd.DataFrame, key: str, column: str = "value") -> Any:
    """Value of one row of an item/value table."""
    return table.set_index("item").loc[key, column]


def registered_outcome(p: float, alpha: float) -> str:
    """What the pre-registered rule says, before any reading of how robust it is."""
    if p < alpha:
        return f"the registered test rejects the null (p = {pval(p)}, below {alpha:g})"
    return f"the registered test does not reject the null (p = {pval(p)}, not below {alpha:g})"


def verdict(p: float, alpha: float, robust: bool = True) -> str:
    """Directional verdict: supported, weak (borderline or fragile), or not supported."""
    if p >= alpha:
        return "not supported"
    if p > WEAK_BAND * alpha or not robust:
        return "weak"
    return "supported"


class Results:
    """The CSVs in one results directory, read once."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.frames: dict[str, pd.DataFrame] = {}
        for stem in (*CORE_FILES, *EXPLORATORY_FILES):
            path = directory / f"{stem}.csv"
            if path.exists():
                self.frames[stem] = pd.read_csv(path)
        missing = [s for s in CORE_FILES if s not in self.frames]
        if missing:
            raise FileNotFoundError(f"results are missing: {missing}")

    def __getitem__(self, stem: str) -> pd.DataFrame:
        return self.frames[stem]

    def has(self, stem: str) -> bool:
        return stem in self.frames

    def setting(self, name: str) -> str:
        s = self["run_settings"].set_index("setting")["value"]
        return str(s[name])


# ---------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------


def section_scope(r: Results) -> str:
    h2 = r["h2_summary"]
    last = r["h2_gross"]["last_month"].max()
    fam = r["family_summary"]
    n_pred = item(fam, "predictors_in_signaldoc")
    n_h3 = r["h3_summary"]
    n_prim = n_h3[(n_h3["family"] == "primary") & (n_h3["item"] == "family_size")]["value"].iloc[0]
    n_sec = n_h3[(n_h3["family"] == "secondary") & (n_h3["item"] == "family_size")]["value"].iloc[0]
    n_boot = count(float(r.setting("romano_wolf_n_boot")))
    if (r.dir / "h5_holdout.csv").exists():
        holdout_note = "were opened once, for H5 only, and are used nowhere else in this file."
    else:
        holdout_note = "are sealed and not used anywhere in this file."
    return f"""## What was tested

The design, hypotheses and every setting were fixed before any return was read. See
[PREREGISTRATION.md]({PRE_REGISTRATION}) for the full text and the deviations log.

* **Data.** Long-short anomaly portfolios from Open Source Asset Pricing, monthly, through {last}.
  The holdout months ({r.setting("first_holdout_month")} to {r.setting("last_holdout_month")})
  {holdout_note}
* **Family.** {count(n_pred)} published predictors in SignalDoc, of which
  {count(item(h2, "family_size"))} have enough post-publication months to be tested.
* **Tests.** Every test is one-sided in the registered direction ({r.setting("alternative")}),
  Newey-West standard errors, Student t reference. The primary multiple-testing correction is
  Benjamini-Yekutieli ({r.setting("primary_correction").upper()}) at q = {r.setting("fdr_q")}.
  Benjamini-Hochberg, Holm and a Romano-Wolf stepdown ({n_boot} bootstrap replications, seed
  {r.setting("seed")}) are reported alongside.
* **Net family.** Net-of-cost tests use {count(n_prim)} signals whose turnover rebuild passed the
  registered check (primary) and {count(n_sec)} that did not (secondary, unvalidated turnover).
"""


def section_h1(r: Results) -> str:
    p = r["h1_decay_pooled"].iloc[0]
    per = r["h1_decay_per_anomaly"]
    alpha = float(r.setting("fdr_q"))
    v = verdict(float(p["post_publication_p"]), alpha)
    neg = int((per["post_publication"] < 0).sum())
    sig = int((per["post_publication_p"] < alpha).sum())
    return f"""## H1: do anomaly returns decay after publication?

**Result: {v}.** The pooled post-publication coefficient is {num(p["post_publication_bps"])} bps a
month (t = {num(p["post_publication_t"])}, one-sided p = {pval(p["post_publication_p"])}),
against a mean in-sample return of {num(p["in_sample_mean_bps"])} bps a month. That is a fall of
{pct(p["decay_fraction"])} of the in-sample mean. Standard errors are clustered by month.

Across the {count(len(per))} anomalies, {count(neg)} have a negative post-publication coefficient
and {count(sig)} are individually significant at the one-sided {pct(alpha)} level.
"""


def survivors_table(res: pd.DataFrame, extra: list[str] | None = None) -> str:
    """Markdown table of the BY survivors, sorted by adjusted p."""
    surv = res[res["survives"].astype(bool)].sort_values("p_by")
    if surv.empty:
        return ""
    cols = {
        "Signal": surv[SIGNAL],
        "Mean (bps a month)": surv["mean_bps"].map(num),
        "t": surv["t"].map(num),
        "p (BY)": surv["p_by"].map(pval),
        "p (Romano-Wolf)": surv["p_rw"].map(pval),
        "Months": surv["n_months"].map(count),
        "Approximate": surv["approximate"].map(lambda b: "yes" if bool(b) else "no"),
    }
    for col in extra or []:
        cols[col] = surv[col].map(num)
    return md_table(pd.DataFrame(cols))


def section_h2(r: Results) -> str:
    s = r["h2_summary"]
    alpha = float(r.setting("fdr_q"))
    n_by = float(item(s, "survivors_by"))
    best_p = r["h2_gross"]["p_by"].min()
    v = verdict(best_p, alpha)
    table = survivors_table(r["h2_gross"])
    head = "Survivors under the primary correction:" if n_by else "No anomaly survives."
    return f"""## H2: do some anomalies still earn positive gross returns after publication?

**Result: {v}.** Of {count(item(s, "family_size"))} anomalies, the number of survivors is
{count(item(s, "survivors_by"))} under Benjamini-Yekutieli (primary),
{count(item(s, "survivors_bh"))} under Benjamini-Hochberg, {count(item(s, "survivors_holm"))} under
Holm and {count(item(s, "survivors_romano_wolf"))} under the Romano-Wolf stepdown. Without any
correction,
{count(item(s, "n_uncorrected_p_below_q"))} have a one-sided p below {num(alpha)}.
{count(item(s, "n_positive_mean"))} anomalies have a positive post-publication mean. The
average mean is {num(item(s, "mean_of_means_bps"))} bps a month and the median is
{num(item(s, "median_mean_bps"))}.

{head}

{table}

The best anomaly by post-publication Sharpe ratio is {item(s, "best_anomaly_by_sharpe")}, with an
annualised Sharpe ratio of {num(float(item(s, "best_sharpe_annualised")))}. Its deflated Sharpe
ratio with {count(item(s, "dsr_n_trials"))} trials is {num(float(item(s, "dsr_deflated")), 3)}
(the Sharpe ratio expected from luck alone for the best of that many trials is
{num(float(item(s, "dsr_expected_max_sharpe_annualised")))}).
"""


def h3_section_for(r: Results, label: str, stem: str) -> str:
    res = r[stem]
    summary = r["h3_summary"]
    s = summary[summary["family"] == label].set_index("item")["value"]
    alpha = float(r.setting("fdr_q"))
    n_by = float(s["survivors_by"])
    v = verdict(res["p_by"].min(), alpha)
    table = survivors_table(res, ["break_even_cost_bps"])
    table = table.replace("break_even_cost_bps", "Break-even cost (bps per unit traded)")
    head = "No signal survives." if not n_by else "Survivors under the primary correction:"
    tag = "" if label == "primary" else " (unvalidated turnover)"
    outcome = registered_outcome(float(res["p_by"].min()), alpha)
    return f"""### H3 {label}

**Result: {v}{tag}.** Under the primary correction {outcome}.
Of {count(s["family_size"])} signals, the number of net survivors is
{count(n_by)} under Benjamini-Yekutieli, {count(s["survivors_bh"])} under Benjamini-Hochberg and
{count(s["survivors_romano_wolf"])} under Romano-Wolf. {count(s["n_positive_mean"])} have a
positive net mean. The average net mean is {num(s["mean_of_means_bps"])} bps a month, against
{num(s["mean_gross_bps_same_months"])} bps gross over the same months. The median break-even cost
is {num(s["median_break_even_cost_bps"])} bps per unit traded.

{head}

{table}
"""


def section_h3(r: Results) -> str:
    sec_note = (
        "The secondary family uses a turnover rebuild that did not pass the registered check, so "
        "treat it as unvalidated."
    )
    return f"""## H3: do some anomalies still earn positive returns net of costs?

Net return is the gross return minus the monthly trading cost. The cost uses half of the public
Corwin-Schultz `BidAskSpread` for every traded stock, which is an **upper bound** on true costs
(see the limitations). Because the cost proxy is biased up, the **break-even cost** is the more
informative number: it is the cost per unit traded that would drive the post-publication mean to
zero, so it can be compared with any cost estimate a reader trusts.

{h3_section_for(r, "primary", "h3_net_primary")}
{h3_section_for(r, "secondary", "h3_net_secondary")}
{sec_note}
"""


def section_h4(r: Results) -> str:
    h4 = r["h4"]
    alpha = float(r.setting("fdr_q"))
    prim = h4[h4["model"] == "primary"].iloc[0]
    sec = h4[(h4["model"] == "secondary_with_pass_dummy") & (h4["term"] == "spread")].iloc[0]
    p = float(prim["p_less"])
    reasons = []
    if p >= alpha:
        reasons.append("the slope is not significant at the registered level")
    if alpha > p > WEAK_BAND * alpha:
        reasons.append("the p-value is only just below the registered level")
    if float(sec["p_less"]) >= alpha:
        reasons.append(
            "the slope loses significance when a pass or fail dummy for the turnover validation "
            f"is added (p = {pval(sec['p_less'])})"
        )
    robust = float(sec["p_less"]) < alpha
    v = verdict(p, alpha, robust=robust)
    extra = ""
    if r.has("exploratory_h4_robustness"):
        rob = r["exploratory_h4_robustness"]
        bad = rob[rob["p_less"] >= alpha]
        if len(bad) and p < alpha:
            reasons.append(
                "it is not significant in these exploratory variants: " + ", ".join(bad["variant"])
            )
            v = "weak"
    why = (" Reasons: " + "; ".join(reasons) + ".") if reasons else ""
    outcome_h4 = registered_outcome(p, alpha).capitalize()
    return f"""## H4: is decay larger for cheaper-to-trade anomalies?

**Result: {v}.** {outcome_h4}.
Across {count(prim["n"])} rebuilt signals, the slope of decay
(in-sample mean minus post-publication mean, bps a month) on the in-sample average leg
half-spread (bps) is
{num(prim["estimate"], 3)} (HC3 standard error {num(prim["se"], 3)}, t = {num(prim["t"])},
one-sided p = {pval(p)}). The registered direction is a negative slope.{extra}{why}
"""


def section_placebo(r: Results) -> str:
    s = r["placebo_summary"]
    pred = r["h2_summary"]
    alpha = float(r.setting("fdr_q"))
    n = float(item(s, "family_size"))
    share_pl = float(item(s, "n_uncorrected_p_below_q")) / n
    share_pred = float(item(pred, "n_uncorrected_p_below_q")) / float(item(pred, "family_size"))
    caveat = ""
    if r.has("exploratory_placebo_groups"):
        g = r["exploratory_placebo_groups"]
        var = g[g["group"] == "variant_of_predictor"].iloc[0]
        qrt = g[g["group"] == "quarterly"].iloc[0]
        caveat = (
            f"\nMany placebos are not independent of the predictors. {count(var['n'])} of "
            f"{count(n)} are variants of published predictors (of which {count(qrt['n'])} are "
            "quarterly versions), so a survivor among them may carry the predictor's own "
            "post-publication return rather than noise. The split is in the exploratory section "
            "below and is not part of the registered result.\n"
        )
    return f"""## Placebo control

The same H2 test was run on {count(n)} placebo signals (signals the literature found not to
predict returns, or indirect ones). They are reported separately and never mixed into the family.
The number of placebo survivors is {count(item(s, "survivors_by"))} under Benjamini-Yekutieli,
{count(item(s, "survivors_bh"))} under Benjamini-Hochberg and
{count(item(s, "survivors_romano_wolf"))} under Romano-Wolf; the expectation is close to zero.
{pct(share_pl)} of placebos have an uncorrected one-sided p below {num(alpha)}, against
{pct(share_pred)} of the predictors.
{caveat}"""


def exploratory_section(r: Results) -> str:
    if not any(r.has(s) for s in EXPLORATORY_FILES):
        return "## Exploratory analyses\n\nNo exploratory results were found.\n"
    parts = [
        "## Exploratory analyses (EXPLORATORY, not pre-registered)\n",
        "Everything in this section was added after the registered results were seen. It is "
        "labelled as such in the files (`results/exploratory_*.csv`). It does not change any "
        "registered result.\n",
    ]
    if r.has("exploratory_dsr_top5"):
        d = r["exploratory_dsr_top5"]
        t = pd.DataFrame(
            {
                "Rank by t": d["rank_by_t"].map(count),
                "Signal": d[SIGNAL],
                "t": d["t"].map(num),
                "Sharpe (annual)": d["sharpe_annualised"].map(num),
                "Expected max Sharpe": d["expected_max_sharpe_annualised"].map(num),
                "Deflated Sharpe": d["dsr_deflated"].map(lambda x: num(x, 3)),
                "Trials": d["n_trials"].map(count),
            }
        )
        parts.append(
            "### Deflated Sharpe ratio of the top anomalies by t-statistic\n\n" + md_table(t) + "\n"
        )
    if r.has("exploratory_placebo_groups"):
        g = r["exploratory_placebo_groups"]
        t = pd.DataFrame(
            {
                "Grouping": g["grouping"],
                "Group": g["group"],
                "N": g["n"].map(count),
                "BY survivors": g["survivors_by"].map(count),
                "Share with one-sided p below 0.05": g["share_p_below_q"].map(pct),
                "Mean (bps a month)": g["mean_bps"].map(num),
            }
        )
        parts.append("### Placebos split by SignalDoc\n\n" + md_table(t) + "\n")
    if r.has("exploratory_cost_sensitivity"):
        c = r["exploratory_cost_sensitivity"]
        t = pd.DataFrame(
            {
                "Cost variant": c["variant"],
                "Family": c["family"],
                "N": c["n"].map(count),
                "BY survivors": c["survivors_by"].map(count),
                "Romano-Wolf survivors": c["survivors_romano_wolf"].map(count),
                "Positive net mean": c["n_positive_net_mean"].map(count),
                "Mean net (bps a month)": c["mean_net_bps"].map(num),
                "Survivors": c["survivor_names"].fillna(""),
            }
        )
        notes = c.drop_duplicates("variant").set_index("variant")["note"]
        parts.append(
            "### H3 under cheaper cost proxies\n\n"
            + md_table(t)
            + "\n\nVariant definitions:\n\n"
            + "\n".join(f"* `{k}`: {v}" for k, v in notes.items())
            + "\n"
        )
        if r.has("exploratory_cost_rebuild_check"):
            chk = r["exploratory_cost_rebuild_check"]
            parts.append(
                "The stock-level rebuild reproduces the stored costs: the largest absolute "
                f"difference over {count(chk['n_months'].sum())} signal-months is "
                f"{chk['max_abs_cost_diff'].max():.1e}.\n"
            )
    if r.has("exploratory_h4_robustness"):
        h = r["exploratory_h4_robustness"]
        t = pd.DataFrame(
            {
                "Variant": h["variant"],
                "N": h["n"].map(count),
                "Slope": h["slope"].map(lambda x: num(x, 3)),
                "t": h["t"].map(num),
                "p (one-sided)": h["p_less"].map(pval),
                "Note": h["note"],
            }
        )
        parts.append("### H4 robustness\n\n" + md_table(t) + "\n")
    return "\n".join(parts)


def section_limitations(r: Results) -> str:
    v = r["turnover_validation_summary"]
    periods = v[v["dimension"] == "portfolio_period"].copy()
    periods["level"] = periods["level"].astype(float)
    monthly = periods.loc[periods["level"] == periods["level"].min()].iloc[0]
    annual = periods.loc[periods["level"] == periods["level"].max()].iloc[0]
    n_pass_total = periods["n_pass"].sum()
    size = r["size_prereg"]
    t_rows = size[(size["distribution"] == "t") & (size["alternative"] == "greater")]
    t_rows = t_rows[t_rows["lags"].notna()]
    min_m = float(r.setting("min_post_publication_months"))
    app_m = float(r.setting("approximate_below_months"))
    s_min = t_rows[t_rows["n"] == min_m].iloc[0]
    s_app = t_rows[t_rows["n"] == app_m].iloc[0]
    pw = r["power_prereg"]
    pw = pw[(pw["months"] == app_m) & (pw["procedure"] == "by")]
    corr = pw["correlation"].max()
    pw = pw[pw["correlation"] == corr].sort_values("annual_sharpe")
    rates = ", ".join(pct(x, 1) for x in pw["detection_rate"])
    sharpes = ", ".join(num(x) for x in pw["annual_sharpe"])
    n_app = item(r["h2_summary"], "n_approximate_below_120_months")
    all_monthly = float(monthly["n_pass"]) == float(n_pass_total)
    monthly_phrase = "all of them" if all_monthly else f"{count(monthly['n_pass'])} of them"
    bullets = [
        f"**Small net family, tilted to monthly signals.** Only {count(n_pass_total)} signals "
        "pass the turnover validation, and "
        f"{monthly_phrase} rebalance monthly. The net result says little about "
        "the large part of the family that could not be rebuilt.",
        f"**Turnover rebuild fails for annual signals.** None of the {count(annual['n_total'])} "
        f"annual-rebalance signals passes ({count(annual['n_fail'])} rebuilt and failed, "
        f"{count(annual['n_unsupported'])} cannot be rebuilt from public data). Accounting "
        "anomalies are therefore mostly absent from the primary net family.",
        "**The spread proxy is biased up.** Half of the low-frequency `BidAskSpread` overstates "
        "real trading costs, so net returns are understated and break-even costs are the more "
        "reliable guide. The exploratory cost variants show how much this matters.",
        f"**Short samples.** {count(n_app)} anomalies have fewer than {count(app_m)} "
        "post-publication months and are flagged approximate in the tables.",
        f"**The test is slightly liberal in short samples.** In the size simulation the nominal "
        f"{pct(float(r.setting('fdr_q')))} test rejects {pct(s_min['size'], 1)} of the time under "
        f"the null at {count(s_min['n'])} months and {pct(s_app['size'], 1)} at "
        f"{count(s_app['n'])} months.",
        f"**Power is low for modest anomalies.** At {count(app_m)} months with cross-anomaly "
        f"correlation {num(corr, 1)}, the simulated detection rates of Benjamini-Yekutieli are "
        f"{rates} for annual Sharpe ratios of {sharpes}. A failure to find a survivor is weak "
        "evidence of absence.",
        "**Costs are a proxy, not trades.** Turnover is rebuilt from public signals and spreads "
        "are public estimates, not executed prices.",
    ]
    return "## Limitations\n\n" + "\n".join(f"* {b}" for b in bullets) + "\n"


def section_h5(r: Results, root: Path) -> str:
    log_path = root / UNLOCK_LOG
    opened = log_path.exists() and log_path.read_text().strip() != ""
    s = r["h3_summary"]
    n_h3 = float(s[(s["family"] == "primary") & (s["item"] == "survivors_by")]["value"].iloc[0])
    n_h2 = float(item(r["h2_summary"], "survivors_by"))
    if n_h3 > 0:
        subject = f"the H3 primary survivors ({count(n_h3)}), net of costs"
    elif n_h2 > 0:
        subject = f"the H2 survivors ({count(n_h2)}), gross (labelled as gross)"
    else:
        subject = "an equal-weighted portfolio of every included predictor"
    n_boot = count(float(r.setting("holdout_n_boot")))
    status = (
        "The unlock log has entries, so see the holdout results file for the outcome."
        if opened
        else "The holdout has not been opened. No result in this file uses it."
    )
    return f"""## What H5 will test

H5 asks whether the survivors keep a positive return out of sample. It will test {subject},
over the holdout ({r.setting("first_holdout_month")} to {r.setting("last_holdout_month")}) with a
one-sided stationary block bootstrap of the pooled mean (mean block length
{r.setting("holdout_block_length")} months, {n_boot} replications).

{status}
"""


H5_BASIS = {
    "h3_primary_net": "the H3 primary survivors, net of costs",
    "h2_gross": "the H2 survivors, gross (labelled as gross)",
}


def _last_unlock(root: Path) -> dict[str, Any] | None:
    """The newest entry of the holdout unlock log, or None if there is no log."""
    path = root / UNLOCK_LOG
    if not path.exists():
        return None
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return dict(json.loads(lines[-1])) if lines else None


def _h5_caveat(r: Results, h5: pd.Series) -> str:
    """Computed caveat: the test has little power and the point estimate is noisy."""
    n_sig = int(h5["n_signals"])
    n_m = int(h5["n_months"])
    parts: list[str] = []
    p = float(h5["p_one_sided"])
    alpha = float(h5["alpha"])
    if p >= alpha and float(h5["ci_low_bps"]) <= 0.0 <= float(h5["ci_high_bps"]):
        parts.append(
            f"The result is not significant and inconclusive: p ({pval(p)}) is not below "
            f"{num(alpha)} and the {pct(h5['ci_level'])} confidence interval includes zero."
        )
    names = str(h5["signals"]).split(";")
    prim = r["h3_net_primary"]
    ins = prim[prim[SIGNAL].isin(names)]
    if len(ins):
        pb = ", ".join(f"{n} ({pval(v)})" for n, v in zip(ins[SIGNAL], ins["p_by"], strict=True))
        narrow = " only narrowly" if bool((ins["p_by"] > WEAK_BAND * alpha).all()) else ""
        parts.append(
            f"In sample, the survivor passed Benjamini-Yekutieli{narrow}: adjusted p of {pb}, "
            f"against the {num(alpha)} threshold."
        )
    parts += [
        f"With {count(n_sig)} signal{'' if n_sig == 1 else 's'} and {count(n_m)} months, the test "
        "has little power, so a failure to reject is weak evidence either way."
    ]
    size = r["size_prereg"]
    boot = size[size["distribution"].astype(str).str.startswith("block bootstrap")]
    boot = boot[boot["n"] == n_m]
    if len(boot):
        parts.append(
            f"The registered bootstrap rejects a true null {pct(boot['size'].iloc[0], 1)} of the "
            f"time at {count(n_m)} months in the size simulation."
        )
    pw = r["power_prereg"]
    pw = pw[(pw["months"] == n_m) & (pw["procedure"] == "by")]
    if len(pw):
        top = pw.iloc[int(pw["annual_sharpe"].to_numpy().argmax())]
        parts.append(
            f"In the family-wide power simulation at {count(n_m)} months, a true annual Sharpe "
            f"ratio of {num(top['annual_sharpe'])} is detected at most "
            f"{pct(pw['detection_rate'].max(), 1)} of the time."
        )
    if h5["basis"] == "h3_primary_net" and len(ins) == len(names):
        in_mean = float(ins["mean_bps"].mean())
        m = float(h5["mean_bps"])
        if m > 0 and m > in_mean:
            parts.append(
                f"The point estimate is positive and larger than the in-sample net mean of "
                f"{num(in_mean)} bps a month, but it is very noisy: the confidence interval spans "
                f"{num(h5['ci_low_bps'])} to {num(h5['ci_high_bps'])} bps."
            )
        else:
            parts.append(
                f"The in-sample net mean of these signals was {num(in_mean)} bps a month, and the "
                f"confidence interval for the holdout runs from {num(h5['ci_low_bps'])} to "
                f"{num(h5['ci_high_bps'])} bps."
            )
    return " ".join(parts)


def section_h5_result(r: Results, root: Path, h5: pd.Series) -> str:
    """H5 result, built from results/h5_holdout.csv and the unlock log."""
    alpha = float(h5["alpha"])
    p = float(h5["p_one_sided"])
    basis = H5_BASIS.get(str(h5["basis"]), str(h5["basis"]))
    names = ", ".join(str(h5["signals"]).split(";"))
    entry = _last_unlock(root)
    if entry is None:
        unlock = "The unlock log was not found, so the unlock time and commit are not stated here."
    else:
        unlock = (
            f"The holdout was unlocked once, at {entry['timestamp_utc']} (UTC), with code at git "
            f"commit `{entry['git_commit']}`. The log is `{UNLOCK_LOG.as_posix()}`."
        )
    return f"""## H5: does the survivor keep a positive return out of sample?

{registered_outcome(p, alpha).capitalize()}. **Result: {verdict(p, alpha)}.**

H5 tests {basis}: {names}, an equal-weighted portfolio over {count(h5["n_months"])} months
({h5["first_month"]} to {h5["last_month"]}). The mean is {num(h5["mean_bps"])} bps a month net,
made of {num(h5["mean_gross_bps"])} bps gross and {num(h5["mean_cost_bps"])} bps cost. The
one-sided stationary block bootstrap p-value is {pval(p)}
(mean block length {count(h5["block_length"])} months, {count(h5["n_boot"])} replications), and
the {pct(h5["ci_level"])} confidence interval runs from {num(h5["ci_low_bps"])} to
{num(h5["ci_high_bps"])} bps a month.

{unlock} The holdout costs (`data/interim/costs_monthly_holdout.parquet`) were built from the
2024 and 2025 signals and spreads before the unlock and contain no returns.

{_h5_caveat(r, h5)}
"""


def section_h5_any(r: Results, root: Path) -> str:
    """Result section if results/h5_holdout.csv exists, otherwise the not-yet-opened text."""
    path = r.dir / "h5_holdout.csv"
    if path.exists():
        return section_h5_result(r, root, pd.read_csv(path).iloc[0])
    return section_h5(r, root)


def build(r: Results, root: Path = REPO_ROOT) -> str:
    """The whole findings document."""
    header = (
        "# Findings\n\n"
        "This file is generated by `scripts/write_findings.py` from `results/*.csv`. Do not edit "
        "it by hand. Every number comes from a CSV value and the verdict words are chosen by "
        "code from the p-values. Each result states first what the pre-registered rule gives. The "
        "label weak is a reading added in this write-up, not part of the pre-registration: it is "
        "used when p is between 0.8 and 1 times the threshold or the result does not hold up in a "
        "robustness check (registered or exploratory).\n"
    )
    sections = [
        header,
        section_scope(r),
        section_h1(r),
        section_h2(r),
        section_h3(r),
        section_h4(r),
        section_placebo(r),
        exploratory_section(r),
        section_limitations(r),
        section_h5_any(r, root),
    ]
    text = "\n".join(s.rstrip() + "\n" for s in sections)
    return text.replace("\u2014", "-")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "findings.md")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = build(Results(args.results_dir), args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
