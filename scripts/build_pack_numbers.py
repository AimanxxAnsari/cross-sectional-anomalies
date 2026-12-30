"""Build paper/pack/numbers.json: the numbers the paper may use, each traced to a results file.

Run: uv run python scripts/build_pack_numbers.py
Every entry holds the value as stored in the CSV, its unit, the file and row it comes from, the
commit that last changed that file, and whether it is registered or post-registration. Nothing is
typed by hand except the short literature list, whose text must appear in the literature notes.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from csa.data.config import REPO_ROOT

log = logging.getLogger("build_pack_numbers")
RESULTS = REPO_ROOT / "results"
PART1 = REPO_ROOT.parent / "momentum-trading-strategy"
OUT = REPO_ROOT / "paper" / "pack" / "numbers.json"
LITERATURE = REPO_ROOT / "docs" / "revision" / "literature.md"

REG = "registered"
POST = "post-registration"
EXPLORATORY = "exploratory"
DESIGN = "registered design simulation"


@dataclass(frozen=True)
class Source:
    """One results file: its key columns, its status and an optional row filter."""

    name: str
    keys: tuple[str, ...]
    status: str
    query: str | None = None
    part1: bool = False


R11 = (
    "signalname in ['AnalystRevision','AnnouncementReturn','dCPVolSpread','DivYieldST',"
    "'EarningsSurprise','ExchSwitch','SmileSlope','STreversal','Tax','ShortInterest',"
    "'VolumeTrend','CPVolSpread','Mom6m','Mom12m','DivSeason','Mom12mOffSeason',"
    "'FirmAgeMom','zerotrade12M','Illiquidity','MRreversal']"
)

SOURCES: tuple[Source, ...] = (
    Source("h1_decay_pooled", ("label",), REG),
    Source("h2_summary", ("item",), REG),
    Source("h2_gross", ("signalname",), REG, R11),
    Source("h3_summary", ("family", "item"), REG),
    Source("h3_net_primary", ("signalname",), REG),
    Source("h4", ("model", "term"), REG),
    Source("h5_holdout", ("basis",), REG),
    Source("placebo_summary", ("item",), REG),
    Source("family_summary", ("item",), REG),
    Source("turnover_validation_summary", ("dimension", "level"), REG),
    Source("size_prereg", ("distribution", "n"), DESIGN),
    Source("power_prereg", ("procedure", "months", "annual_sharpe", "correlation"), DESIGN),
    Source("power_v2", ("pool", "null", "annual_sharpe"), DESIGN),
    Source("v2_i1_pool", (), REG),
    Source("v2_i1_signals", ("signal",), REG),
    Source("exploratory_placebo_groups", ("grouping", "group"), EXPLORATORY),
    Source("exploratory_cost_sensitivity", ("variant", "family"), EXPLORATORY),
    Source("revision_costs_h4", ("model", "term"), POST),
    Source("revision_costs_membership", ("signalname",), POST),
    Source("revision_costs_membership_summary", (), POST),
    Source("revision_costs_power", ("scenario", "mean_multiple"), POST),
    Source("revision_costs_signal_summary", ("convention", "signal_lag"), POST),
    Source("revision_costs_status", ("signalname",), POST),
    Source("revision_costs_us_momentum", ("source",), POST),
    Source("revision_decay_era_means", ("era", "window"), POST),
    Source("revision_decay_models", ("model_id",), POST),
    Source("revision_decay_permutation", ("item",), POST, "row_type == 'summary'"),
    Source("revision_decay_permutation_pairs", ("item",), POST, "row_type == 'summary'"),
    Source("revision_decay_same_month", ("contrast", "era"), POST),
    Source("revision_decay_same_month_relative", ("contrast", "era"), POST),
    Source("revision_decay_split_2003", ("period", "window"), POST),
    Source("revision_decay_stacked", ("model_id",), POST),
    Source("revision_spec_curve", ("spec_id",), POST, "is_registered"),
    Source("revision_spec_curve_by_choice", ("block", "choice", "value"), POST),
    Source("revision_spec_curve_by_signal", ("signalname",), POST),
    Source("revision_spec_curve_summary", ("item",), POST),
    Source("revision_survivors_by_signal", ("spec_id", "signalname"), POST, R11),
    Source("revision_survivors_net", ("spec_id", "signalname"), POST),
    Source("revision_survivors_nw_lags", ("signalname", "lag_setting"), POST),
    Source(
        "revision_survivors_shortinterest",
        ("block", "item", "return_kind", "measure", "borrow_fee_per_year"),
        POST,
        "block != 'trim_dropped'",
    ),
    Source("revision_survivors_specs", ("spec_id",), POST),
    Source("revision_tiny_counts", ("file",), POST),
    Source("revision_tiny_decay", ("file", "model", "break_year", "clustering"), POST),
    Source("revision_tiny_files", ("file",), POST),
    Source("revision_tiny_gross", ("file", "signalname"), POST, R11),
    Source("revision_tiny_new_survivors", ("file", "signalname"), POST),
    Source("revision_power", ("source", "universe", "signal"), POST, part1=True),
    Source("revision_momentum_factor", ("series",), POST, part1=True),
)

# Literature numbers: (id, value, unit, the exact text that must appear in literature.md).
LIT: tuple[tuple[str, float, str, str], ...] = (
    ("muravyev_short_interest_short_leg_fee", 4.20, "percent a year", "4.20%"),
    ("muravyev_short_interest_share_fee_above_1pct", 36.6, "percent of stocks", "36.6%"),
    ("scheuch_voigt_specifications", 23040, "count", "23,040"),
)


# Bookkeeping that no reader would quote.
SKIP_COLUMNS = frozenset(
    [
        "seed",
        "n_boot",
        "n_boot_registered",
        "sign",
        "h3_reject_by",
        "note",
        "mean_multiple",
        "registered_check_slope_diff",
        "registered_check_t_diff",
        "v1_net_mean_bps_check",
    ]
)
SKIP_ITEM_PREFIXES = ("net_candidates_", "missing_ls_", "seed")


# Files whose slope and standard error are in regression units, not returns.
SLOPE_FILES = frozenset({"h4", "revision_costs_h4"})
SLOPE_UNIT = "regression coefficient, units in the source file"


def unit_for(column: str, source: str = "") -> str:
    """Unit of a column or item from its name and file; raises if the name is not covered."""
    c = column.lower()
    if source in SLOPE_FILES and c in ("estimate", "se"):
        return SLOPE_UNIT
    if c.startswith("corr_"):
        return "correlation"
    rules: list[tuple[bool, str]] = [
        ("bps_per_year" in c, "bps a year"),
        (c == "break_even_pct_per_year", "percent a year"),
        (c == "borrow_fee_per_year", "fraction a year"),
        (c in ("break_even_cost_bps", "median_break_even_cost_bps"), "bps per unit traded"),
        ("bps" in c, "bps a month"),
        ("pct_a_year" in c or c.endswith("_pct"), "percent a year"),
        (
            c in ("mean_annual", "se_annual", "ci95_low", "ci95_high", "tracking_error_annual")
            or c.startswith(("detectable_annual", "se_from_te")),
            "fraction a year",
        ),
        (
            c in ("in_sample_mean", "in_sample_se", "post_sample", "post_sample_se")
            or c in ("post_publication", "post_publication_se", "mean", "se", "pool_monthly_vol"),
            "fraction a month",
        ),
        (c == "t" or c.endswith("_t") or c in ("t_stat", "t_iid", "nw_t"), "t-statistic"),
        (c == "p" or c.startswith("p_") or c.endswith(("_p", "_p_by", "_p_two_sided")), "p-value"),
        ("sharpe" in c or c == "information_ratio", "annual ratio"),
        (c == "dsr_n_trials", "count"),
        ("dsr_" in c, "probability"),
        (c == "mean_turnover", "two-sided turnover a month, fraction of leg value"),
        (c in ("n", "months", "df", "lags", "lags_used", "nw_lags", "block_length"), "count"),
        (c in ("months_needed_exact", "v1_net_months"), "months"),
        (c == "years_implied", "years"),
        (c == "publication_shift_years", "years"),
        (c in ("break_year", "crsp_vintage"), "calendar label"),
        (c.startswith("registered_percentile_rank"), "percentile, 0 to 100"),
        (
            c in ("size", "size_se", "level", "alpha", "ci_level", "fwer", "realised_fdr")
            or c in ("mc_se", "tolerance", "analytic_normal_power", "correlation")
            or c.startswith(
                ("power_if", "reject_any", "reject_marginal", "first_reject", "pass_rate")
            )
            or any(k in c for k in ("share", "fraction", "_rate")),
            "fraction",
        ),
        (
            c.startswith(("n_", "mean_n_", "survivors_", "max_", "registered_", "published_"))
            or c.startswith(("comparable_", "within_", "not_comparable_", "rebuilt_missing"))
            or c in ("family_size", "included_h2", "median", "p25", "p75", "min", "max")
            or c in ("by_survivors", "vw_predictors", "missing_stock_weight", "net_candidates")
            or c.startswith(("by_only_", "predictors_in", "placebos_in", "signals_in", "with_"))
            or c.startswith(("flagged_", "included_")),
            "count",
        ),
    ]
    for hit, unit in rules:
        if hit:
            return unit
    raise ValueError(f"no unit rule covers the column {column!r}")


def _slug(value: object) -> str:
    text = str(value).strip().replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch in "_-.+" else "_" for ch in text)


def last_commit(repo: Path, path: Path) -> str:
    """Short hash of the last commit that changed a file; raises if it is not committed."""
    out = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%h", "--", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not out:
        raise RuntimeError(f"{path} is not committed, so its numbers cannot be traced")
    return out


def rows_of(src: Source, frame: pd.DataFrame) -> list[dict[str, Any]]:
    """One entry per numeric cell of a results file, without the commit."""
    if src.query is not None:
        frame = frame.query(src.query)
    if frame.empty:
        raise RuntimeError(f"{src.name}: the row filter leaves nothing")
    prefix = "part1." if src.part1 else ""
    folder = "momentum-trading-strategy/results" if src.part1 else "results"
    entries = []
    for rec in frame.to_dict("records"):
        row = {k: rec[k] for k in src.keys if not pd.isna(rec[k])}
        for col, raw in rec.items():
            if col in src.keys or col in SKIP_COLUMNS or isinstance(raw, bool):
                continue
            value = pd.to_numeric(raw, errors="coerce")
            if pd.isna(value) or not math.isfinite(float(value)):
                continue
            named = str(rec["item"]) if col == "value" and "item" in rec else str(col)
            if named.startswith(SKIP_ITEM_PREFIXES):
                continue
            ident = ".".join([prefix + src.name, *(_slug(v) for v in row.values()), str(col)])
            entries.append(
                {
                    "id": ident,
                    "value": float(value),
                    "unit": unit_for(named, src.name),
                    "source_file": f"{folder}/{src.name}.csv",
                    "row": {k: str(v) for k, v in row.items()},
                    "column": str(col),
                    "status": src.status,
                }
            )
    return entries


def literature_entries() -> list[dict[str, Any]]:
    """The few literature numbers, each checked to appear in the literature notes."""
    text = LITERATURE.read_text()
    out = []
    for ident, value, unit, quoted in LIT:
        if quoted not in text:
            raise RuntimeError(f"{quoted!r} is not in {LITERATURE.name}")
        out.append(
            {
                "id": f"literature.{ident}",
                "value": float(value),
                "unit": unit,
                "source_file": "docs/revision/literature.md",
                "row": {},
                "column": quoted,
                "status": "literature",
            }
        )
    return out


def build(with_commits: bool = True) -> list[dict[str, Any]]:
    """Every entry, in source order. Raises on duplicate ids."""
    entries: list[dict[str, Any]] = []
    for src in SOURCES:
        repo = PART1 if src.part1 else REPO_ROOT
        path = repo / "results" / f"{src.name}.csv"
        if src.part1 and not path.exists():
            raise FileNotFoundError(f"{path}: the companion repository must sit beside this one")
        found = rows_of(src, pd.read_csv(path))
        if with_commits:
            commit = last_commit(repo, path)
            found = [{**e, "commit": commit} for e in found]
        entries += found
    lit = literature_entries()
    if with_commits:
        lit = [{**e, "commit": last_commit(REPO_ROOT, LITERATURE)} for e in lit]
    entries += lit
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids):
        dup = [i for i, n in Counter(ids).items() if n > 1]
        raise RuntimeError(f"duplicate ids: {dup[:5]}")
    return entries


# Headline numbers: (short name, id in the full list). The paper should start from these.
HEADLINES: tuple[tuple[str, str], ...] = (
    ("H1 coefficient", "h1_decay_pooled.pooled.post_publication_bps"),
    ("H1 t", "h1_decay_pooled.pooled.post_publication_t"),
    ("H1 in-sample mean", "h1_decay_pooled.pooled.in_sample_mean_bps"),
    ("H1 share of in-sample mean lost", "h1_decay_pooled.pooled.decay_fraction"),
    ("H1 with both fixed effects", "revision_decay_models.3c1.coef_bps"),
    ("H1 with both fixed effects, t", "revision_decay_models.3c1.t"),
    ("H1 with a break after 1995", "revision_decay_models.4_1995.coef_bps"),
    ("H1 with a break after 2002", "revision_decay_models.4_2002.coef_bps"),
    ("H1 with a break after 2003", "revision_decay_models.4_2003.coef_bps"),
    (
        "Permutation, date pairs, both fixed effects",
        "revision_decay_permutation_pairs.share_at_or_below.value",
    ),
    (
        "Permutation, publication years only, both fixed effects",
        "revision_decay_permutation_pairs.diag_years_only_fe_share_at_or_below.value",
    ),
    (
        "Permutation, publication years only, pooled",
        "revision_decay_permutation.share_at_or_below.value",
    ),
    ("H2 family size", "h2_summary.family_size.value"),
    ("H2 BY survivors", "h2_summary.survivors_by.value"),
    ("H2 BY survivors, CAPM alpha", "revision_survivors_specs.gross_capm_full_shift0.n_by"),
    ("H2 BY survivors, six-factor alpha", "revision_survivors_specs.gross_six_full_shift0.n_by"),
    ("Specification curve, combinations", "revision_spec_curve_summary.n_specs.value"),
    ("Specification curve, median survivors", "revision_spec_curve_summary.median.value"),
    ("Specification curve, minimum", "revision_spec_curve_summary.min.value"),
    ("Specification curve, maximum", "revision_spec_curve_summary.max.value"),
    ("H3 ShortInterest net mean", "h3_net_primary.ShortInterest.mean_bps"),
    ("H3 ShortInterest BY p", "h3_net_primary.ShortInterest.p_by"),
    ("H4 slope", "h4.primary.spread.estimate"),
    ("H4 p", "h4.primary.spread.p_less"),
    ("H5 net mean", "h5_holdout.h3_primary_net.mean_bps"),
    ("H5 p", "h5_holdout.h3_primary_net.p_one_sided"),
    ("H5 simulated power", "revision_costs_power.v1_net_mean_x_multiple.1.0.rejection_rate"),
    ("I1 pool mean", "v2_i1_pool.mean_bps"),
    ("I1 pool t", "v2_i1_pool.nw_t"),
)


def headlines(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The headline block: a readable name plus the matching full entry. Raises on a bad id."""
    by_id = {e["id"]: e for e in entries}
    missing = [i for _, i in HEADLINES if i not in by_id]
    if missing:
        raise RuntimeError(f"headline ids not found: {missing}")
    return [{"name": name, **by_id[ident]} for name, ident in HEADLINES]


def main() -> None:
    entries = build()
    payload = {
        "about": (
            "Values are stored unrounded, exactly as in the source CSV. 'commit' is the last "
            "commit that changed the source file. Registered results are never replaced by "
            "post-registration ones. JKP-based entries (v2_i1_*) are derived from JKP Global "
            "Factor Data (https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), "
            "CC BY-NC 4.0. Changes: monthly returns summarised into means, t-statistics and tests."
        ),
        "headline": headlines(entries),
        "n_entries": len(entries),
        "numbers": entries,
    }
    # One entry a line keeps the file small and its diffs readable.
    blocks = [
        f"{json.dumps(k)}: "
        + (
            "[\n" + ",\n".join(json.dumps(e, allow_nan=False) for e in v) + "\n]"
            if isinstance(v, list)
            else json.dumps(v)
        )
        for k, v in payload.items()
    ]
    OUT.write_text("{\n" + ",\n".join(blocks) + "\n}\n")
    log.info("%d entries written to %s", len(entries), OUT.relative_to(REPO_ROOT))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
