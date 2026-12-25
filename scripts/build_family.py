"""Build the pre-registered test family from metadata only (no return values are read).

Writes results/family.csv, results/family_exclusions.csv and results/family_summary.csv.
Run: uv run python scripts/build_family.py
"""

from __future__ import annotations

import logging

import pandas as pd

from csa.data import DataConfig, fetch, load_manifest, read_ports_meta, read_signal_extent
from csa.data.family import build_family, exclusion_reasons, read_signaldoc_predictors

logger = logging.getLogger("build_family")
RESULTS = DataConfig().repo_root / "results"
PORTS = "PredictorPortsFull.parquet"


def summary_rows(family: pd.DataFrame, n_placebo: int, n_in_file_ports: int) -> pd.DataFrame:
    """Counts for family_summary.csv as (item, value) rows."""
    net = family[family["included_net_candidate"]]
    rows: list[tuple[str, object]] = [
        ("predictors_in_signaldoc", len(family)),
        ("predictors_in_ls_file", int(family["in_ls_file"].sum())),
        ("included_h2", int(family["included_h2"].sum())),
        ("flagged_approximate_lt120", int(family["flag_approximate"].sum())),
        ("net_candidates", len(net)),
        ("vw_predictors", int((family["stock_weight"] == "VW").sum())),
        ("missing_stock_weight", int(family["stock_weight"].isna().sum())),
        ("with_holdout_months", int(family["has_holdout_months"].sum())),
        (
            "included_h2_with_holdout_months",
            int((family["included_h2"] & family["has_holdout_months"]).sum()),
        ),
        ("placebos_in_signaldoc", n_placebo),
        ("signals_in_ls_file_total", n_in_file_ports),
    ]
    for col in ("filter", "quantile_filter"):
        for val, n in net[col].fillna("(none)").value_counts().items():
            rows.append((f"net_candidates_{col}={val}", int(n)))
    miss = family[family["ls_quantile"].isna()]
    for val, n in miss["cat_form"].value_counts().items():
        rows.append((f"missing_ls_quantile_cat_form={val}", int(n)))
    return pd.DataFrame(rows, columns=["item", "value"])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfg = DataConfig()
    man = load_manifest(cfg.manifest_path)
    doc_path = fetch("SignalDoc.csv", manifest=man, config=cfg)
    ports = fetch(PORTS, manifest=man, config=cfg)
    doc = read_signaldoc_predictors(doc_path)
    n_placebo = len(read_signaldoc_predictors(doc_path, "Placebo"))
    extent = read_signal_extent(ports)
    meta = read_ports_meta(ports, columns=("signalname", "port", "date"))
    dates = meta.loc[meta["port"] == "LS", ["signalname", "date"]]
    family = build_family(doc, extent, dates)
    RESULTS.mkdir(exist_ok=True)
    family.to_csv(RESULTS / "family.csv", index=False)
    exclusion_reasons(family).to_csv(RESULTS / "family_exclusions.csv", index=False)
    summary = summary_rows(family, n_placebo, len(extent))
    summary.to_csv(RESULTS / "family_summary.csv", index=False)
    logger.info(
        "family written: %d predictors, %d included", len(family), family["included_h2"].sum()
    )


if __name__ == "__main__":
    main()
