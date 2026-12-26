"""Exploratory empirical Bayes shrinkage of anomaly means. NOT pre-registered.

Reads only CSVs in results/. The families are the 208 gross post-publication means (h2_gross)
and the two net-of-cost families (h3_net_primary, h3_net_secondary), each shrunk on its own.
Writes results/exploratory_shrinkage.csv (one row per family and signal) and
results/exploratory_shrinkage_summary.csv (one row per family). Units: basis points per month.
The model ignores correlation between anomalies, so P(mu > 0) is overconfident.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from csa.stats import shrink

RESULTS = Path(__file__).resolve().parent.parent / "results"
LABEL = "EXPLORATORY (not pre-registered)"
THRESHOLD = 0.95
FAMILIES = {
    "gross": "h2_gross.csv",
    "net_primary": "h3_net_primary.csv",
    "net_secondary": "h3_net_secondary.csv",
}


def shrink_family(name: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Shrink one family. Input needs signalname, mean_bps, se_bps; returns rows and a summary."""
    res = shrink(frame["mean_bps"].to_numpy(), frame["se_bps"].to_numpy())
    rows = pd.DataFrame(
        {
            "family": name,
            "signalname": frame["signalname"].to_numpy(),
            "raw_mean_bps": res.observed,
            "se_bps": res.se,
            "posterior_mean_bps": res.posterior_mean,
            "posterior_sd_bps": res.posterior_sd,
            "prob_mu_positive": res.prob_positive,
            "weight": res.weight,
            "label": LABEL,
        }
    )
    summary: dict[str, object] = {
        "family": name,
        "n_signals": len(frame),
        "mu0_bps": res.mu0,
        "tau_bps": res.tau,
        "n_prob_above_0.95": int(np.sum(res.prob_positive > THRESHOLD)),
        "mean_weight": float(np.mean(res.weight)),
        "label": LABEL,
    }
    return rows, summary


def main() -> None:
    all_rows = []
    summaries = []
    for name, fname in FAMILIES.items():
        frame = pd.read_csv(RESULTS / fname)
        rows, summary = shrink_family(name, frame)
        if name == "gross":
            by = frame.set_index("signalname")["survives"]
            kept = rows.set_index("signalname").loc[by[by].index, "prob_mu_positive"]
            summary["n_by_survivors"] = len(kept)
            summary["n_by_survivors_prob_above_0.95"] = int((kept > THRESHOLD).sum())
        all_rows.append(rows)
        summaries.append(summary)
    pd.concat(all_rows).to_csv(RESULTS / "exploratory_shrinkage.csv", index=False)
    out = pd.DataFrame(summaries)
    for col in ("n_by_survivors", "n_by_survivors_prob_above_0.95"):
        out[col] = out[col].astype("Int64")  # keeps counts as integers despite the blanks
    out.to_csv(RESULTS / "exploratory_shrinkage_summary.csv", index=False)
    print(out.drop(columns="label").to_string(index=False))
    all_df = pd.concat(all_rows)
    print(all_df[all_df.signalname == "ShortInterest"].drop(columns="label").to_string(index=False))


if __name__ == "__main__":
    main()
