"""Power and size analysis for the pre-registration, on synthetic data only.

Writes results/power_prereg.csv and results/size_prereg.csv, using the registered test: one-sided,
Newey-West t against a Student t reference. The family size is the upper bound of 212 predictors
until the inclusion rules fix the real count; power for a smaller family is slightly higher.
"""

import itertools
from pathlib import Path

import pandas as pd

from csa.stats import simulate_power
from csa.stats.size import nw_size_study

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "power_prereg.csv"
SIZE_OUT = RESULTS / "size_prereg.csv"
FAMILY = 212
N_TRUE = 21  # about 10% of the family carries a real effect in the alternative
SEED = 20261225
N_SIMS = 200


def main() -> None:
    rows = []
    grid = itertools.product([24, 120, 240], [0.25, 0.5, 1.0], [0.0, 0.3], ["by", "bh"])
    for months, sharpe, corr, proc in grid:
        r = simulate_power(
            n_months=months,
            n_anomalies=FAMILY,
            n_true=N_TRUE,
            annual_sharpe=sharpe,
            correlation=corr,
            procedure=proc,
            q=0.05,
            n_sims=N_SIMS,
            seed=SEED,
            alternative="greater",
            distribution="t",
        )
        rows.append(
            {
                "months": months,
                "annual_sharpe": sharpe,
                "correlation": corr,
                "procedure": proc,
                "detection_rate": r.detection_rate,
                "realised_fdr": r.realised_fdr,
                "fwer": r.fwer,
            }
        )
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")
    sizes = nw_size_study(
        sample_sizes=(24, 60, 120, 240), n_sims=20_000, alternative="greater", seed=SEED
    )
    pd.DataFrame([vars(r) for r in sizes]).to_csv(SIZE_OUT, index=False)
    print(f"wrote {SIZE_OUT}")


if __name__ == "__main__":
    main()
