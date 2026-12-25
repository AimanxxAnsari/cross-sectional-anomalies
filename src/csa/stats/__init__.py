"""Statistical inference for anomaly returns: HAC, alphas, multiple testing, bootstrap, decay.

Everything takes periods_per_year explicitly (12 for monthly data). Bad input raises
csa.errors.StatsInputError or FrequencyError.
"""

from csa.stats.alphas import FactorAlpha, factor_alpha
from csa.stats.bootstrap import (
    RomanoWolfResult,
    block_bootstrap_indices,
    default_block_length,
    romano_wolf,
)
from csa.stats.decay import DecayEstimate, DecayResult, estimate_decay, label_windows
from csa.stats.fdr import (
    Adjustment,
    adjust_pvalues,
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    holm,
)
from csa.stats.newey_west import (
    NeweyWestMean,
    default_lags,
    newey_west_matrix,
    newey_west_mean,
)
from csa.stats.power import PowerResult, simulate_power
from csa.stats.sharpe import (
    DeflatedSharpe,
    SharpeRatio,
    annualise_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)

__all__ = [
    "Adjustment",
    "DecayEstimate",
    "DecayResult",
    "DeflatedSharpe",
    "FactorAlpha",
    "NeweyWestMean",
    "PowerResult",
    "RomanoWolfResult",
    "SharpeRatio",
    "adjust_pvalues",
    "annualise_sharpe",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "block_bootstrap_indices",
    "bonferroni",
    "default_block_length",
    "default_lags",
    "deflated_sharpe_ratio",
    "estimate_decay",
    "expected_max_sharpe",
    "factor_alpha",
    "holm",
    "label_windows",
    "newey_west_matrix",
    "newey_west_mean",
    "probabilistic_sharpe_ratio",
    "romano_wolf",
    "sharpe_ratio",
    "simulate_power",
]
