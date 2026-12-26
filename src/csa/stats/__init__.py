"""Statistical inference for anomaly returns: HAC, alphas, multiple testing, bootstrap, decay.

Everything takes periods_per_year explicitly (12 for monthly data). Bad input raises
csa.errors.StatsInputError or FrequencyError.
"""

from csa.stats.alphas import FactorAlpha, factor_alpha
from csa.stats.bootstrap import (
    PooledMeanBootstrap,
    RomanoWolfResult,
    block_bootstrap_indices,
    default_block_length,
    pooled_mean_bootstrap,
    romano_wolf,
)
from csa.stats.decay import (
    DecayEstimate,
    DecayResult,
    estimate_decay,
    label_windows,
    windows_frame,
    windows_from_years,
)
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
from csa.stats.shrinkage import ShrinkageResult, fit_hyperparameters, shrink
from csa.stats.size import SizeResult, nw_size_study

__all__ = [
    "Adjustment",
    "DecayEstimate",
    "DecayResult",
    "DeflatedSharpe",
    "FactorAlpha",
    "NeweyWestMean",
    "PooledMeanBootstrap",
    "PowerResult",
    "RomanoWolfResult",
    "SharpeRatio",
    "ShrinkageResult",
    "SizeResult",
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
    "fit_hyperparameters",
    "holm",
    "label_windows",
    "newey_west_matrix",
    "newey_west_mean",
    "nw_size_study",
    "pooled_mean_bootstrap",
    "probabilistic_sharpe_ratio",
    "romano_wolf",
    "sharpe_ratio",
    "shrink",
    "simulate_power",
    "windows_frame",
    "windows_from_years",
]
