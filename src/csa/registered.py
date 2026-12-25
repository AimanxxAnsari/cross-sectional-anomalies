"""The registered specification from PREREGISTRATION.md, in one place.

Every pipeline step reads its test settings from REGISTERED so the code cannot quietly drift from
the document. Changing a value here after the pre-registration is public is a deviation and must
be logged in the deviations table of PREREGISTRATION.md.
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class RegisteredSpec:
    """Test settings fixed by the pre-registration. Rates are monthly; levels are probabilities."""

    periods_per_year: int = 12
    alternative: Literal["greater"] = "greater"
    distribution: Literal["t"] = "t"
    fdr_q: float = 0.05
    primary_correction: Literal["by"] = "by"
    min_post_publication_months: int = 60
    approximate_below_months: int = 120
    romano_wolf_n_boot: int = 10_000
    holdout_n_boot: int = 10_000
    holdout_block_length: int = 3
    seed: int = 20261225
    decay_min_obs: int = 12
    h4_cov_type: Literal["HC3"] = "HC3"
    first_holdout_month: pd.Period = pd.Period("2024-01", freq="M")  # noqa: RUF009
    last_holdout_month: pd.Period = pd.Period("2025-12", freq="M")  # noqa: RUF009


REGISTERED = RegisteredSpec()
