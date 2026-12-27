"""Post-registration revision round: shared panel, inference and factor helpers.

Nothing in this package is part of a registered test. It reads returns only through the
locked loader, so no month from 2024 on is ever used.
"""

from csa.revision.factors import CAPM, SIX, load_factors, parse_monthly
from csa.revision.inference import (
    add_corrections,
    alpha_row,
    family_table,
    mean_row,
    nan_row,
    survivors,
)
from csa.revision.panel import (
    LAST_MONTH,
    labelled,
    load_family,
    load_long,
    post_publication_wide,
    windows_for,
)

__all__ = [
    "CAPM",
    "LAST_MONTH",
    "SIX",
    "add_corrections",
    "alpha_row",
    "family_table",
    "labelled",
    "load_factors",
    "load_family",
    "load_long",
    "mean_row",
    "nan_row",
    "parse_monthly",
    "post_publication_wide",
    "survivors",
    "windows_for",
]
