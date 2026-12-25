"""Input checks shared by the estimators in this package.

Every public estimator calls these at its boundary so bad input fails loudly and with a
specific message, instead of producing a quietly wrong number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from csa.errors import FrequencyError, StatsInputError

FloatArray = NDArray[np.float64]


def check_periods_per_year(periods_per_year: float) -> float:
    """Return periods_per_year as a float; raise FrequencyError unless positive and finite."""
    try:
        value = float(periods_per_year)
    except (TypeError, ValueError) as exc:
        raise FrequencyError(
            f"periods_per_year must be a number, got {periods_per_year!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise FrequencyError(f"periods_per_year must be positive and finite, got {value}")
    return value


def check_unit_interval(value: float, name: str) -> float:
    """Return value as a float if it lies strictly inside (0, 1), else raise StatsInputError."""
    v = float(value)
    if not math.isfinite(v) or not 0.0 < v < 1.0:
        raise StatsInputError(f"{name} must lie strictly between 0 and 1, got {value!r}")
    return v


def check_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Return value if it is an integer >= minimum, else raise StatsInputError."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise StatsInputError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def as_vector(x: ArrayLike, name: str, min_obs: int) -> FloatArray:
    """Convert to a 1-D float array; reject empty, too short, non-finite or wrongly shaped input."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise StatsInputError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise StatsInputError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    if arr.size < min_obs:
        raise StatsInputError(f"{name} has {arr.size} observations, need at least {min_obs}")
    return arr


def as_matrix(x: ArrayLike, name: str, min_obs: int) -> FloatArray:
    """Convert to a (T, K) float array with T >= min_obs rows, K >= 1 columns and no NaNs."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise StatsInputError(f"{name} must be two-dimensional (T x K), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise StatsInputError(f"{name} is empty, shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise StatsInputError(f"{name} contains NaN or infinite values")
    if arr.shape[0] < min_obs:
        raise StatsInputError(f"{name} has {arr.shape[0]} rows, need at least {min_obs}")
    return arr


def check_pvalues(p: ArrayLike) -> FloatArray:
    """Return p-values as a 1-D float array; reject empty input, NaNs and values outside [0, 1]."""
    arr = as_vector(p, "pvalues", min_obs=1)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise StatsInputError("pvalues must lie in [0, 1]")
    return arr


def check_names(names: Sequence[str], expected: int, what: str) -> tuple[str, ...]:
    """Return names as a tuple, checking the count and that they are unique."""
    out = tuple(str(n) for n in names)
    if len(out) != expected or len(set(out)) != len(out):
        raise StatsInputError(f"{what}: need {expected} unique names, got {len(out)}")
    return out


def make_rng(rng: np.random.Generator | int) -> np.random.Generator:
    """Return a numpy Generator from a Generator or an integer seed. Global state is never used."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, bool) or not isinstance(rng, int | np.integer):
        raise StatsInputError(f"rng must be a numpy Generator or an integer seed, got {rng!r}")
    return np.random.default_rng(int(rng))


Alternative = Literal["two-sided", "greater", "less"]
Distribution = Literal["normal", "t"]


def check_test_options(alternative: str, distribution: str) -> None:
    """Raise StatsInputError unless alternative and distribution are among the allowed values."""
    if alternative not in ("two-sided", "greater", "less"):
        raise StatsInputError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )
    if distribution not in ("normal", "t"):
        raise StatsInputError(f"distribution must be 'normal' or 't', got {distribution!r}")


def p_values_from_t(
    t: ArrayLike, alternative: str, distribution: str, df: float | None = None
) -> FloatArray:
    """P-values for t-statistics. 'greater' tests mean > 0, 'less' mean < 0.

    distribution 'normal' ignores df; 't' needs df > 0 (typically T - 1 for a mean).
    """
    check_test_options(alternative, distribution)
    arr = np.asarray(t, dtype=np.float64)
    if distribution == "normal":
        dist: Any = stats.norm
    else:
        if df is None or not math.isfinite(df) or df <= 0:
            raise StatsInputError(f"the t distribution needs positive df, got {df!r}")
        dist = stats.t(df)
    if alternative == "greater":
        out = dist.sf(arr)
    elif alternative == "less":
        out = dist.cdf(arr)
    else:
        out = 2.0 * dist.sf(np.abs(arr))
    return np.asarray(out, dtype=np.float64)


def p_value_from_t(t: float, alternative: str, distribution: str, df: float | None = None) -> float:
    """Scalar version of p_values_from_t."""
    return float(p_values_from_t(t, alternative, distribution, df))
