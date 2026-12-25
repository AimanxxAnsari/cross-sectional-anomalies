"""Multiple-testing adjustments for a family of p-values.

Benjamini-Hochberg (BH) controls the false discovery rate at q when the tests are independent
or positively dependent (PRDS). Benjamini-Yekutieli (BY) controls it under any dependence, at
the cost of a harmonic-sum penalty. Bonferroni and Holm control the familywise error rate and
are included as references. Adjusted p-values are capped at 1; a hypothesis is rejected when
its adjusted p-value is at most q.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from csa.errors import StatsInputError
from csa.stats._checks import FloatArray, check_pvalues, check_unit_interval

Method = Literal["bonferroni", "holm", "bh", "by"]


@dataclass(frozen=True)
class Adjustment:
    """Adjusted p-values and rejection decisions, in the order of the input p-values."""

    method: str
    q: float
    pvalues: FloatArray
    adjusted: FloatArray
    reject: np.ndarray  # bool array, True where the null is rejected at level q

    @property
    def n_rejections(self) -> int:
        return int(self.reject.sum())


def _step_up(p: FloatArray, scale: float) -> FloatArray:
    """BH-type adjusted p-values: min over j >= i of scale * m * p_(j) / j on sorted p."""
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m * scale / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    return out


def _bonferroni(p: FloatArray) -> FloatArray:
    return np.minimum(p * p.size, 1.0)


def _holm(p: FloatArray) -> FloatArray:
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(stepped, 1.0)
    return out


def _bh(p: FloatArray) -> FloatArray:
    return _step_up(p, 1.0)


def _by(p: FloatArray) -> FloatArray:
    harmonic = float(np.sum(1.0 / np.arange(1, p.size + 1)))
    return _step_up(p, harmonic)


_METHODS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "bonferroni": _bonferroni,
    "holm": _holm,
    "bh": _bh,
    "by": _by,
}


def adjust_pvalues(pvalues: ArrayLike, q: float = 0.05, method: Method = "bh") -> Adjustment:
    """Adjust a family of p-values and decide rejections at level q.

    Inputs: pvalues, 1-D values in [0, 1] (no NaNs); q in (0, 1); method one of
    "bonferroni", "holm", "bh", "by". Output: an Adjustment aligned with the input order.
    """
    p = check_pvalues(pvalues)
    level = check_unit_interval(q, "q")
    if method not in _METHODS:
        raise StatsInputError(f"unknown method {method!r}, choose from {sorted(_METHODS)}")
    adjusted = _METHODS[method](p)
    return Adjustment(method, level, p, adjusted, adjusted <= level)


def bonferroni(pvalues: ArrayLike, q: float = 0.05) -> Adjustment:
    """Bonferroni adjustment (familywise error control, valid under any dependence)."""
    return adjust_pvalues(pvalues, q, "bonferroni")


def holm(pvalues: ArrayLike, q: float = 0.05) -> Adjustment:
    """Holm step-down adjustment (familywise error control, valid under any dependence)."""
    return adjust_pvalues(pvalues, q, "holm")


def benjamini_hochberg(pvalues: ArrayLike, q: float = 0.05) -> Adjustment:
    """Benjamini-Hochberg adjustment (FDR control under independence or positive dependence)."""
    return adjust_pvalues(pvalues, q, "bh")


def benjamini_yekutieli(pvalues: ArrayLike, q: float = 0.05) -> Adjustment:
    """Benjamini-Yekutieli adjustment (FDR control under arbitrary dependence)."""
    return adjust_pvalues(pvalues, q, "by")
