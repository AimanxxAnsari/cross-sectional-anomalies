"""Errors for the cost rebuild, kept in the package family from csa.errors."""

from csa.errors import CSAError


class CostInputError(CSAError):
    """Bad input to the membership, turnover or validation code."""


class UnsupportedRuleError(CostInputError):
    """A signal uses a portfolio rule this rebuild cannot reproduce from the public panel."""
