"""One small family of exceptions for the whole package.

Everything raised on purpose inherits from CSAError, which is a ValueError, so callers can catch
the family or one specific case. Add a new subclass here rather than raising a bare ValueError.
"""


class CSAError(ValueError):
    """Base class for every error this package raises on purpose."""


# Data
class DataError(CSAError):
    """Something is wrong with input data or its files."""


class ChecksumMismatchError(DataError):
    """A downloaded or cached file does not match the checksum pinned in the manifest."""


class SchemaError(DataError):
    """A table is missing columns, has the wrong types, or has an unexpected layout."""


class HoldoutLockedError(DataError):
    """A request reached into the sealed holdout period without an explicit, logged unlock."""


# Statistics
class StatsInputError(CSAError):
    """Bad input to an estimator: empty or too short a series, NaNs, wrong shape, bad parameter."""


class FrequencyError(StatsInputError):
    """The data frequency is missing, unknown, or does not match what the estimator expects."""


# v2 forward, revision and international checks
class AccessLogError(DataError):
    """A locked v2 loader could not write its audit log line, so it returned nothing."""


class InsufficientForwardMonthsError(DataError):
    """A look asked for more balanced forward months than the file holds. Nothing was logged."""


class MissingSignalError(DataError):
    """A requested signal or factor is not in the file."""
