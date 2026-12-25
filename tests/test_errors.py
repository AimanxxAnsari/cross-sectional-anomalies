from csa import errors


def test_every_error_is_a_value_error() -> None:
    for name in [
        "DataError",
        "ChecksumMismatchError",
        "SchemaError",
        "HoldoutLockedError",
        "StatsInputError",
        "FrequencyError",
    ]:
        cls = getattr(errors, name)
        assert issubclass(cls, errors.CSAError)
        assert issubclass(cls, ValueError)
