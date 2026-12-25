"""Schema validation and coverage tests on synthetic tables."""

import numpy as np
import pandas as pd
import pytest

from csa.data import TableSchema, describe_coverage, validate_returns_table
from csa.errors import SchemaError


def make_table(
    rng: np.random.Generator, start: str = "2020-01", end: str = "2020-12"
) -> pd.DataFrame:
    dates = pd.period_range(start, end, freq="M").to_timestamp(how="end").normalize()
    rows = [(s, "LS", d) for s in ("A", "B") for d in dates]
    df = pd.DataFrame(rows, columns=["signalname", "port", "date"])
    df["ret"] = rng.normal(0.0, 0.02, len(df))
    return df


def test_valid_table_passes(rng: np.random.Generator) -> None:
    validate_returns_table(make_table(rng))


def test_missing_column(rng: np.random.Generator) -> None:
    with pytest.raises(SchemaError, match="missing required"):
        validate_returns_table(make_table(rng).drop(columns="ret"))


def test_duplicates(rng: np.random.Generator) -> None:
    df = make_table(rng)
    with pytest.raises(SchemaError, match="duplicate"):
        validate_returns_table(pd.concat([df, df.iloc[[0]]]))


def test_non_month_end(rng: np.random.Generator) -> None:
    df = make_table(rng)
    df.loc[0, "date"] = pd.Timestamp("2020-01-30")
    with pytest.raises(SchemaError, match="month-end"):
        validate_returns_table(df)


def test_inf_nan_and_dtypes(rng: np.random.Generator) -> None:
    df = make_table(rng)
    inf = df.copy()
    inf.loc[0, "ret"] = np.inf
    with pytest.raises(SchemaError, match="inf"):
        validate_returns_table(inf)
    nan = df.copy()
    nan.loc[0, "ret"] = np.nan
    with pytest.raises(SchemaError, match="NaN"):
        validate_returns_table(nan)
    validate_returns_table(nan, TableSchema(allow_nan_ret=True))
    text_dates = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))
    with pytest.raises(SchemaError, match="datetime64"):
        validate_returns_table(text_dates)
    with pytest.raises(SchemaError, match="empty"):
        validate_returns_table(df.iloc[0:0])


def test_custom_column_names(rng: np.random.Generator) -> None:
    df = make_table(rng).rename(columns={"signalname": "sig", "date": "d", "ret": "r"})
    validate_returns_table(df.drop(columns="port"), TableSchema("sig", "d", "r", port_col=None))


def test_coverage_is_metadata_only(rng: np.random.Generator) -> None:
    df = make_table(rng)
    df = df.drop(index=[3, 4])  # two missing months for signal A
    cov = describe_coverage(df)
    assert list(cov.columns) == [
        "signalname",
        "first_date",
        "last_date",
        "n_months",
        "n_missing_months",
    ]
    a = cov.set_index("signalname").loc["A"]
    assert a["n_months"] == 10
    assert a["n_missing_months"] == 2
    assert a["first_date"] == pd.Timestamp("2020-01-31")
    assert cov.set_index("signalname").loc["B", "n_missing_months"] == 0


def test_coverage_ignores_return_values(rng: np.random.Generator) -> None:
    df = make_table(rng)
    other = df.assign(ret=0.0)
    pd.testing.assert_frame_equal(describe_coverage(df), describe_coverage(other))


def test_validation_uses_only_chosen_port(rng: np.random.Generator) -> None:
    df = make_table(rng)
    other = df.assign(port="01")
    both = pd.concat([df, other])
    validate_returns_table(both)  # (signal, date) repeats across ports, unique within LS
    with pytest.raises(SchemaError, match="no rows for port"):
        validate_returns_table(both, TableSchema(port="05"))
    with pytest.raises(SchemaError, match="missing required"):
        validate_returns_table(df.drop(columns="port"))


def test_coverage_counts_one_port_only(rng: np.random.Generator) -> None:
    df = make_table(rng)
    both = pd.concat([df, df.assign(port="01")])
    assert describe_coverage(both)["n_months"].tolist() == [12, 12]
