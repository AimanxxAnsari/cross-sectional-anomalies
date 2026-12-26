"""Family construction and metadata-only extents, on small synthetic tables."""

import datetime as dt
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from csa.data import TableSchema, read_ports_meta, read_signal_extent
from csa.data.family import (
    build_family,
    exclusion_reasons,
    read_signaldoc_predictors,
    window_month_counts,
)
from csa.errors import SchemaError, StatsInputError


def month_ends(start: str, end: str) -> pd.Series:
    return pd.Series(pd.period_range(start, end, freq="M").to_timestamp(how="end").normalize())


def write_ports(
    path: Path, spans: dict[str, tuple[str, str]], last_trading_day: bool = False
) -> None:
    rows = []
    for name, (a, b) in spans.items():
        for d in month_ends(a, b):
            if last_trading_day and d.weekday() >= 5:
                d = d - pd.Timedelta(days=d.weekday() - 4)  # step back to Friday
            for port in ("01", "LS"):
                rows.append((name, port, d.date(), 1.5))
    df = pd.DataFrame(rows, columns=["signalname", "port", "date", "ret"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)


def test_extent_counts_holdout_months_without_returning_rows(tmp_path: Path) -> None:
    path = tmp_path / "p.parquet"
    write_ports(path, {"A": ("2020-01", "2025-12"), "B": ("2020-01", "2023-01")})
    ext = read_signal_extent(path).set_index("signal")
    assert ext.loc["A", "n_months"] == 48
    assert ext.loc["A", "n_holdout_months"] == 24
    assert bool(ext.loc["A", "has_holdout_months"])
    assert ext.loc["B", "n_holdout_months"] == 0
    assert not bool(ext.loc["B", "has_holdout_months"])
    assert ext.loc["B", "last_month_pre_holdout"] == pd.Timestamp("2023-01-31")
    assert "ret" not in ext.columns


def test_extent_ignores_months_after_holdout_and_other_ports(tmp_path: Path) -> None:
    path = tmp_path / "p.parquet"
    write_ports(path, {"A": ("2023-01", "2026-06")})
    ext = read_signal_extent(path).set_index("signal")
    assert ext.loc["A", "n_holdout_months"] == 24
    assert ext.loc["A", "n_months"] == 12


def test_parquet_date32_and_last_trading_day_are_snapped(tmp_path: Path) -> None:
    path = tmp_path / "p.parquet"
    write_ports(path, {"A": ("2020-01", "2022-12")}, last_trading_day=True)
    meta = read_ports_meta(path, columns=("signalname", "port", "date"))
    assert (meta["date"] == meta["date"] + pd.offsets.MonthEnd(0)).all()
    assert meta["date"].dt.to_period("M").nunique() == 36


def test_snap_can_be_switched_off(tmp_path: Path) -> None:
    path = tmp_path / "p.parquet"
    df = pd.DataFrame({"signalname": ["A"], "port": ["LS"], "date": [dt.date(2020, 1, 30)]})
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
    schema = TableSchema(snap_to_month_end=False)
    with pytest.raises(SchemaError):
        read_ports_meta(path, schema=schema, columns=("signalname", "port", "date"))


def test_window_counts_follow_the_year_convention() -> None:
    dates = month_ends("2000-01", "2025-12")
    ins, post_s, post_p = window_month_counts(dates, sample_end_year=2005, publication_year=2008)
    assert ins == 6 * 12  # 2000-01 to 2005-12
    assert post_s == 3 * 12  # 2006-01 to 2008-12
    assert post_p == 15 * 12  # 2009-01 to 2023-12, holdout excluded


def test_window_counts_equal_years_and_gaps() -> None:
    dates = month_ends("2000-01", "2012-12").drop(index=[3, 4, 100])
    ins, post_s, post_p = window_month_counts(dates, 2005, 2005)
    assert post_s == 0
    assert ins == 72 - 2 and post_p == 84 - 1
    with pytest.raises(StatsInputError):
        window_month_counts(dates, 2006, 2005)


def tiny_doc(tmp_path: Path) -> Path:
    path = tmp_path / "SignalDoc.csv"
    cols = "Acronym,Cat.Signal,Predictability in OP,Cat.Form,Year,SampleStartYear,SampleEndYear"
    cols += ",Stock Weight,LS Quantile,Quantile Filter,Portfolio Period,Filter,Return,T-Stat\n"
    rows = [
        "P1,Predictor,1_clear,continuous,2005,1990,2000,EW,0.2,,12,,9.9,9.9\n",
        "P2,Predictor,2_likely,discrete,2015,2000,2010,VW,,,12,abs(prc)>5,9.9,9.9\n",
        "Size,Predictor,1_clear,continuous,2005,1990,2000,EW,0.2,,12,,9.9,9.9\n",
        "P4,Predictor,1_clear,continuous,2010,2000,2005,EW,0.2,,12,,9.9,9.9\n",
        "X1,Placebo,4_not,continuous,2000,1990,1995,EW,0.2,,12,,9.9,9.9\n",
    ]
    path.write_text(cols + "".join(rows), encoding="utf-8")
    return path


def test_build_family_on_tiny_signaldoc(tmp_path: Path) -> None:
    doc_path = tiny_doc(tmp_path)
    doc = read_signaldoc_predictors(doc_path)
    assert list(doc["signalname"]) == ["P1", "P2", "Size", "P4"]
    assert "Return" not in doc.columns and "T-Stat" not in doc.columns
    ports = tmp_path / "p.parquet"
    write_ports(
        ports,
        {
            "P1": ("1990-01", "2025-12"),
            "P2": ("2000-01", "2023-12"),
            "Size": ("1990-01", "2023-12"),
        },
    )
    ext = read_signal_extent(ports)
    meta = read_ports_meta(ports, columns=("signalname", "port", "date"))
    dates = meta.loc[meta["port"] == "LS", ["signalname", "date"]]
    fam = build_family(doc, ext, dates).set_index("signalname")
    assert fam.loc["P1", "n_post_publication_months"] == 18 * 12  # 2006 to 2023
    assert fam.loc["P1", "n_in_sample_months"] == 11 * 12
    assert fam.loc["P1", "n_post_sample_months"] == 5 * 12
    assert bool(fam.loc["P1", "has_holdout_months"]) and not bool(
        fam.loc["P2", "has_holdout_months"]
    )
    assert fam.loc["P2", "n_post_publication_months"] == 8 * 12  # 2016 to 2023
    assert bool(fam.loc["P2", "included_h2"]) and bool(fam.loc["P2", "flag_approximate"])
    assert not bool(fam.loc["P2", "included_net_candidate"])  # VW
    assert bool(fam.loc["P1", "included_net_candidate"])
    assert bool(fam.loc["Size", "included_h2"]) and not bool(
        fam.loc["Size", "included_net_candidate"]
    )
    assert not bool(fam.loc["P4", "in_ls_file"]) and not bool(fam.loc["P4", "included_h2"])
    reasons = exclusion_reasons(fam.reset_index()).set_index("signalname")["reason"]
    assert list(reasons.index) == ["P4"]
    assert "not in the LS" in reasons["P4"]
