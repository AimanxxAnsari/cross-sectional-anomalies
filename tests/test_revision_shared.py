"""Known-answer tests for csa.revision, on synthetic data only."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csa.errors import SchemaError, StatsInputError
from csa.revision import (
    alpha_row,
    family_table,
    load_factors,
    mean_row,
    parse_monthly,
    post_publication_wide,
    survivors,
    windows_for,
)
from csa.revision.factors import FF5_FILE, MOM_FILE

FF5_CSV = """This file was created using the 202611 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RMW,CMA,RF
200001,  -4.74,   4.43,  -1.89,  -6.29,   4.73,   0.41
200002,   2.45,  18.37,  -9.81, -18.70,  -0.48,   0.43
200003,   5.20,  -15.6,   8.13,  11.88,  -1.48,   0.47

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
  2000, -17.60,  -3.11,  44.88,  13.57,  42.57,   5.89
"""

MOM_CSV = """This file was created using the 202611 CRSP database.

Missing data are indicated by -99.99 or -999.

,Mom
200001,   1.82
200002,  18.41
200003,  -6.72

Annual Factors:
,Mom
  2000,  17.9
"""


def _zip(path: Path, text: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(path.stem.replace("_CSV", "") + ".csv", text)


def test_parse_monthly_reads_only_the_monthly_block_in_decimals() -> None:
    df = parse_monthly(FF5_CSV)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(df) == 3
    assert df.index[0] == pd.Period("2000-01", freq="M")
    assert df.loc[pd.Period("2000-02", freq="M"), "SMB"] == pytest.approx(0.1837)


def test_parse_monthly_rejects_a_file_without_a_header() -> None:
    with pytest.raises(SchemaError):
        parse_monthly("no header here\n200001,1.0\n")


def test_load_factors_joins_momentum(tmp_path: Path) -> None:
    _zip(tmp_path / FF5_FILE, FF5_CSV)
    _zip(tmp_path / MOM_FILE, MOM_CSV)
    f = load_factors(tmp_path)
    assert "Mom" in f and len(f) == 3
    assert f.loc[pd.Period("2000-03", freq="M"), "Mom"] == pytest.approx(-0.0672)


def test_load_factors_drops_the_holdout_months(tmp_path: Path) -> None:
    def later(text: str) -> str:
        return text.replace("200002", "202312").replace("200003", "202401")

    _zip(tmp_path / FF5_FILE, later(FF5_CSV))
    _zip(tmp_path / MOM_FILE, later(MOM_CSV))
    assert load_factors(tmp_path).index.max() == pd.Period("2023-12", freq="M")


def test_mean_row_matches_a_hand_computed_t_without_autocorrelation() -> None:
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0.01, 0.02, 600))
    row = mean_row(x)
    assert row["estimate_bps"] == pytest.approx(x.mean() * 1e4)
    # with white noise the HAC se is close to the iid se
    assert row["se_bps"] == pytest.approx(x.std(ddof=0) / np.sqrt(600) * 1e4, rel=0.1)
    assert row["n_months"] == 600


def test_alpha_row_recovers_a_known_alpha() -> None:
    rng = np.random.default_rng(2)
    idx = pd.period_range("1990-01", periods=480, freq="M")
    mkt = pd.Series(rng.normal(0.005, 0.04, 480), index=idx)
    y = pd.Series(0.004 + 0.5 * mkt.to_numpy() + rng.normal(0, 0.001, 480), index=idx)
    row = alpha_row(y, mkt.to_frame("Mkt-RF"))
    assert row["estimate_bps"] == pytest.approx(40.0, abs=1.0)
    assert row["n_months"] == 480


def test_family_table_corrects_and_lists_short_series() -> None:
    rng = np.random.default_rng(3)
    idx = pd.period_range("1990-01", periods=200, freq="M")
    wide = pd.DataFrame(
        {
            "strong": rng.normal(0.02, 0.02, 200),
            "null": rng.normal(0.0, 0.02, 200),
            "short": [np.nan] * 150 + list(rng.normal(0.02, 0.02, 50)),
        },
        index=idx,
    )
    table = family_table(wide)
    assert set(table["signalname"]) == {"strong", "null"}
    assert table.attrs["excluded"] == ["short"]
    assert survivors(table) == ["strong"]
    assert {"p_by", "p_bh", "p_holm", "reject_by"} <= set(table.columns)


def test_family_table_refuses_when_nothing_is_long_enough() -> None:
    wide = pd.DataFrame({"a": np.ones(10)})
    with pytest.raises(StatsInputError):
        family_table(wide)


def test_windows_and_post_publication_with_a_shift() -> None:
    family = pd.DataFrame({"signalname": ["A"], "year": [2000], "sample_end_year": [1995]})
    idx = pd.period_range("1999-01", "2003-12", freq="M")
    long = pd.DataFrame(
        {
            "anomaly": "A",
            "date": idx.to_timestamp(how="end").normalize(),
            "ret": 0.01,
            "month": idx,
        }
    )
    base = post_publication_wide(long, windows_for(["A"], family))
    shifted = post_publication_wide(long, windows_for(["A"], family, publication_shift_years=2))
    assert base.index[0] == pd.Period("2001-01", freq="M")
    assert shifted.index[0] == pd.Period("2003-01", freq="M")
    with pytest.raises(StatsInputError):
        windows_for(["A"], family, publication_shift_years=-1)


def test_lags_default_is_the_registered_rule_and_can_be_overridden() -> None:
    from csa.stats.newey_west import default_lags

    rng = np.random.default_rng(7)
    idx = pd.period_range("2000-01", periods=200, freq="M")
    shocks = rng.normal(0.002, 0.03, 201)
    y = pd.Series(shocks[1:] + 0.6 * shocks[:-1], index=idx)
    f = pd.DataFrame({"Mkt-RF": rng.normal(0.005, 0.04, 200)}, index=idx)
    rule = default_lags(200)
    assert mean_row(y) == mean_row(y, lags=rule)
    assert alpha_row(y, f) == alpha_row(y, f, lags=rule)
    # with zero lags the standard error is the plain sd (divisor n) over root n
    plain = float(y.std(ddof=0)) / np.sqrt(200) * 1e4
    assert np.isclose(mean_row(y, lags=0)["se_bps"], plain)
    # positive autocorrelation means more lags give a larger standard error here
    assert mean_row(y, lags=4)["se_bps"] > mean_row(y, lags=0)["se_bps"]
    assert alpha_row(y, f, lags=0)["estimate_bps"] == alpha_row(y, f)["estimate_bps"]
