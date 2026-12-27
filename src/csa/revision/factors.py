"""Fama-French five factors plus momentum, from Kenneth French's data library.

The files are downloaded by scripts/revision_download_french.py, checked against
data/manifest_french.json and never committed. The CSVs give monthly returns in percent with
YYYYMM dates; this module returns decimals indexed by monthly Period.

CAPM uses Mkt-RF. The six-factor model uses Mkt-RF, SMB, HML, RMW, CMA and Mom. Long-short
anomaly returns are already excess returns (zero-cost), so RF is not subtracted from them.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from csa.data.config import REPO_ROOT
from csa.errors import SchemaError

FRENCH_DIR = REPO_ROOT / "data" / "raw" / "french"
FF5_FILE = "F-F_Research_Data_5_Factors_2x3_CSV.zip"
MOM_FILE = "F-F_Momentum_Factor_CSV.zip"
CAPM = ("Mkt-RF",)
SIX = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
PERCENT = 100.0
LAST_MONTH = pd.Period("2023-12", freq="M")  # the holdout starts the month after


def _csv_text(path: Path) -> str:
    """The single CSV inside a French zip, as text."""
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise SchemaError(f"{path.name} should hold one CSV, found {names}")
        return zf.read(names[0]).decode("latin-1")


def parse_monthly(text: str) -> pd.DataFrame:
    """The monthly block of a French CSV: rows whose first field is a YYYYMM date.

    The files have a text preamble, a header row starting with a comma, the monthly rows,
    then an annual block whose dates have only four digits; that block is ignored.
    """
    lines = text.splitlines()
    header_at = next((i for i, ln in enumerate(lines) if ln.startswith(",")), None)
    if header_at is None:
        raise SchemaError("no header row found in the French CSV")
    cols = [c.strip() for c in lines[header_at].split(",")[1:]]
    rows = []
    for ln in lines[header_at + 1 :]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break
        rows.append([parts[0], *parts[1 : len(cols) + 1]])
    if not rows:
        raise SchemaError("no monthly rows found in the French CSV")
    df = pd.DataFrame(rows, columns=["yyyymm", *cols])
    df.index = pd.PeriodIndex(pd.to_datetime(df.pop("yyyymm"), format="%Y%m"), freq="M")
    return df.astype(float) / PERCENT


def load_factors(directory: Path = FRENCH_DIR) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RMW, CMA, RF and Mom as decimals, on common months to 2023-12.

    Later months are dropped on read, so no revision check can use a holdout-period factor.
    """
    ff5 = parse_monthly(_csv_text(directory / FF5_FILE))
    mom = parse_monthly(_csv_text(directory / MOM_FILE))
    mom.columns = ["Mom"]
    out = ff5.join(mom, how="inner")
    missing = [c for c in SIX if c not in out]
    if missing:
        raise SchemaError(f"factor columns missing: {missing}")
    return out.loc[out.index <= LAST_MONTH]
