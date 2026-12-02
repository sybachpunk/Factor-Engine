"""Kenneth French Data Library: official Fama-French five factors and momentum.

The CSVs hold a monthly block first, then an annual block, with values in
percent and -99.99 / -999 for missing data.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .http import cached_download, http_get_bytes

MISSING = {-99.99, -999.0}
COLUMN_NAMES = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RMW": "rmw",
                "CMA": "cma", "RF": "rf", "Mom": "mom"}


def parse_french_csv(text: str) -> pd.DataFrame:
    """First data block of a French CSV, as decimals indexed by period-end date.

    Handles monthly (YYYYMM) and daily (YYYYMMDD) blocks.
    """
    lines = text.splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.strip().startswith(","))
    columns = [c.strip() for c in lines[header_at].split(",")[1:]]
    records = []
    for line in lines[header_at + 1:]:
        fields = [f.strip() for f in line.split(",")]
        if not fields[0].isdigit() or len(fields[0]) not in (6, 8):
            break
        records.append((fields[0], [float(v) for v in fields[1:len(columns) + 1]]))
    if not records:
        raise ValueError("No data rows found after the header")
    stamps = [r[0] for r in records]
    if len(stamps[0]) == 6:
        index = pd.to_datetime(stamps, format="%Y%m") + pd.offsets.MonthEnd(0)
    else:
        index = pd.to_datetime(stamps, format="%Y%m%d")
    values = np.array([r[1] for r in records])
    values = np.where(np.isin(values, list(MISSING)), np.nan, values) / 100.0
    frame = pd.DataFrame(values, index=index, columns=[COLUMN_NAMES.get(c, c.lower()) for c in columns])
    frame.index.name = "date"
    return frame


def read_zipped_csv(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        return archive.read(name).decode("latin-1")


def load_french_monthly(cache_dir: Path, five_factor_url: str, momentum_url: str,
                        http_get=http_get_bytes, refresh: bool = False) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RMW, CMA, RF and Mom, joined on month end."""
    five = cached_download(five_factor_url, cache_dir / "ff5_monthly.zip", http_get, refresh)
    mom = cached_download(momentum_url, cache_dir / "mom_monthly.zip", http_get, refresh)
    return parse_french_csv(read_zipped_csv(five)).join(
        parse_french_csv(read_zipped_csv(mom)), how="inner")
