"""Sector labels from SEC SIC codes.

The SIC code comes from each company's EDGAR submissions record. It is the
company's current code, not a point-in-time history; companies rarely change it.
"""
import tomllib
from pathlib import Path
from typing import Iterable

import pandas as pd

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
UNKNOWN = "Unknown"


def load_sector_rules(path: Path) -> list[tuple[str, int, int]]:
    rules = tomllib.loads(path.read_text(encoding="utf-8"))["rules"]
    return [(r["sector"], int(r["low"]), int(r["high"])) for r in rules]


def sic_to_sector(sic, rules: list[tuple[str, int, int]]) -> str:
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return UNKNOWN
    for sector, low, high in rules:
        if low <= code <= high:
            return sector
    return "Other"


def fetch_sic_codes(client, ciks: Iterable[int], cache_path: Path, log=print) -> pd.DataFrame:
    """cik, sic, sic_description for each CIK; only CIKs not already cached are requested."""
    cached = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(
        columns=["cik", "sic", "sic_description"])
    wanted = sorted(set(int(c) for c in ciks) - set(cached["cik"].astype(int)))
    rows = []
    for i, cik in enumerate(wanted, 1):
        record = client.get_json(SUBMISSIONS_URL.format(cik=cik))
        rows.append({"cik": cik, "sic": record.get("sic") or None,
                     "sic_description": record.get("sicDescription") or None})
        if i % 100 == 0:
            log(f"sectors: {i}/{len(wanted)} SIC codes fetched")
    if rows:
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(cache_path, index=False)
    return cached[cached["cik"].astype(int).isin(set(int(c) for c in ciks))].reset_index(drop=True)


def ticker_sectors(mapping: pd.DataFrame, sic: pd.DataFrame,
                   rules: list[tuple[str, int, int]]) -> pd.DataFrame:
    """ticker, cik, sic, sector."""
    out = mapping[["ticker", "cik"]].merge(sic, on="cik", how="left")
    out["sector"] = out["sic"].map(lambda code: sic_to_sector(code, rules))
    return out[["ticker", "cik", "sic", "sector"]]
