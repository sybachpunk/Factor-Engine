"""Point-in-time S&P 500 membership from the fja05680/sp500 dataset (MIT License).

The source file has one row per change date with the full member list from
that date on. Membership on any date is the latest snapshot on or before it.
"""
import io

import numpy as np
import pandas as pd


def parse_membership(csv_text: str) -> pd.DataFrame:
    """Long table: one row per (snapshot_date, ticker), tickers as published."""
    raw = pd.read_csv(io.StringIO(csv_text))
    raw["date"] = pd.to_datetime(raw["date"])
    long = (raw.assign(ticker=raw["tickers"].str.split(","))
               .explode("ticker")[["date", "ticker"]]
               .rename(columns={"date": "snapshot_date"}))
    long["ticker"] = long["ticker"].str.strip()
    long = long[long["ticker"] != ""]
    return long.sort_values(["snapshot_date", "ticker"]).reset_index(drop=True)


def month_ends(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="ME")


def members_on(membership: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """(date, ticker) for every member of the index on each requested date."""
    snapshots = np.sort(membership["snapshot_date"].unique())
    positions = np.searchsorted(snapshots, dates.to_numpy(), side="right") - 1
    by_snapshot = membership.groupby("snapshot_date")["ticker"].apply(list)
    rows = [
        (day, ticker)
        for day, position in zip(dates, positions) if position >= 0
        for ticker in by_snapshot[snapshots[position]]
    ]
    return pd.DataFrame(rows, columns=["date", "ticker"])


def coverage_by_year(monthly_members: pd.DataFrame, mapped_tickers: set[str] | None,
                     priced_years: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How much of each year's universe the free data actually covers.

    monthly_members: (date, ticker), with tickers already normalized.
    mapped_tickers:  tickers with a CIK, or None if EDGAR was not run.
    priced_years:    (ticker, year) pairs that have at least one price.

    Returns a per-year summary and the per-name list of what is missing.
    """
    members = monthly_members.assign(year=monthly_members["date"].dt.year)[["year", "ticker"]]
    members = members.drop_duplicates()
    priced = set(map(tuple, priced_years[["ticker", "year"]].itertuples(index=False)))
    members["has_prices"] = [(t, y) in priced for t, y in zip(members["ticker"], members["year"])]
    members["has_cik"] = (members["ticker"].isin(mapped_tickers) if mapped_tickers is not None
                          else np.nan)

    summary = members.groupby("year").agg(
        members=("ticker", "size"),
        with_prices=("has_prices", "sum"),
    )
    summary["price_loss_pct"] = 1 - summary["with_prices"] / summary["members"]
    if mapped_tickers is not None:
        summary["with_cik"] = members.groupby("year")["has_cik"].sum()
        summary["cik_loss_pct"] = 1 - summary["with_cik"] / summary["members"]
        complete = members["has_prices"] & members["has_cik"].astype(bool)
        summary["usable"] = complete.groupby(members["year"]).sum()
        summary["usable_loss_pct"] = 1 - summary["usable"] / summary["members"]

    missing = members[~members["has_prices"] | (members["has_cik"] == False)]  # noqa: E712
    return summary.reset_index(), missing.sort_values(["year", "ticker"]).reset_index(drop=True)
