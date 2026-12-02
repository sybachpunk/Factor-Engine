"""Monthly stock characteristics for index members, using only data public at each month end.

Columns produced per (date, ticker), where date is a month end:
  ret, next_return         this month's and next month's total return
  market_cap, size         price times split-consistent shares; size = log(market_cap)
  book_to_market           latest annual book equity / current market cap
  operating_profitability  latest annual (Fama-French RMW definition)
  investment               latest annual total asset growth (Fama-French CMA definition)
  momentum                 return from month end t-12 to t-1 (skips the latest month)
  gross_profitability, accruals, earnings_stability   quality inputs
  quality                  the original composite (signals.quality)

Deviations from Fama-French, by design: book-to-market uses the current market
cap rather than last December's (the "timely" variant), and fundamentals update
monthly as filings arrive instead of once each June. Fundamentals whose fiscal
period ended more than ``max_staleness_months`` ago are dropped.
"""
import numpy as np
import pandas as pd

from ..data.pit import asof_characteristics
from . import fundamentals
from .quality import quality_score
from .transforms import grouped_rank, grouped_zscore

SCORED = ["size", "book_to_market", "operating_profitability", "investment", "momentum", "quality"]
COVERAGE_COLUMNS = ["market_cap", "book_to_market", "operating_profitability", "investment",
                    "momentum", "gross_profitability", "accruals", "earnings_stability", "quality"]


def monthly_prices(daily: pd.DataFrame) -> pd.DataFrame:
    """Wide month-end tables (dates x tickers) of close and adj_close.

    A month is present only if the ticker traded in it; gaps stay NaN so that
    returns never silently span a missing month.
    """
    frame = daily.assign(month=daily["date"] + pd.offsets.MonthEnd(0))
    last = frame.sort_values("date").groupby(["month", "ticker"]).last()
    grid = pd.date_range(last.index.get_level_values("month").min(),
                         last.index.get_level_values("month").max(), freq="ME")
    close = last["close"].unstack("ticker").reindex(grid)
    adj = last["adj_close"].unstack("ticker").reindex(grid)
    return pd.concat({"close": close, "adj_close": adj}, axis=1)


def price_characteristics(daily: pd.DataFrame) -> pd.DataFrame:
    """Long (date, ticker, close, ret, next_return, momentum)."""
    wide = monthly_prices(daily)
    adj = wide["adj_close"]
    ret = adj / adj.shift(1) - 1
    stacked = pd.DataFrame({
        "close": wide["close"].stack(),
        "ret": ret.stack(),
        "next_return": ret.shift(-1).stack(),
        "momentum": (adj.shift(1) / adj.shift(12) - 1).stack(),
    }, columns=["close", "ret", "next_return", "momentum"])
    stacked.index.names = ["date", "ticker"]
    return stacked.reset_index()


def _asof_wide(facts: pd.DataFrame, requests: pd.DataFrame, lag_business_days: int,
               max_staleness_months: int) -> pd.DataFrame:
    """As-of join, drop stale periods, pivot to one column per metric (+ period ends)."""
    joined = asof_characteristics(facts, requests, lag_business_days)
    if joined.empty:
        return pd.DataFrame(columns=["date", "ticker"])
    cutoff = joined["date"] - pd.DateOffset(months=max_staleness_months)
    joined.loc[joined["period_end"] < cutoff, "value"] = np.nan
    values = joined.pivot_table(index=["date", "ticker"], columns="metric", values="value",
                                aggfunc="first", dropna=False)
    ends = joined.pivot_table(index=["date", "ticker"], columns="metric", values="period_end",
                              aggfunc="first", dropna=False).add_suffix("__end")
    return values.join(ends).reset_index()


def build_characteristics(members: pd.DataFrame, daily_prices: pd.DataFrame,
                          pit_facts: pd.DataFrame | None = None, lag_business_days: int = 1,
                          max_staleness_months: int = 18) -> pd.DataFrame:
    """Characteristics for each (month end, member). Fundamentals are NaN without pit_facts."""
    panel = members[["date", "ticker"]].merge(price_characteristics(daily_prices),
                                              on=["date", "ticker"], how="left")
    for column in ["market_cap"] + fundamentals.ANNUAL_CHARACTERISTICS:
        panel[column] = np.nan

    if pit_facts is not None and not pit_facts.empty:
        requests = panel[["date", "ticker"]]

        shares_facts = pit_facts[pit_facts["metric"].isin(fundamentals.SHARE_METRICS)]
        shares = _asof_wide(shares_facts, requests, lag_business_days, max_staleness_months)
        if not shares.empty:
            for metric in fundamentals.SHARE_METRICS:
                if metric not in shares:
                    shares[metric] = np.nan
                    shares[metric + "__end"] = pd.NaT
            # Prefer whichever share count is more recent.
            dei_newer = (shares["EntityCommonStockSharesOutstanding__end"]
                         >= shares["CommonStockSharesOutstanding__end"].fillna(pd.Timestamp.min))
            use_dei = dei_newer & shares["EntityCommonStockSharesOutstanding"].notna()
            shares["shares"] = np.where(use_dei, shares["EntityCommonStockSharesOutstanding"],
                                        shares["CommonStockSharesOutstanding"])
            shares["shares_asof"] = np.where(use_dei, shares["EntityCommonStockSharesOutstanding__end"],
                                             shares["CommonStockSharesOutstanding__end"])
            panel = panel.merge(shares[["date", "ticker", "shares", "shares_asof"]],
                                on=["date", "ticker"], how="left")
            splits = daily_prices.loc[daily_prices["split"] != 1.0, ["ticker", "date", "split"]]
            known = panel["shares"].notna()
            factor = np.ones(len(panel))
            factor[known.to_numpy()] = fundamentals.split_factor_after(
                splits, panel.loc[known, "ticker"], panel.loc[known, "shares_asof"])
            panel["market_cap"] = panel["close"] * panel["shares"] * factor
            panel = panel.drop(columns=["shares", "shares_asof"])

        annual = fundamentals.annual_panel(pit_facts)
        annual_facts = fundamentals.to_pit_facts(annual, fundamentals.ANNUAL_CHARACTERISTICS)
        wide = _asof_wide(annual_facts, requests, lag_business_days, max_staleness_months)
        if not wide.empty:
            present = [c for c in fundamentals.ANNUAL_CHARACTERISTICS if c in wide]
            panel = panel.drop(columns=present).merge(
                wide[["date", "ticker"] + present], on=["date", "ticker"], how="left")

    cap = panel["market_cap"].where(panel["market_cap"] > 0)
    panel["size"] = np.log(cap)
    panel["book_to_market"] = panel["book_equity"].where(panel["book_equity"] > 0) / cap
    panel["quality"] = quality_score(panel)
    columns = (["date", "ticker", "ret", "next_return", "market_cap", "size"]
               + ["book_to_market", "operating_profitability", "investment", "momentum",
                  "gross_profitability", "accruals", "earnings_stability", "quality"])
    return panel[columns].sort_values(["date", "ticker"]).reset_index(drop=True)


def add_scores(panel: pd.DataFrame, columns=SCORED) -> pd.DataFrame:
    """Per month: winsorize at 1%/99%, then add <col>_rank in [-1, 1] and <col>_z.

    Missing values score 0 (neutral); keep the raw column to tell them apart.
    """
    scored = panel.copy()
    for column in columns:
        scored[f"{column}_rank"] = grouped_rank(scored[column], scored["date"]).fillna(0.0)
        scored[f"{column}_z"] = grouped_zscore(scored[column], scored["date"])
    return scored


def coverage_table(panel: pd.DataFrame, columns=COVERAGE_COLUMNS) -> pd.DataFrame:
    """Per year: average monthly count of members and of stocks with each characteristic."""
    counts = panel.groupby("date").agg(
        members=("ticker", "size"), **{c: (c, "count") for c in columns})
    by_year = counts.groupby(counts.index.year).mean().round(0).astype(int)
    by_year.index.name = "year"
    return by_year.reset_index()
