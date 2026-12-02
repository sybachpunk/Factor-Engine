"""Annual accounting characteristics, each stamped with the date it became public.

Input is the point-in-time fact table from ``data.pipeline.load_pit_facts``:
ticker, metric, filed_date, period_end, value. Instant metrics are bare XBRL
tags (``Assets``); flows carry their period (``Revenues:annual``).

Every figure is used *as first reported*: later restatements are ignored, which
can only delay information, never leak it. A ratio's ``filed_date`` is the
latest filing date among its inputs, so it is unknown until all of them are.
"""
import numpy as np
import pandas as pd

# Concept -> XBRL tags in priority order (first one present wins).
INSTANT_CONCEPTS = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "preferred": ["PreferredStockValue"],
}
ANNUAL_CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "interest": ["InterestExpense"],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
SHARE_METRICS = ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"]
ANNUAL_CHARACTERISTICS = ["book_equity", "operating_profitability", "investment",
                          "gross_profitability", "accruals", "earnings_stability"]
STABILITY_YEARS, STABILITY_MIN_YEARS = 5, 3


def first_reported(facts: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, metric, period_end): the value from the earliest filing."""
    ordered = facts.sort_values(["filed_date"], kind="stable")
    return (ordered.groupby(["ticker", "metric", "period_end"], as_index=False, sort=False)
                   .first()[["ticker", "metric", "period_end", "filed_date", "value"]])


def _concepts(first: pd.DataFrame, concepts: dict[str, list[str]], suffix: str) -> pd.DataFrame:
    """Wide table on (ticker, period_end): each concept's value and filed date."""
    wanted = {f"{tag}{suffix}": (concept, rank)
              for concept, tags in concepts.items() for rank, tag in enumerate(tags)}
    rows = first[first["metric"].isin(wanted)].copy()
    rows["concept"] = rows["metric"].map(lambda m: wanted[m][0])
    rows["rank"] = rows["metric"].map(lambda m: wanted[m][1])
    best = (rows.sort_values("rank", kind="stable")
                .groupby(["ticker", "period_end", "concept"], as_index=False).first())
    values = best.pivot(index=["ticker", "period_end"], columns="concept", values="value")
    filed = best.pivot(index=["ticker", "period_end"], columns="concept", values="filed_date")
    values = values.reindex(columns=list(concepts))
    filed = filed.reindex(columns=list(concepts)).add_suffix("_filed")
    return values.join(filed)


def annual_panel(facts: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, fiscal year end) with the annual characteristics.

    book_equity              equity minus preferred stock
    operating_profitability  (revenue - COGS - SG&A - interest) / book equity  (Fama-French RMW)
    investment               total asset growth over the fiscal year            (Fama-French CMA)
    gross_profitability      (revenue - COGS) / total assets                    (Novy-Marx)
    accruals                 (net income - operating cash flow) / total assets  (Sloan)
    earnings_stability       minus the std. dev. of ROA over the last 3-5 fiscal years
    """
    first = first_reported(facts)
    flows = _concepts(first, ANNUAL_CONCEPTS, ":annual")
    flows = flows[flows[["revenue", "net_income"]].notna().any(axis=1)]   # fiscal year ends
    stocks = _concepts(first, INSTANT_CONCEPTS, "")
    panel = flows.join(stocks, how="left").reset_index()

    book = panel["equity"] - panel["preferred"].fillna(0.0)
    panel["book_equity"] = book
    positive_book = book.where(book > 0)
    expenses = panel[["cogs", "sga", "interest"]]
    operating_profit = panel["revenue"] - expenses.fillna(0.0).sum(axis=1)
    has_inputs = panel["revenue"].notna() & expenses.notna().any(axis=1)
    panel["operating_profitability"] = (operating_profit / positive_book).where(has_inputs)
    gross = panel["gross_profit"].fillna(panel["revenue"] - panel["cogs"])
    positive_assets = panel["assets"].where(panel["assets"] > 0)
    panel["gross_profitability"] = gross / positive_assets
    panel["accruals"] = (panel["net_income"] - panel["cfo"]) / positive_assets

    # Asset growth against the fiscal year end roughly one year earlier.
    prior = panel[["ticker", "period_end", "assets", "assets_filed"]].dropna(subset=["assets"])
    prior = prior.rename(columns={"period_end": "prior_end", "assets": "prior_assets",
                                  "assets_filed": "prior_assets_filed"})
    panel["target"] = panel["period_end"] - pd.Timedelta(days=365)
    panel = pd.merge_asof(panel.sort_values("target"), prior.sort_values("prior_end"),
                          left_on="target", right_on="prior_end", by="ticker",
                          direction="nearest", tolerance=pd.Timedelta(days=65))
    panel["investment"] = panel["assets"] / panel["prior_assets"].where(panel["prior_assets"] > 0) - 1

    # Earnings stability: minus the standard deviation of return on assets over the
    # last five fiscal years (at least three). Uses only this and earlier reports.
    panel = panel.sort_values(["ticker", "period_end"]).reset_index(drop=True)
    roa = panel["net_income"] / panel["assets"].where(panel["assets"] > 0)
    volatility = (roa.groupby(panel["ticker"])
                     .rolling(STABILITY_YEARS, min_periods=STABILITY_MIN_YEARS).std()
                     .reset_index(level=0, drop=True))
    panel["earnings_stability"] = -volatility

    filed_columns = [c for c in panel.columns if c.endswith("_filed")]
    panel["filed_date"] = panel[filed_columns].max(axis=1)
    return (panel[["ticker", "period_end", "filed_date"] + ANNUAL_CHARACTERISTICS]
            .sort_values(["ticker", "period_end"]).reset_index(drop=True))


def to_pit_facts(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Long (ticker, metric, filed_date, period_end, value) for the as-of join."""
    long = panel.melt(id_vars=["ticker", "period_end", "filed_date"], value_vars=columns,
                      var_name="metric", value_name="value")
    return long.dropna(subset=["value", "filed_date"])


def split_factor_after(splits: pd.DataFrame, tickers: pd.Series, dates: pd.Series) -> np.ndarray:
    """Product of split ratios strictly after each date, per ticker.

    ``splits``: ticker, date, split (ratio, 1.0 means none). Multiplying a share
    count as of ``date`` by this factor puts it on today's split-adjusted basis.
    """
    events = splits[splits["split"] != 1.0]
    factors = np.ones(len(tickers))
    if events.empty:
        return factors
    by_ticker = {t: g.sort_values("date") for t, g in events.groupby("ticker")}
    tickers, dates = tickers.to_numpy(), pd.to_datetime(dates).to_numpy()
    for i, (ticker, day) in enumerate(zip(tickers, dates)):
        group = by_ticker.get(ticker)
        if group is None:
            continue
        later = group["split"].to_numpy()[group["date"].to_numpy() > day]
        factors[i] = float(np.prod(later)) if later.size else 1.0
    return factors
