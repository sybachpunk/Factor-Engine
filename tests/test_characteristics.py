import numpy as np
import pandas as pd
import pytest

from factors.signals import fundamentals
from factors.signals.characteristics import (add_scores, build_characteristics, coverage_table,
                                             price_characteristics)

MONTHS = pd.date_range("2020-01-31", "2022-12-31", freq="ME")


def month_end_prices(ticker, closes, adj=None):
    """One trading row per month (the last business day), no splits."""
    days = [m - pd.offsets.BDay(0) if m.weekday() < 5 else m - pd.offsets.BDay(1) for m in MONTHS]
    adj = closes if adj is None else adj
    return pd.DataFrame({"date": days[:len(closes)], "ticker": ticker, "close": closes,
                         "adj_close": adj, "volume": 1.0, "split": 1.0})


def fact(metric, period_end, filed, value):
    return {"ticker": "AAA", "metric": metric, "period_end": pd.Timestamp(period_end),
            "filed_date": pd.Timestamp(filed), "value": float(value)}


PIT_FACTS = pd.DataFrame([
    fact("EntityCommonStockSharesOutstanding", "2020-12-31", "2021-02-20", 1000),
    fact("EntityCommonStockSharesOutstanding", "2021-09-30", "2021-10-29", 2000),  # post-split count
    fact("StockholdersEquity", "2019-12-31", "2020-02-20", 35000),
    fact("StockholdersEquity", "2020-12-31", "2021-02-20", 40000),
    fact("Assets", "2019-12-31", "2020-02-20", 80000),
    fact("Assets", "2020-12-31", "2021-02-20", 100000),
    fact("Revenues:annual", "2019-12-31", "2020-02-20", 50000),
    fact("CostOfRevenue:annual", "2019-12-31", "2020-02-20", 25000),
    fact("Revenues:annual", "2020-12-31", "2021-02-20", 60000),
    fact("CostOfRevenue:annual", "2020-12-31", "2021-02-20", 30000),
    fact("SellingGeneralAndAdministrativeExpense:annual", "2020-12-31", "2021-02-20", 10000),
    fact("InterestExpense:annual", "2020-12-31", "2021-02-20", 2000),
    fact("NetIncomeLoss:annual", "2020-12-31", "2021-02-20", 8000),
    fact("NetCashProvidedByUsedInOperatingActivities:annual", "2020-12-31", "2021-02-20", 12000),
    # The 2021 10-K repeats 2020 revenue as a comparative; it must not change anything.
    fact("Revenues:annual", "2020-12-31", "2022-02-20", 61000),
])


def aaa_prices():
    """Split-adjusted close is 50 throughout; a 2-for-1 split on 2021-06-15."""
    prices = month_end_prices("AAA", [50.0] * len(MONTHS))
    split_day = pd.DataFrame({"date": [pd.Timestamp("2021-06-15")], "ticker": "AAA", "close": 50.0,
                              "adj_close": 50.0, "volume": 1.0, "split": 2.0})
    return pd.concat([prices, split_day]).sort_values("date").reset_index(drop=True)


def aaa_panel():
    members = pd.DataFrame({"date": MONTHS, "ticker": "AAA"})
    return build_characteristics(members, aaa_prices(), PIT_FACTS).set_index("date")


# --- annual accounting panel ----------------------------------------------

def test_annual_panel_formulas():
    panel = fundamentals.annual_panel(PIT_FACTS).set_index("period_end")
    row = panel.loc["2020-12-31"]
    assert row["book_equity"] == 40000
    assert row["operating_profitability"] == pytest.approx((60000 - 30000 - 10000 - 2000) / 40000)
    assert row["investment"] == pytest.approx(100000 / 80000 - 1)
    assert row["gross_profitability"] == pytest.approx(30000 / 100000)
    assert row["accruals"] == pytest.approx((8000 - 12000) / 100000)
    assert row["filed_date"] == pd.Timestamp("2021-02-20")         # first report, not the 2022 comparative
    assert np.isnan(panel.loc["2019-12-31", "investment"])          # no prior year to grow from


def test_earnings_stability_uses_three_to_five_prior_years():
    roa = [0.10, 0.12, 0.08, 0.11, 0.05, 0.20]
    rows = []
    for year, r in zip(range(2015, 2021), roa):
        end, filed = f"{year}-12-31", f"{year + 1}-02-20"
        rows += [fact("Assets", end, filed, 1000), fact("NetIncomeLoss:annual", end, filed, 1000 * r)]
    panel = fundamentals.annual_panel(pd.DataFrame(rows)).set_index("period_end")["earnings_stability"]
    assert np.isnan(panel.loc["2016-12-31"])                         # only two years so far
    assert panel.loc["2017-12-31"] == pytest.approx(-np.std(roa[:3], ddof=1))
    assert panel.loc["2020-12-31"] == pytest.approx(-np.std(roa[1:6], ddof=1))   # last five


def test_negative_book_equity_gives_no_ratio():
    facts = PIT_FACTS.copy()
    facts.loc[(facts.metric == "StockholdersEquity") & (facts.period_end == "2020-12-31"), "value"] = -5
    row = fundamentals.annual_panel(facts).set_index("period_end").loc["2020-12-31"]
    assert np.isnan(row["operating_profitability"])


def test_split_factor_counts_only_later_splits():
    splits = pd.DataFrame({"ticker": ["AAA", "AAA"], "date": pd.to_datetime(["2021-06-15", "2022-06-15"]),
                           "split": [2.0, 3.0]})
    factors = fundamentals.split_factor_after(
        splits, pd.Series(["AAA", "AAA", "AAA", "ZZZ"]),
        pd.Series(pd.to_datetime(["2020-12-31", "2021-09-30", "2022-09-30", "2020-01-01"])))
    assert list(factors) == [6.0, 3.0, 1.0, 1.0]


# --- monthly panel ----------------------------------------------------------

def test_market_cap_is_consistent_across_a_split():
    panel = aaa_panel()
    # True cap is 100,000 throughout: 1,000 shares at $100 before the split, 2,000 at $50 after.
    assert np.isnan(panel.loc["2021-01-31", "market_cap"])          # no share count public yet
    for month in ["2021-03-31", "2021-07-31", "2021-11-30"]:
        assert panel.loc[month, "market_cap"] == pytest.approx(100_000)


def test_fundamentals_wait_for_filing_date_and_lag():
    panel = aaa_panel()
    # 2019 report (filed 2020-02-20) is the latest public one until the 2020 report on 2021-02-20.
    assert panel.loc["2021-01-31", "operating_profitability"] == pytest.approx(25000 / 35000)
    assert panel.loc["2021-02-28", "operating_profitability"] == pytest.approx(0.45)
    assert panel.loc["2021-03-31", "book_to_market"] == pytest.approx(40000 / 100_000)


def test_stale_fundamentals_are_dropped():
    panel = aaa_panel()
    # Fiscal 2020 ended 2020-12-31; 18 months later it is too old to use.
    assert panel.loc["2022-06-30", "investment"] == pytest.approx(0.25)
    assert np.isnan(panel.loc["2022-08-31", "investment"])


def test_momentum_skips_the_latest_month():
    adj = 100 * 1.01 ** np.arange(14)
    adj[13] *= 1.5                                                  # a jump in the latest month
    prices = month_end_prices("BBB", list(adj))
    panel = price_characteristics(prices).set_index(["date", "ticker"])
    assert panel.loc[(MONTHS[13], "BBB"), "momentum"] == pytest.approx(1.01 ** 11 - 1)
    assert panel.loc[(MONTHS[12], "BBB"), "next_return"] == pytest.approx(1.01 * 1.5 - 1)


def test_returns_do_not_span_a_missing_month():
    prices = month_end_prices("CCC", [10.0, 11.0, 12.0, 13.0]).drop(index=2)
    panel = price_characteristics(prices).set_index(["date", "ticker"])
    assert np.isnan(panel.loc[(MONTHS[3], "CCC"), "ret"])


def test_prices_only_panel_still_builds():
    members = pd.DataFrame({"date": MONTHS[:14], "ticker": "BBB"})
    panel = build_characteristics(members, month_end_prices("BBB", list(100 * 1.01 ** np.arange(14))))
    assert panel["momentum"].notna().sum() == 2
    assert panel["book_to_market"].isna().all()


# --- scores and coverage ----------------------------------------------------

def test_scores_are_bounded_and_missing_is_neutral():
    rng = np.random.default_rng(0)
    panel = pd.DataFrame({"date": pd.Timestamp("2021-01-31"), "ticker": [f"T{i}" for i in range(200)],
                          "momentum": np.r_[rng.normal(size=199), np.nan]})
    scored = add_scores(panel, ["momentum"])
    assert scored["momentum_rank"].between(-1, 1).all()
    assert scored["momentum_rank"].iloc[-1] == 0 and scored["momentum_z"].iloc[-1] == 0


def test_coverage_table_counts_per_year():
    panel = pd.DataFrame({"date": pd.to_datetime(["2021-01-31"] * 3 + ["2021-02-28"] * 3),
                          "ticker": ["A", "B", "C"] * 2,
                          "momentum": [1, np.nan, 1, 1, 1, 1], "market_cap": np.nan,
                          "book_to_market": np.nan, "operating_profitability": np.nan,
                          "investment": np.nan, "gross_profitability": np.nan, "accruals": np.nan,
                          "earnings_stability": np.nan, "quality": np.nan})
    row = coverage_table(panel).iloc[0]
    assert (row["year"], row["members"], row["momentum"], row["market_cap"]) == (2021, 3, 2, 0)
