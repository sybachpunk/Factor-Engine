import pandas as pd

from factors.data.pit import asof_characteristics


def lookup(result, ticker, metric, date):
    row = result[(result.ticker == ticker) & (result.metric == metric)
                 & (result.date == pd.Timestamp(date))]
    assert len(row) == 1
    return row["value"].iloc[0]


def test_filing_after_date_is_invisible():
    facts = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "metric": ["assets", "assets"],
        "filed_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "value": [100.0, 120.0],
    })
    dates = pd.DataFrame({"date": pd.to_datetime(["2024-01-15", "2024-01-31"]),
                          "ticker": ["AAA", "AAA"]})
    result = asof_characteristics(facts, dates)
    assert (result["value"] == 100.0).all()


def test_fact_is_invisible_on_its_filed_date_and_visible_next_business_day():
    facts = pd.DataFrame({"ticker": ["AAA"], "metric": ["assets"],
                          "filed_date": pd.to_datetime(["2024-01-05"]),  # a Friday
                          "value": [100.0]})
    dates = pd.DataFrame({"date": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-08"]),
                          "ticker": ["AAA"] * 3})
    result = asof_characteristics(facts, dates)
    assert pd.isna(lookup(result, "AAA", "assets", "2024-01-05"))
    assert pd.isna(lookup(result, "AAA", "assets", "2024-01-06"))   # Saturday
    assert lookup(result, "AAA", "assets", "2024-01-08") == 100.0   # Monday


def test_each_metric_keeps_its_own_latest_value():
    facts = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA"],
        "metric": ["assets", "equity", "assets"],
        "filed_date": pd.to_datetime(["2024-01-01", "2024-01-10", "2024-03-01"]),
        "value": [100.0, 40.0, 130.0],
    })
    dates = pd.DataFrame({"date": pd.to_datetime(["2024-01-31"]), "ticker": ["AAA"]})
    result = asof_characteristics(facts, dates)
    assert len(result) == 2
    assert lookup(result, "AAA", "assets", "2024-01-31") == 100.0
    assert lookup(result, "AAA", "equity", "2024-01-31") == 40.0


def annual_reports():
    """Each 10-K repeats last year's figure as a comparative, filed the same day."""
    return pd.DataFrame({
        "ticker": ["AAA"] * 4,
        "metric": ["assets"] * 4,
        "filed_date": pd.to_datetime(["2010-02-20", "2011-02-20", "2011-02-20", "2011-06-01"]),
        "period_end": pd.to_datetime(["2009-12-31", "2010-12-31", "2009-12-31", "2009-12-31"]),
        "value": [100.0, 120.0, 101.0, 102.0],   # 2011-06: a late restatement of 2009
    })


def test_comparative_period_in_a_later_filing_is_ignored():
    dates = pd.DataFrame({"date": pd.to_datetime(["2011-03-31", "2011-07-31"]),
                          "ticker": ["AAA", "AAA"]})
    result = asof_characteristics(annual_reports(), dates)
    assert lookup(result, "AAA", "assets", "2011-03-31") == 120.0
    # The restated 2009 figure must not replace the newer 2010 figure
    assert lookup(result, "AAA", "assets", "2011-07-31") == 120.0
    assert (result["period_end"] == pd.Timestamp("2010-12-31")).all()


def test_amendment_of_latest_period_replaces_original():
    facts = pd.DataFrame({
        "ticker": ["AAA", "AAA"], "metric": ["assets", "assets"],
        "filed_date": pd.to_datetime(["2011-02-20", "2011-05-01"]),     # 10-K, then 10-K/A
        "period_end": pd.to_datetime(["2010-12-31", "2010-12-31"]),
        "value": [120.0, 118.0],
    })
    dates = pd.DataFrame({"date": pd.to_datetime(["2011-04-29", "2011-05-31"]),
                          "ticker": ["AAA", "AAA"]})
    result = asof_characteristics(facts, dates)
    assert lookup(result, "AAA", "assets", "2011-04-29") == 120.0
    assert lookup(result, "AAA", "assets", "2011-05-31") == 118.0


def test_tickers_do_not_leak_into_each_other():
    facts = pd.DataFrame({"ticker": ["AAA", "BBB"], "metric": ["assets", "assets"],
                          "filed_date": pd.to_datetime(["2024-01-01", "2024-01-20"]),
                          "value": [100.0, 999.0]})
    dates = pd.DataFrame({"date": pd.to_datetime(["2024-01-15", "2024-01-15"]),
                          "ticker": ["AAA", "BBB"]})
    result = asof_characteristics(facts, dates)
    assert lookup(result, "AAA", "assets", "2024-01-15") == 100.0
    assert pd.isna(lookup(result, "BBB", "assets", "2024-01-15"))
