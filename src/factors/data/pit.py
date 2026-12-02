import duckdb
import pandas as pd
from pandas.tseries.offsets import BDay

RESULT_COLUMNS = ["date", "ticker", "metric", "value"]

# Keep, per (ticker, metric), only facts that move knowledge forward: within one
# filing the most recent period wins, and a later filing counts only if its
# period is at least as recent as anything filed before it. This drops the
# prior-year comparatives every 10-K repeats, while keeping amendments and
# restatements of the latest period.
KNOWLEDGE_SQL = """
WITH per_filing AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY ticker, metric, filed_date
        ORDER BY period_end DESC, value_order DESC) AS position
    FROM facts
), latest AS (
    SELECT * EXCLUDE (position) FROM per_filing WHERE position = 1
), with_prior AS (
    SELECT *, MAX(period_end) OVER (
        PARTITION BY ticker, metric ORDER BY filed_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_max_end
    FROM latest
)
SELECT * EXCLUDE (prior_max_end) FROM with_prior
WHERE prior_max_end IS NULL OR period_end >= prior_max_end
"""


def asof_characteristics(facts: pd.DataFrame, dates: pd.DataFrame,
                         lag_business_days: int = 1) -> pd.DataFrame:
    """Return, for each (date, ticker, metric), the latest fact the market could have seen.

    A fact becomes usable ``lag_business_days`` business days after its filed date.
    The default of one day covers filings accepted after the close, which the
    market cannot trade on until the next session.

    ``facts`` needs columns ticker, metric, filed_date, value, and optionally
    period_end. With period_end, stale comparatives are ignored (see
    KNOWLEDGE_SQL) and the result also reports each value's period_end.
    ``dates`` needs columns date, ticker. Every requested (date, ticker) gets one
    row per metric known for that ticker; the value is NaN until a fact is usable.
    """
    has_period = "period_end" in facts.columns
    columns = RESULT_COLUMNS + (["period_end"] if has_period else [])
    if facts.empty or dates.empty:
        return pd.DataFrame(columns=columns)

    usable = facts[["ticker", "metric", "filed_date", "value"]
                   + (["period_end"] if has_period else [])].copy()
    usable["filed_date"] = pd.to_datetime(usable["filed_date"])
    if has_period:
        usable["period_end"] = pd.to_datetime(usable["period_end"])
        usable["value_order"] = range(len(usable))   # later rows win exact ties
    requests = dates[["date", "ticker"]].copy()
    requests["date"] = pd.to_datetime(requests["date"])

    con = duckdb.connect()
    try:
        con.register("facts", usable)
        available = con.execute(KNOWLEDGE_SQL).df() if has_period else usable
        available = available.assign(
            available_date=pd.to_datetime(available["filed_date"]) + BDay(lag_business_days))
        con.register("available", available)
        con.register("dates", requests)
        period_select = ", f.period_end" if has_period else ""
        result = con.execute(
            f"""
            WITH requests AS (
                SELECT d.date, d.ticker, m.metric
                FROM dates d
                JOIN (SELECT DISTINCT ticker, metric FROM available) m USING (ticker)
            )
            SELECT r.date, r.ticker, r.metric, f.value{period_select}
            FROM requests r
            ASOF LEFT JOIN available f
              ON r.ticker = f.ticker
             AND r.metric = f.metric
             AND r.date >= f.available_date
            ORDER BY r.ticker, r.metric, r.date
            """
        ).df()
    finally:
        con.close()
    return result[columns]
