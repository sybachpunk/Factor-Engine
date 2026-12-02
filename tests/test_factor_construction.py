import numpy as np
import pandas as pd
import pytest

from factors.factors import (build_factors, replication_table, six_portfolios, terciles,
                             with_december_book_to_market)

MONTHS = pd.date_range("2020-01-31", "2021-12-31", freq="ME")


def synthetic_panel(n=60, seed=0, planted="book_to_market", premium=0.01):
    """Random characteristics; next_return pays ``premium`` to the top 30% of
    ``planted`` and charges it to the bottom 30% (or to small caps for 'size')."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in MONTHS:
        frame = pd.DataFrame({
            "date": date, "ticker": [f"T{i:02d}" for i in range(n)],
            "market_cap": rng.lognormal(10, 1, n),
            "book_to_market": rng.uniform(0.1, 2, n),
            "operating_profitability": rng.normal(0.2, 0.1, n),
            "investment": rng.normal(0.05, 0.1, n),
            "momentum": rng.normal(0.1, 0.3, n),
        })
        if planted == "size":
            frame["next_return"] = np.where(frame["market_cap"] <= frame["market_cap"].median(), premium, 0.0)
        else:
            bucket = terciles(frame[planted])
            frame["next_return"] = np.select([bucket == "H", bucket == "L"], [premium, -premium], 0.0)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


RF = pd.Series(0.001, index=MONTHS + pd.offsets.MonthEnd(1))


def test_tercile_breakpoints():
    buckets = terciles(pd.Series(np.arange(10.0)))
    assert list(buckets) == ["L"] * 3 + ["N"] * 4 + ["H"] * 3


@pytest.mark.parametrize("planted, factor, sign", [
    ("book_to_market", "hml", 1), ("operating_profitability", "rmw", 1),
    ("investment", "cma", -1), ("momentum", "mom", 1),
])
def test_planted_premium_is_recovered_exactly(planted, factor, sign):
    built = build_factors(synthetic_panel(planted=planted), RF, annual=False)
    assert built.returns[factor].dropna().to_numpy() == pytest.approx(sign * 0.02)


def test_small_minus_big_recovers_size_premium():
    built = build_factors(synthetic_panel(planted="size"), RF, annual=False)
    assert built.returns["smb"].dropna().to_numpy() == pytest.approx(0.01)
    assert built.returns["hml"].dropna().abs().max() < 1e-12      # no value premium planted


def test_market_is_value_weighted_minus_risk_free():
    panel = pd.DataFrame({"date": MONTHS[0], "ticker": ["A", "B"], "market_cap": [1.0, 3.0],
                          "next_return": [0.04, 0.0], "book_to_market": np.nan,
                          "operating_profitability": np.nan, "investment": np.nan, "momentum": np.nan})
    built = build_factors(panel, RF, annual=False)
    label = pd.Timestamp("2020-02-29")                              # earned in the following month
    assert built.returns.loc[label, "mkt_rf"] == pytest.approx(0.25 * 0.04 - 0.001)
    assert built.methods["hml"].startswith("not built")


def test_june_sort_is_held_until_next_june():
    months = pd.date_range("2020-06-30", "2021-05-31", freq="ME")
    rows = []
    for date in months:
        june_rank = np.arange(20.0)
        rank = june_rank if date.month == 6 else june_rank[::-1]   # characteristic flips after June
        june_bucket = terciles(pd.Series(june_rank))
        rows.append(pd.DataFrame({
            "date": date, "ticker": [f"T{i:02d}" for i in range(20)],
            "market_cap": np.where(np.arange(20) % 2 == 0, 1.0, 2.0),
            "book_to_market": rank,
            "next_return": np.select([june_bucket == "H", june_bucket == "L"], [0.01, -0.01], 0.0),
        }))
    panel = pd.concat(rows, ignore_index=True)
    held = six_portfolios(panel, "book_to_market", annual=True)
    resorted = six_portfolios(panel, "book_to_market", annual=False)
    held_hml = (held[("S", "H")] + held[("B", "H")] - held[("S", "L")] - held[("B", "L")]) / 2
    resorted_hml = (resorted[("S", "H")] + resorted[("B", "H")]
                    - resorted[("S", "L")] - resorted[("B", "L")]) / 2
    assert held_hml.to_numpy() == pytest.approx(0.02)
    assert resorted_hml.iloc[1:].to_numpy() == pytest.approx(-0.02)


def test_december_book_to_market_uses_prior_december_cap():
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2020-12-31", "2021-06-30"]), "ticker": "A",
        "market_cap": [100.0, 200.0], "book_to_market": [0.5, 0.25],   # book is 50 both times
    })
    june = with_december_book_to_market(panel).set_index("date").loc["2021-06-30"]
    assert june["book_to_market"] == pytest.approx(50 / 100)


def test_stand_ins_without_market_caps_are_labelled():
    panel = synthetic_panel(planted="momentum").assign(market_cap=np.nan)
    built = build_factors(panel, RF, annual=True)
    assert built.returns["mom"].dropna().to_numpy() == pytest.approx(0.02)
    assert "stand-in" in built.methods["mom"] and "stand-in" in built.methods["mkt_rf"]
    assert built.returns["smb"].isna().all()


def test_replication_summary_sentence_is_computed_and_honest():
    from factors.report import replication_summary
    table = pd.DataFrame({
        "factor": ["mkt_rf", "smb", "mom"], "months": [200, 0, 190],
        "correlation": [0.981, np.nan, 0.854], "start": ["2008-02", None, "2009-01"],
        "end": ["2026-09", None, "2026-09"],
        "method": ["equal-weighted stand-in", "not built", "equal-weighted 1x3 stand-in"],
    })
    summary = replication_summary(table)
    assert summary["corr_mkt_rf"] == "0.98" and "corr_smb" not in summary
    # Each factor carries its own sample period; momentum starts later than the market.
    assert summary["replication_result"] == (
        "correlations of market 0.98 (2008-02 to 2026-09, 200 months), momentum 0.85 "
        "(2009-01 to 2026-09, 190 months), using equal-weighted stand-ins until SEC filings "
        "are loaded; size not built yet")


def test_replication_table_uses_overlap_only():
    index = pd.date_range("2010-01-31", periods=36, freq="ME")
    official = pd.DataFrame({"hml": np.sin(np.arange(36))}, index=index)
    ours = pd.DataFrame({"hml": official["hml"].iloc[6:] * 2}, index=index)
    row = replication_table(ours, official, {"hml": "test"}).set_index("factor").loc["hml"]
    assert row["months"] == 30
    assert row["correlation"] == pytest.approx(1.0)
    assert row["ours_vol_annual"] == pytest.approx(2 * row["official_vol_annual"])
