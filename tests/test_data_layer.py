"""Data-layer tests. No network: every source is a fixture or a fake."""
import io
import json
import zipfile

import pandas as pd
import pytest
import requests

from conftest import STUB_SEC_USER_AGENT
from factors.config import load_data_config
from factors.data import edgar, french, prices, universe
from factors.data.pipeline import Sources, build_data, load_pit_facts

MEMBERSHIP_CSV = (
    "date,tickers\n"
    '2008-01-02,"AAA,BBB,LEHMQ,BRK.B"\n'
    '2008-09-20,"AAA,BBB,BRK.B,CCC"\n'
)

COMPANY = {
    "cik": 1234,
    "facts": {
        "us-gaap": {
            "Assets": {"units": {"USD": [
                {"end": "2009-12-31", "val": 100, "form": "10-K", "filed": "2010-02-20",
                 "accn": "a1", "fy": 2009, "fp": "FY"},
                {"end": "2010-12-31", "val": 120, "form": "10-K", "filed": "2011-02-20",
                 "accn": "a2", "fy": 2010, "fp": "FY"},
                {"end": "2010-12-31", "val": 999, "form": "8-K", "filed": "2011-01-30",
                 "accn": "a3"},
            ]}},
            "Revenues": {"units": {"USD": [
                {"start": "2010-01-01", "end": "2010-12-31", "val": 50, "form": "10-K",
                 "filed": "2011-02-20", "accn": "a2"},
                {"start": "2010-10-01", "end": "2010-12-31", "val": 14, "form": "10-K",
                 "filed": "2011-02-20", "accn": "a2"},
                {"start": "2010-01-01", "end": "2010-06-30", "val": 24, "form": "10-Q",
                 "filed": "2010-08-01", "accn": "q2"},
            ]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            {"end": "2011-02-01", "val": 10, "form": "10-K", "filed": "2011-02-20", "accn": "a2"},
        ]}}},
    },
}
TAGS = ["us-gaap:Assets", "us-gaap:Revenues", "dei:EntityCommonStockSharesOutstanding"]
FORMS = ["10-K", "10-Q"]


FF5_CSV = """This file was created by CMPT_ME_BEME_OP_INV_RETS using the 202409 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
200801,   -6.36,   -0.97,    3.74,    1.85,    2.12,    0.21
200802,   -3.09,    0.23,   -0.95,    0.65,   -0.56,    0.13

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
  2008,  -38.34,    1.34,   -1.16,    2.13,    4.56,    1.60
"""
MOM_CSV = """This file was created using the 202409 CRSP database.
Missing data are indicated by -99.99 or -999.

,Mom
200801,   -99.99
200802,    3.00
"""


def zipped(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


# --- EDGAR ---------------------------------------------------------------

def test_extract_facts_keeps_filed_date_forms_and_period_type():
    rows = list(edgar.extract_facts(COMPANY, TAGS, FORMS))
    facts = edgar.facts_frame(rows)
    assert "8-K" not in set(facts["form"])
    assert set(facts["metric"]) == {"Assets", "Revenues:annual", "Revenues:quarter",
                                    "Revenues:other", "EntityCommonStockSharesOutstanding"}
    assert facts.loc[facts["accn"] == "a1", "filed"].iloc[0] == pd.Timestamp("2010-02-20")


def test_bulk_zip_reads_only_requested_companies(tmp_path):
    zip_path = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("CIK0000001234.json", json.dumps(COMPANY))
        archive.writestr("CIK0000009999.json", json.dumps({**COMPANY, "cik": 9999}))
    facts, missing = edgar.extract_from_bulk_zip(zip_path, [1234, 5555], TAGS, FORMS)
    assert set(facts["cik"]) == {1234}
    assert missing == [5555]


def test_ticker_map_normalizes_and_overrides():
    sec = {"0": {"cik_str": 1, "ticker": "BRK-B", "title": "x"},
           "1": {"cik_str": 2, "ticker": "AAA", "title": "y"}}
    overrides = pd.DataFrame({"ticker": ["AAA", "LEHMQ"], "cik": [22, 806085],
                              "source": ["checked", "checked"]})
    mapping = edgar.ticker_cik_map(sec, overrides).set_index("ticker")["cik"]
    assert mapping[edgar.normalize_ticker("brk.b")] == 1
    assert mapping["AAA"] == 22 and mapping["LEHMQ"] == 806085


def test_client_requires_contact_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(ValueError):
        edgar.EdgarClient()
    with pytest.raises(ValueError):
        edgar.EdgarClient(user_agent="no contact address")


class FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self.payload, self.headers = status, payload, headers or {}

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, headers, timeout, stream):
        self.calls.append((url, headers["User-Agent"]))
        return self.responses.pop(0)


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_client_rate_limits_and_retries_429():
    clock = FakeClock()
    session = FakeSession([FakeResponse(429, headers={"Retry-After": "3"}),
                           FakeResponse(200, {"ok": 1}), FakeResponse(200, {"ok": 2})])
    client = edgar.EdgarClient(STUB_SEC_USER_AGENT, rate_per_second=5,
                               session=session, sleep=clock.sleep, clock=clock.time)
    assert client.get_json("u1") == {"ok": 1}
    assert client.get_json("u2") == {"ok": 2}
    assert 3 in clock.sleeps                                   # honoured Retry-After
    assert all(ua == STUB_SEC_USER_AGENT for _, ua in session.calls)
    starts = []
    clock2 = FakeClock()
    client2 = edgar.EdgarClient(STUB_SEC_USER_AGENT, rate_per_second=5,
                                session=FakeSession([FakeResponse(200, {})] * 3),
                                sleep=clock2.sleep, clock=clock2.time)
    for _ in range(3):
        client2.get("u")
        starts.append(clock2.now)
    assert starts[1] - starts[0] >= 0.2 - 1e-9 and starts[2] - starts[1] >= 0.2 - 1e-9


def test_client_rejects_rates_above_sec_limit():
    with pytest.raises(ValueError):
        edgar.EdgarClient(STUB_SEC_USER_AGENT, rate_per_second=11)


# --- Universe -------------------------------------------------------------

def test_membership_is_point_in_time():
    membership = universe.parse_membership(MEMBERSHIP_CSV)
    members = universe.members_on(membership, pd.DatetimeIndex(["2007-12-31", "2008-08-31",
                                                                "2008-09-30"]))
    by_date = members.groupby("date")["ticker"].apply(set)
    assert pd.Timestamp("2007-12-31") not in by_date.index          # before the first snapshot
    assert by_date[pd.Timestamp("2008-08-31")] == {"AAA", "BBB", "LEHMQ", "BRK.B"}
    assert by_date[pd.Timestamp("2008-09-30")] == {"AAA", "BBB", "BRK.B", "CCC"}


def test_coverage_counts_lost_names_per_year():
    monthly = pd.DataFrame({"date": pd.to_datetime(["2008-01-31"] * 4),
                            "ticker": ["AAA", "BBB", "LEHMQ", "BRK-B"]})
    priced = pd.DataFrame({"ticker": ["AAA", "BBB", "BRK-B"], "year": [2008] * 3})
    summary, missing = universe.coverage_by_year(monthly, {"AAA", "BRK-B"}, priced)
    row = summary.iloc[0]
    assert (row["members"], row["with_prices"], row["with_cik"], row["usable"]) == (4, 3, 2, 2)
    assert row["usable_loss_pct"] == pytest.approx(0.5)
    assert set(missing["ticker"]) == {"BBB", "LEHMQ"}


# --- Kenneth French -------------------------------------------------------

def test_french_parser_reads_monthly_block_only():
    frame = french.parse_french_csv(FF5_CSV)
    assert list(frame.columns) == ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert list(frame.index) == [pd.Timestamp("2008-01-31"), pd.Timestamp("2008-02-29")]
    assert frame.loc["2008-01-31", "mkt_rf"] == pytest.approx(-0.0636)


def test_french_missing_values_become_nan():
    frame = french.parse_french_csv(MOM_CSV)
    assert pd.isna(frame.loc["2008-01-31", "mom"])
    assert frame.loc["2008-02-29", "mom"] == pytest.approx(0.03)


# --- Prices ---------------------------------------------------------------

def fake_downloader(available: dict[str, list[float]]):
    calls = []

    def download(symbols, start, end):
        calls.append(list(symbols))
        frames = [pd.DataFrame({"date": pd.date_range(start, periods=len(closes), freq="B"),
                                "symbol": s, "close": closes, "adj_close": closes,
                                "volume": 1.0})
                  for s, closes in available.items() if s in symbols]
        return (pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame(columns=["date", "symbol", "close", "adj_close", "volume"]))
    return download, calls


def test_prices_cache_and_missing_names(tmp_path):
    download, calls = fake_downloader({"AAA": [10, 11], "BRK-B": [300, 301]})
    frame, missing = prices.load_prices(["AAA", "BRK.B", "LEHMQ"], "2024-01-01", "2024-02-01",
                                        tmp_path / "prices.parquet", download, log=lambda *_: None)
    assert set(frame["ticker"]) == {"AAA", "BRK.B"}
    assert missing == ["LEHMQ"]
    prices.load_prices(["AAA", "BRK.B", "LEHMQ"], "2024-01-01", "2024-02-01",
                       tmp_path / "prices.parquet", download, log=lambda *_: None)
    assert len(calls) == 1                                          # second run is fully cached
    prices.load_prices(["AAA", "BRK.B", "LEHMQ"], "2024-01-01", "2024-02-01",
                       tmp_path / "prices.parquet", download, retry_missing=True, log=lambda *_: None)
    assert calls[-1] == ["LEHMQ"]                                   # only the missing name is retried
    assert sorted(p.name for p in tmp_path.iterdir()) == ["prices.parquet", "prices_missing.json"]


# --- Pipeline end to end, offline ----------------------------------------

class FakeEdgar:
    def __init__(self, zip_bytes):
        self.zip_bytes = zip_bytes

    def get_json(self, url):
        return {"0": {"cik_str": 1234, "ticker": "AAA", "title": "A"}}

    def download(self, url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.zip_bytes)
        return dest


def test_build_data_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTOR_DATA_DIR", str(tmp_path / "data"))
    cfg = load_data_config()
    cfg = type(cfg)(raw={**cfg.raw, "dates": {"start": "2008-01-01"}},
                    data_dir=cfg.data_dir, reports_dir=tmp_path / "reports")
    blobs = {
        cfg["universe"]["membership_url"]: MEMBERSHIP_CSV.encode(),
        cfg["french"]["five_factor_url"]: zipped("ff5.csv", FF5_CSV),
        cfg["french"]["momentum_url"]: zipped("mom.csv", MOM_CSV),
    }
    bulk = io.BytesIO()
    with zipfile.ZipFile(bulk, "w") as archive:
        archive.writestr("CIK0000001234.json", json.dumps(COMPANY))
    download, _ = fake_downloader({"AAA": [10.0, 10.5], "BBB": [5.0, 5.1]})
    sources = Sources(http_get=blobs.__getitem__, edgar_client=FakeEdgar(bulk.getvalue()),
                      price_downloader=download)

    result = build_data(cfg, sources=sources, end="2008-12-31", log=lambda *_: None)

    assert (cfg.data_dir / "french" / "ff_monthly.parquet").exists()
    coverage = pd.read_csv(cfg.reports_dir / "universe_coverage.csv")
    assert coverage.loc[0, "members"] == 5                          # AAA BBB LEHMQ BRK-B CCC
    assert coverage.loc[0, "with_prices"] == 2 and coverage.loc[0, "with_cik"] == 1
    assert "edgar/facts.parquet" in result.manifest["files"]
    pit_facts = load_pit_facts(cfg.data_dir)
    assert set(pit_facts["ticker"]) == {"AAA"}
    assert {"ticker", "metric", "filed_date", "period_end", "value"} <= set(pit_facts.columns)
