"""SEC EDGAR XBRL companyfacts: rate-limited client, bulk download, fact extraction.

Every fact keeps its ``filed`` date, which is when the market learned it; the
point-in-time store keys on that, never on the period-end date.
"""
import json
import os
import time
import zipfile
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd
import requests

RETRY_STATUS = {429, 500, 502, 503, 504}
FACT_COLUMNS = ["cik", "taxonomy", "tag", "unit", "metric", "period", "value", "start",
                "end", "fy", "fp", "form", "filed", "accn", "frame"]


class EdgarClient:
    """Respects SEC fair access: a descriptive User-Agent and a request-rate cap."""

    def __init__(self, user_agent: str | None = None, rate_per_second: float = 8.0,
                 max_retries: int = 5, session: requests.Session | None = None,
                 sleep=time.sleep, clock=time.monotonic):
        self.user_agent = user_agent or os.getenv("SEC_USER_AGENT")
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError('Set SEC_USER_AGENT to your name and contact email, e.g. '
                             '"Your Name you@example.com" (SEC fair-access policy)')
        if not 0 < rate_per_second <= 10:
            raise ValueError("SEC allows at most 10 requests per second")
        self.interval = 1.0 / rate_per_second
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self._next_allowed = 0.0

    def _throttle(self) -> None:
        wait = self._next_allowed - self.clock()
        if wait > 0:
            self.sleep(wait)
        self._next_allowed = self.clock() + self.interval

    def get(self, url: str, stream: bool = False) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self.session.get(url, headers={"User-Agent": self.user_agent},
                                            timeout=60, stream=stream)
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.max_retries:
                    raise
                self.sleep(2 ** attempt)
                continue
            if response.status_code in RETRY_STATUS and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After", "")
                self.sleep(float(retry_after) if retry_after.isdigit() else 2 ** attempt)
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("unreachable")

    def get_json(self, url: str) -> dict:
        return self.get(url).json()

    def download(self, url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with self.get(url, stream=True) as response, open(tmp, "wb") as handle:
            for chunk in response.iter_content(chunk_size):
                handle.write(chunk)
        tmp.replace(dest)
        return dest


def normalize_ticker(ticker: str) -> str:
    """One spelling for share classes: BRK.B, BRK-B and brk.b all become BRK-B."""
    return ticker.strip().upper().replace(".", "-")


def ticker_cik_map(company_tickers: dict, overrides: pd.DataFrame | None = None) -> pd.DataFrame:
    """SEC company_tickers.json (current listings only) plus hand-checked overrides."""
    rows = [{"ticker": normalize_ticker(v["ticker"]), "cik": int(v["cik_str"]), "source": "sec"}
            for v in company_tickers.values()]
    mapping = pd.DataFrame(rows, columns=["ticker", "cik", "source"])
    if overrides is not None and not overrides.empty:
        extra = overrides.assign(ticker=overrides["ticker"].map(normalize_ticker),
                                 cik=overrides["cik"].astype(int))
        mapping = pd.concat([mapping[~mapping["ticker"].isin(extra["ticker"])],
                             extra[["ticker", "cik", "source"]]])
    return mapping.drop_duplicates("ticker", keep="first").reset_index(drop=True)


def classify_period(start: str | None, end: str) -> str:
    if not start:
        return "instant"
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    if 80 <= days <= 100:
        return "quarter"
    if 350 <= days <= 380:
        return "annual"
    return "other"   # year-to-date and odd periods


def extract_facts(company: dict, tags: Iterable[str], forms: Iterable[str]) -> Iterator[dict]:
    """Yield one row per reported value of the requested ``taxonomy:Tag`` names."""
    cik = int(company["cik"])
    forms = set(forms)
    facts = company.get("facts", {})
    for qualified in tags:
        taxonomy, tag = qualified.split(":", 1)
        node = facts.get(taxonomy, {}).get(tag)
        if not node:
            continue
        for unit, rows in node.get("units", {}).items():
            for row in rows:
                if row.get("form") not in forms:
                    continue
                start, end = row.get("start"), row["end"]
                period = classify_period(start, end)
                yield {
                    "cik": cik, "taxonomy": taxonomy, "tag": tag, "unit": unit,
                    "metric": tag if period == "instant" else f"{tag}:{period}",
                    "period": period, "value": float(row["val"]), "start": start, "end": end,
                    "fy": row.get("fy"), "fp": row.get("fp"), "form": row["form"],
                    "filed": row["filed"], "accn": row.get("accn"), "frame": row.get("frame"),
                }


def facts_frame(rows: Iterable[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=FACT_COLUMNS)
    for column in ("start", "end", "filed"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def extract_from_bulk_zip(zip_path: Path, ciks: Iterable[int], tags: Iterable[str],
                          forms: Iterable[str]) -> tuple[pd.DataFrame, list[int]]:
    """Read only the requested companies out of companyfacts.zip.

    Returns the facts and the CIKs that had no file in the archive.
    """
    tags, forms = list(tags), list(forms)
    rows, missing = [], []
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        for cik in sorted(set(ciks)):
            name = f"CIK{cik:010d}.json"
            if name not in names:
                missing.append(cik)
                continue
            rows.extend(extract_facts(json.loads(archive.read(name)), tags, forms))
    return facts_frame(rows), missing


def extract_from_api(client: EdgarClient, url_template: str, ciks: Iterable[int],
                     tags: Iterable[str], forms: Iterable[str],
                     cache_dir: Path | None = None) -> tuple[pd.DataFrame, list[int]]:
    """Per-company API path, with each company's JSON cached on disk."""
    tags, forms = list(tags), list(forms)
    rows, missing = [], []
    for cik in sorted(set(ciks)):
        cached = cache_dir / f"CIK{cik:010d}.json" if cache_dir else None
        if cached and cached.exists():
            company = json.loads(cached.read_text(encoding="utf-8"))
        else:
            try:
                company = client.get_json(url_template.format(cik=cik))
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 404:
                    missing.append(cik)
                    continue
                raise
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(company), encoding="utf-8")
        rows.extend(extract_facts(company, tags, forms))
    return facts_frame(rows), missing
