"""Daily prices from yfinance, cached in a single Parquet file.

Delisted names usually have no free history; they are recorded as missing
(not silently dropped) so the coverage report can count them.
"""
import json
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import pyarrow.parquet as pq

# close:     split-adjusted to today's share basis, not dividend-adjusted
# adj_close: split- and dividend-adjusted (use for returns)
# split:     split ratio taking effect that day (1.0 on ordinary days; 4.0 for a 4-for-1)
PRICE_COLUMNS = ["date", "ticker", "close", "adj_close", "volume", "split"]
DOWNLOAD_COLUMNS = ["date", "symbol", "close", "adj_close", "volume", "split"]
Downloader = Callable[[list[str], str, str], pd.DataFrame]


def yahoo_symbol(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def _cache_is_current(path: Path) -> bool:
    return path.exists() and set(PRICE_COLUMNS) <= set(pq.read_schema(path).names)


def yfinance_download(symbols: list[str], start: str, end: str) -> pd.DataFrame:
    """Return long (date, symbol, close, adj_close, volume, split) for the symbols found."""
    import logging

    import yfinance as yf

    # Missing symbols are reported by load_prices; yfinance's own per-symbol errors are noise.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    raw = yf.download(symbols, start=start, end=end, auto_adjust=False, actions=True,
                      progress=False, group_by="ticker", threads=True)
    frames = []
    if raw is None or raw.empty:
        return pd.DataFrame(columns=DOWNLOAD_COLUMNS)
    present = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    for symbol in symbols:
        if symbol not in present:
            continue
        part = raw[symbol].dropna(subset=["Close"])
        if part.empty:
            continue
        splits = part["Stock Splits"] if "Stock Splits" in part else pd.Series(0.0, index=part.index)
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(part.index).tz_localize(None),
            "symbol": symbol,
            "close": part["Close"].to_numpy(dtype=float),
            "adj_close": part["Adj Close"].to_numpy(dtype=float),
            "volume": part["Volume"].to_numpy(dtype=float),
            "split": splits.fillna(0.0).replace(0.0, 1.0).to_numpy(dtype=float),
        }))
    if not frames:
        return pd.DataFrame(columns=DOWNLOAD_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _read_cache(cache_file: Path) -> pd.DataFrame:
    """The cached prices, or an empty frame if absent or written before a column was added."""
    if not _cache_is_current(cache_file):
        return pd.DataFrame(columns=PRICE_COLUMNS)
    return pd.read_parquet(cache_file)


def _write_cache(frame: pd.DataFrame, cache_file: Path) -> None:
    tmp = cache_file.with_suffix(".part")
    frame.to_parquet(tmp, index=False)
    tmp.replace(cache_file)


def load_prices(tickers: Iterable[str], start: str, end: str, cache_file: Path,
                downloader: Downloader = yfinance_download, batch_size: int = 50,
                refresh: bool = False, retry_missing: bool = False,
                log=print) -> tuple[pd.DataFrame, list[str]]:
    """Prices for every ticker that has them, plus the tickers that do not.

    All prices live in one Parquet file (``cache_file``); each ticker is fetched
    once and appended. Tickers with no data are remembered next to it in
    ``<name>_missing.json`` so reruns do not hammer the source. ``retry_missing``
    asks again for those (the source may have been briefly unavailable);
    ``refresh`` refetches everything. The file is rewritten after each batch,
    so an interrupted download resumes where it stopped.
    """
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    missing_file = cache_file.with_name(cache_file.stem + "_missing.json")
    known_missing = set() if refresh or retry_missing or not missing_file.exists() else set(
        json.loads(missing_file.read_text(encoding="utf-8")))
    cached = pd.DataFrame(columns=PRICE_COLUMNS) if refresh else _read_cache(cache_file)

    tickers = sorted(set(tickers))
    have = set(cached["ticker"].unique())
    to_fetch = [t for t in tickers if t not in known_missing and t not in have]
    for i in range(0, len(to_fetch), batch_size):
        batch = to_fetch[i:i + batch_size]
        by_symbol = {yahoo_symbol(t): t for t in batch}
        fetched = downloader(list(by_symbol), start, end)
        if "split" not in fetched:
            fetched = fetched.assign(split=1.0)
        fetched = fetched[fetched["symbol"].isin(by_symbol)]
        fetched = fetched.assign(ticker=fetched["symbol"].map(by_symbol))[PRICE_COLUMNS]
        known_missing.update(set(batch) - set(fetched["ticker"]))
        if not fetched.empty:
            cached = fetched if cached.empty else pd.concat([cached, fetched], ignore_index=True)
            _write_cache(cached, cache_file)
        missing_file.write_text(json.dumps(sorted(known_missing)), encoding="utf-8")
        log(f"prices: {min(i + batch_size, len(to_fetch))}/{len(to_fetch)} fetched")
    if not missing_file.exists():
        missing_file.write_text(json.dumps(sorted(known_missing)), encoding="utf-8")

    wanted = set(tickers) - known_missing
    prices = cached[cached["ticker"].isin(wanted)
                    & (cached["date"] >= pd.Timestamp(start)) & (cached["date"] < pd.Timestamp(end))]
    return prices.reset_index(drop=True), sorted(t for t in tickers if t in known_missing)
