"""Phase 1 data build: universe, EDGAR facts, prices, French factors, coverage.

Every step caches its downloads under the data directory, so reruns are cheap.
Layout under data_dir:
  raw/            downloaded source files, untouched
  universe/       membership.parquet, monthly_members.parquet
  edgar/          ticker_cik.parquet, facts.parquet (+ companyfacts.zip or api/ cache)
  prices.parquet  all daily prices, long format (also the download cache)
  prices_missing.json   tickers the price source had no data for
  french/         ff_monthly.parquet
  characteristics.parquet, factors_monthly.parquet   analysis outputs
Reports (CSV, JSON, PNG) go to the reports directory.
"""
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import DataConfig, repo_path
from . import edgar, french, prices, sectors, universe
from .http import cached_download, http_get_bytes

DATA_STEPS = ("universe", "edgar", "prices", "french", "coverage")
ANALYSIS_STEPS = ("characteristics", "factors", "quality", "risk", "backtest")
ALL_STEPS = DATA_STEPS + ANALYSIS_STEPS


@dataclass
class Sources:
    """Network access points; tests replace these with fixtures."""
    http_get: object = http_get_bytes
    edgar_client: object = None          # built lazily so other steps work without SEC_USER_AGENT
    price_downloader: object = prices.yfinance_download


@dataclass
class BuildResult:
    manifest: dict = field(default_factory=dict)


def _write(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def build_universe(cfg: DataConfig, sources: Sources, end: pd.Timestamp, log) -> pd.DataFrame:
    raw_path = cached_download(cfg["universe"]["membership_url"],
                               cfg.data_dir / "raw" / "sp500_membership.csv", sources.http_get)
    membership = universe.parse_membership(raw_path.read_text(encoding="utf-8"))
    membership["ticker"] = membership["ticker"].map(edgar.normalize_ticker)
    _write(membership, cfg.data_dir / "universe" / "membership.parquet")
    monthly = universe.members_on(membership, universe.month_ends(cfg["dates"]["start"], end))
    _write(monthly, cfg.data_dir / "universe" / "monthly_members.parquet")
    log(f"universe: {monthly['ticker'].nunique()} distinct members across "
        f"{monthly['date'].nunique()} month ends")
    return monthly


def build_edgar(cfg: DataConfig, sources: Sources, tickers: set[str], log) -> pd.DataFrame:
    settings = cfg["edgar"]
    client = sources.edgar_client or edgar.EdgarClient(rate_per_second=settings["rate_per_second"])
    tickers_path = cfg.data_dir / "edgar" / "company_tickers.json"
    if not tickers_path.exists():
        tickers_path.parent.mkdir(parents=True, exist_ok=True)
        tickers_path.write_text(json.dumps(client.get_json(settings["tickers_url"])), encoding="utf-8")
    overrides_path = repo_path(cfg["universe"]["cik_overrides"])
    overrides = pd.read_csv(overrides_path) if overrides_path.exists() else None
    mapping = edgar.ticker_cik_map(json.loads(tickers_path.read_text(encoding="utf-8")), overrides)
    mapping = mapping[mapping["ticker"].isin(tickers)]
    _write(mapping, cfg.data_dir / "edgar" / "ticker_cik.parquet")
    log(f"edgar: {len(mapping)}/{len(tickers)} universe tickers mapped to a CIK")

    ciks = mapping["cik"].unique().tolist()
    if settings["source"] == "bulk":
        zip_path = cfg.data_dir / "edgar" / "companyfacts.zip"
        if not zip_path.exists():
            log("edgar: downloading bulk companyfacts.zip (every XBRL filer; one request)")
            client.download(settings["bulk_url"], zip_path)
        facts, missing = edgar.extract_from_bulk_zip(zip_path, ciks, settings["tags"], settings["forms"])
    else:
        facts, missing = edgar.extract_from_api(client, settings["company_url"], ciks,
                                                settings["tags"], settings["forms"],
                                                cfg.data_dir / "edgar" / "api")
    _write(facts, cfg.data_dir / "edgar" / "facts.parquet")
    log(f"edgar: {len(facts):,} facts for {facts['cik'].nunique()} companies; "
        f"{len(missing)} CIKs had no XBRL facts")

    sic = sectors.fetch_sic_codes(client, ciks, cfg.data_dir / "edgar" / "sic.parquet", log)
    rules = sectors.load_sector_rules(repo_path("config/sectors.toml"))
    labelled = sectors.ticker_sectors(mapping, sic, rules)
    _write(labelled, cfg.data_dir / "edgar" / "sectors.parquet")
    log(f"sectors: {labelled['sector'].value_counts().to_dict()}")
    return mapping


def build_prices(cfg: DataConfig, sources: Sources, tickers: set[str], end: pd.Timestamp, log,
                 retry_missing: bool = False):
    frame, missing = prices.load_prices(
        tickers, cfg["dates"]["start"], (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        cfg.data_dir / "prices.parquet", sources.price_downloader,
        batch_size=cfg["prices"]["batch_size"], retry_missing=retry_missing, log=log)
    log(f"prices: {frame['ticker'].nunique()} tickers with data, {len(missing)} without")
    return frame


def build_french(cfg: DataConfig, sources: Sources, log) -> pd.DataFrame:
    settings = cfg["french"]
    frame = french.load_french_monthly(cfg.data_dir / "raw", settings["five_factor_url"],
                                       settings["momentum_url"], sources.http_get)
    _write(frame.reset_index(), cfg.data_dir / "french" / "ff_monthly.parquet")
    log(f"french: {len(frame)} months, {frame.index.min():%Y-%m} to {frame.index.max():%Y-%m}")
    return frame


def build_coverage(cfg: DataConfig, monthly: pd.DataFrame, price_frame: pd.DataFrame,
                   mapping: pd.DataFrame | None, log) -> pd.DataFrame:
    priced_years = (price_frame.assign(year=price_frame["date"].dt.year)[["ticker", "year"]]
                    .drop_duplicates())
    mapped = set(mapping["ticker"]) if mapping is not None else None
    summary, missing = universe.coverage_by_year(monthly, mapped, priced_years)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.reports_dir / "universe_coverage.csv", index=False, float_format="%.4f")
    missing.to_csv(cfg.reports_dir / "universe_missing.csv", index=False)
    log("coverage (share of each year's members lost for lack of free data):")
    log(summary.to_string(index=False, float_format=lambda v: f"{v:.1%}" if v < 1.0001 else f"{v:.0f}"))
    return summary


def build_characteristics_step(cfg: DataConfig, monthly: pd.DataFrame, price_frame: pd.DataFrame,
                               log) -> pd.DataFrame:
    from ..signals.characteristics import add_scores, build_characteristics, coverage_table

    has_facts = (cfg.data_dir / "edgar" / "facts.parquet").exists()
    pit_facts = load_pit_facts(cfg.data_dir) if has_facts else None
    if not has_facts:
        log("characteristics: no EDGAR facts yet; size, value, profitability and "
            "investment will be empty (set SEC_USER_AGENT and run the edgar step)")
    panel = add_scores(build_characteristics(monthly, price_frame, pit_facts))
    _write(panel, cfg.data_dir / "characteristics.parquet")
    table = coverage_table(panel)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.reports_dir / "characteristics_coverage.csv", index=False)
    log("characteristics: average stocks per month with each characteristic")
    log(table.to_string(index=False))
    return panel


def build_factors_step(cfg: DataConfig, log) -> pd.DataFrame:
    from ..factors import build_factors, replication_table

    panel = _read_if_exists(cfg.data_dir / "characteristics.parquet")
    official = _read_if_exists(cfg.data_dir / "french" / "ff_monthly.parquet")
    if panel is None or official is None:
        raise RuntimeError("Run the characteristics and french steps first")
    official = official.set_index("date")
    built = build_factors(panel, official["rf"], annual=True)
    _write(built.returns.rename_axis("date").reset_index(), cfg.data_dir / "factors_monthly.parquet")
    table = replication_table(built.returns, official, built.methods)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.reports_dir / "factor_replication.csv", index=False, float_format="%.4f")
    log("factors: replication against the Kenneth French series")
    shown = table[[c for c in ["factor", "months", "correlation", "ours_mean_annual",
                               "official_mean_annual", "tracking_error_annual", "method"]
                   if c in table]]
    log(shown.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table


def build_quality_step(cfg: DataConfig, log) -> dict | None:
    from ..research import quality_report, quality_sentence

    panel = _read_if_exists(cfg.data_dir / "characteristics.parquet")
    official = _read_if_exists(cfg.data_dir / "french" / "ff_monthly.parquet")
    if panel is None or official is None:
        raise RuntimeError("Run the characteristics and french steps first")
    summary = quality_report(panel, official.set_index("date"), cfg.reports_dir)
    if summary is None:
        log("quality: no quality scores yet (needs EDGAR fundamentals and market caps); skipped")
        return None
    log(f"quality: {quality_sentence(summary)}")
    log(f"quality: tear sheet at {cfg.reports_dir / 'quality_tearsheet.md'}")
    return summary


def _official_factors(cfg: DataConfig) -> pd.DataFrame:
    official = _read_if_exists(cfg.data_dir / "french" / "ff_monthly.parquet")
    if official is None:
        raise RuntimeError("Run the french step first")
    return official.set_index("date")


_EXCESS_CACHE: dict[tuple, pd.DataFrame] = {}


def _excess_returns(cfg: DataConfig, official: pd.DataFrame) -> pd.DataFrame:
    """Monthly excess returns, built once per run and shared by the risk and backtest steps."""
    from ..live_backtest import monthly_excess_returns
    path = cfg.data_dir / "prices.parquet"
    if not path.exists():
        raise RuntimeError("Run the prices step first")
    key = (str(path), path.stat().st_mtime_ns, len(official))
    if key not in _EXCESS_CACHE:
        _EXCESS_CACHE.clear()
        daily = pd.read_parquet(path, columns=["date", "ticker", "close", "adj_close"])
        _EXCESS_CACHE[key] = monthly_excess_returns(daily, official["rf"])
    return _EXCESS_CACHE[key]


def portfolio_settings() -> dict:
    import tomllib
    return tomllib.loads(repo_path("config/portfolio.toml").read_text(encoding="utf-8"))


def build_risk_step(cfg: DataConfig, log) -> dict:
    from ..factors import FACTORS
    from ..risk_eval import evaluate_risk_models, write_risk_reports

    official = _official_factors(cfg)
    excess = _excess_returns(cfg, official)
    monthly = _read_if_exists(cfg.data_dir / "universe" / "monthly_members.parquet")
    members = (monthly.groupby("date")["ticker"].apply(set).to_dict() if monthly is not None else None)
    settings = portfolio_settings()["risk"]
    evaluation = evaluate_risk_models(excess, official[FACTORS], members,
                                      window=settings["window_months"],
                                      min_stocks=settings["min_stocks"])
    if evaluation.table.empty:
        log("risk: not enough history for a full estimation window; skipped")
        return {}
    summary = write_risk_reports(evaluation, cfg.reports_dir)
    log(f"risk: {summary['risk_months']} months ({summary['risk_start']} to {summary['risk_end']}), "
        f"median {summary['median_stocks']} stocks")
    log(evaluation.table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return summary


def build_backtest_step(cfg: DataConfig, log) -> dict:
    from ..live_backtest import run_live_backtest, write_backtest_reports
    from ..optimize import benchmark_risk_forms

    official = _official_factors(cfg)
    excess = _excess_returns(cfg, official)
    panel = _read_if_exists(cfg.data_dir / "characteristics.parquet")
    if panel is None:
        raise RuntimeError("Run the characteristics step first")
    sector_table = _read_if_exists(cfg.data_dir / "edgar" / "sectors.parquet")
    sector_map = (dict(zip(sector_table["ticker"], sector_table["sector"]))
                  if sector_table is not None else None)
    settings = portfolio_settings()
    try:
        result = run_live_backtest(panel, excess, official, settings, sector_map)
    except RuntimeError as error:
        log(f"backtest: skipped ({error})")
        return {}
    summary = write_backtest_reports(result, cfg.reports_dir)

    opt = settings["optimizer"]
    model = result.last_model
    benchmark = benchmark_risk_forms(result.last_expected, model.exposures, model.factor_cov,
                                     model.specific_variance, lambda_risk=opt["lambda_risk"],
                                     position_cap=opt["position_cap"], gross_cap=opt["gross_cap"])
    summary["risk_form_benchmark"] = benchmark
    (cfg.reports_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2),
                                                         encoding="utf-8")
    details = summary["details"]
    log(f"backtest: {details['months']} months ({details['start']} to {details['end']}), "
        f"median {details['median_stocks']} stocks, signals {details['signals_used']}, "
        f"sector neutral: {details['sector_neutral']}")
    for name, stats in summary["portfolios"].items():
        log(f"  {name:>3}: return {stats['annual_return']:.1%}  vol {stats['volatility']:.1%}  "
            f"Sharpe {stats['sharpe']:.2f}  max drawdown {stats['max_drawdown']:.1%}  "
            f"turnover {stats['turnover']:.1%}")
    log(f"  solve: first {details['first_solve_ms']:.0f} ms, median {details['median_solve_ms']:.1f} ms, "
        f"max violation {details['max_violation']:.1e}")
    log(f"  risk forms ({benchmark['n_stocks']} stocks): textbook {benchmark['textbook_ms']:.0f} ms vs "
        f"factor {benchmark['factor_steady_ms']:.0f} ms ({benchmark['speedup']:.1f}x); "
        f"max weight difference {benchmark['max_weight_difference']:.1e}")
    return summary


def _read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def build_data(cfg: DataConfig, steps=ALL_STEPS, sources: Sources | None = None,
               end: str | None = None, retry_missing: bool = False, log=print) -> BuildResult:
    sources = sources or Sources()
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        raise ValueError(f"Unknown steps: {sorted(unknown)}")

    monthly = (build_universe(cfg, sources, end_ts, log) if "universe" in steps
               else _read_if_exists(cfg.data_dir / "universe" / "monthly_members.parquet"))
    if monthly is None:
        raise RuntimeError("Run the universe step first")
    tickers = set(monthly["ticker"])

    mapping = (build_edgar(cfg, sources, tickers, log) if "edgar" in steps
               else _read_if_exists(cfg.data_dir / "edgar" / "ticker_cik.parquet"))
    price_frame = (build_prices(cfg, sources, tickers, end_ts, log, retry_missing)
                   if "prices" in steps
                   else _read_if_exists(cfg.data_dir / "prices.parquet"))
    if "french" in steps:
        build_french(cfg, sources, log)
    if "coverage" in steps and price_frame is not None:
        build_coverage(cfg, monthly, price_frame, mapping, log)
    if "characteristics" in steps and price_frame is not None:
        build_characteristics_step(cfg, monthly, price_frame, log)
    if "factors" in steps:
        build_factors_step(cfg, log)
    if "quality" in steps:
        build_quality_step(cfg, log)
    if "risk" in steps:
        build_risk_step(cfg, log)
    if "backtest" in steps:
        build_backtest_step(cfg, log)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "steps": list(steps),
        "end": end_ts.strftime("%Y-%m-%d"),
        "files": {
            str(p.relative_to(cfg.data_dir)).replace("\\", "/"): p.stat().st_size
            for p in sorted(cfg.data_dir.rglob("*.parquet"))
        },
    }
    (cfg.data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return BuildResult(manifest)


def load_pit_facts(data_dir: Path) -> pd.DataFrame:
    """EDGAR facts keyed by ticker, ready for ``pit.asof_characteristics``.

    Keeps each tag's most common unit so one metric never mixes units.
    """
    facts = pd.read_parquet(data_dir / "edgar" / "facts.parquet")
    mapping = pd.read_parquet(data_dir / "edgar" / "ticker_cik.parquet")
    main_unit = facts.groupby("tag")["unit"].agg(lambda u: u.value_counts().index[0])
    facts = facts[facts["unit"] == facts["tag"].map(main_unit)]
    joined = facts.merge(mapping[["ticker", "cik"]], on="cik")
    return joined.rename(columns={"filed": "filed_date", "end": "period_end"})[
        ["ticker", "metric", "filed_date", "period_end", "value", "form", "accn"]]
