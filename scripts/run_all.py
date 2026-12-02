#!/usr/bin/env python3
"""Build data (--data) and regenerate every report plus the numbers in README.md (--report).

--report re-runs the analysis steps on whatever data is cached, writes
reports/summary.json, and refreshes each marked value in README.md in place
(see factors.report_template). Without real data it falls back to a
walk-forward simulated market. Every number is computed, never typed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factors.backtest import MonthInputs, run_backtest, run_fixed_targets
from factors.config import load_data_config
from factors.data.pipeline import ALL_STEPS, ANALYSIS_STEPS, build_data, portfolio_settings
from factors.optimize import MonthlyOptimizer
from factors.performance import performance_stats
from factors.report import (_read_json, efficiency_fields, figures_markdown, live_backtest_fields,
                            replication_summary, risk_fields, write_summary)
from factors.research import quality_sentence
from factors.report_template import fill_readme
from factors.risk import estimate_exposures, shrunk_factor_covariance
from factors.signals.transforms import empirical_bayes_shrink

ROOT = Path(__file__).parents[1]

SIMULATION = {
    "seed": 42,
    "n_stocks": 100,
    "n_factors": 6,
    "warmup_months": 36,       # estimation window before the first trade
    "test_months": 60,         # out-of-sample months that are reported
    "alpha_sd": 0.003,         # true per-stock monthly alpha, cross-sectional sd
}
PORTFOLIO = {
    "lambda_risk": 1.0,
    "lambda_turnover": 0.001,
    "position_cap": 0.05,
    "gross_cap": 1.6,
    "cost_bps": 10.0,
}
NOT_MEASURED = "not yet measured (needs SEC filings, which are not loaded yet)"


def simulate_market(seed, n_stocks, n_factors, n_months, alpha_sd):
    """Monthly factor model: r = alpha + B f + e, with market caps that follow returns."""
    rng = np.random.default_rng(seed)
    factor_returns = rng.normal(0.002, 0.02, (n_months, n_factors))
    factor_returns[:, 0] = rng.normal(0.006, 0.045, n_months)   # market
    betas = rng.normal(0.0, 0.5, (n_stocks, n_factors))
    betas[:, 0] += 1.0
    alpha = rng.normal(0.0, alpha_sd, n_stocks)
    specific_vol = rng.uniform(0.04, 0.09, n_stocks)
    noise = rng.normal(0.0, 1.0, (n_months, n_stocks)) * specific_vol
    returns = alpha + factor_returns @ betas.T + noise
    initial_caps = rng.lognormal(mean=10.0, sigma=1.0, size=n_stocks)
    caps = initial_caps * np.vstack([np.ones(n_stocks), np.cumprod(1 + returns, axis=0)])
    return factor_returns, returns, caps[:-1]   # caps[t] = cap at the start of month t


def walk_forward_inputs(factor_returns, returns, warmup, start, end):
    """Build month t's optimizer inputs from months [t - warmup, t) only."""
    months = []
    for t in range(start, end):
        window = slice(t - warmup, t)
        estimate = estimate_exposures(returns[window], factor_returns[window])
        months.append(MonthInputs(
            expected=empirical_bayes_shrink(estimate.alpha, estimate.alpha_variance),
            exposures=estimate.betas,
            factor_cov=shrunk_factor_covariance(factor_returns[window]),
            specific_variance=estimate.specific_variance,
        ))
    return months


def synthetic_demo() -> dict:
    sim = SIMULATION
    warmup, test = sim["warmup_months"], sim["test_months"]
    factor_returns, returns, caps = simulate_market(
        sim["seed"], sim["n_stocks"], sim["n_factors"], warmup + test, sim["alpha_sd"])
    test_window = slice(warmup, warmup + test)
    realized = returns[test_window]

    optimizer = MonthlyOptimizer(
        sim["n_stocks"], sim["n_factors"],
        lambda_risk=PORTFOLIO["lambda_risk"], lambda_turnover=PORTFOLIO["lambda_turnover"],
        position_cap=PORTFOLIO["position_cap"], gross_cap=PORTFOLIO["gross_cap"],
    )
    months = walk_forward_inputs(factor_returns, returns, warmup, warmup, warmup + test)
    cost = PORTFOLIO["cost_bps"]
    optimized = run_backtest(months, realized, optimizer, cost_bps=cost)
    equal = run_fixed_targets(np.full_like(realized, 1.0 / sim["n_stocks"]), realized, cost)
    cap_targets = caps[test_window] / caps[test_window].sum(axis=1, keepdims=True)
    cap = run_fixed_targets(cap_targets, realized, cost)

    solve_times = [s.elapsed_ms for s in optimized.solves]
    summary = {
        "data_source": "synthetic",
        "replication_result": NOT_MEASURED,
        "quality_result": NOT_MEASURED,
        "n_stocks": str(sim["n_stocks"]),
        "oos_months": str(test),
        "warmup_months": str(warmup),
        "first_solve_ms": f"{solve_times[0]:.0f}",
        "solve_ms": f"{np.median(solve_times[1:]):.1f}",
        "max_violation": f"{max(s.max_violation for s in optimized.solves):.1e}",
        "cost_bps": f"{cost:.0f}",
    }
    for prefix, result in (("opt", optimized), ("ew", equal), ("cw", cap)):
        stats = performance_stats(result.returns)
        summary[f"{prefix}_ret"] = f"{stats.annual_return:.1%}"
        summary[f"{prefix}_vol"] = f"{stats.volatility:.1%}"
        summary[f"{prefix}_sharpe"] = f"{stats.sharpe:.2f}"
        summary[f"{prefix}_dd"] = f"{stats.max_drawdown:.1%}"
        # Month 1 is the build trade out of cash; report steady-state turnover.
        summary[f"{prefix}_to"] = f"{result.turnover[1:].mean():.1%}"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--steps", default=",".join(ALL_STEPS),
                        help=f"comma-separated data steps (default: all of {', '.join(ALL_STEPS)})")
    parser.add_argument("--end", help="last date to build data for (default: today)")
    parser.add_argument("--retry-missing", action="store_true",
                        help="ask the price source again for tickers cached as missing")
    args = parser.parse_args()
    if not args.data and not args.report:
        args.report = True

    cfg = load_data_config()
    if args.data:
        print(f"data directory: {cfg.data_dir}")
        build_data(cfg, steps=[s.strip() for s in args.steps.split(",") if s.strip()],
                   end=args.end, retry_missing=args.retry_missing)
    if args.report:
        has_data = all((cfg.data_dir / p).exists() for p in
                       ("prices.parquet", "french/ff_monthly.parquet", "universe/monthly_members.parquet"))
        if has_data and not args.data:
            print(f"report: re-running the analysis on cached data in {cfg.data_dir}")
            build_data(cfg, steps=ANALYSIS_STEPS)
        summary = build_summary(cfg, has_data)
        write_summary(ROOT / "reports" / "summary.json", summary)
        readme = ROOT / "README.md"
        readme.write_text(fill_readme(readme.read_text(encoding="utf-8"), summary),
                          encoding="utf-8", newline="\n")
        print(json.dumps(summary, indent=2))
    return 0


def build_summary(cfg, has_data: bool) -> dict:
    """Every README number, from the synthetic demo or the real-data reports."""
    reports = cfg.reports_dir
    summary = synthetic_demo()
    summary.update(
        results_label="synthetic market, walk-forward, after costs",
        results_note=(
            f"Simulated market: {summary['n_stocks']} stocks driven by six factors plus a small "
            "persistent stock-specific alpha. Each month the engine re-estimates exposures, risk "
            f"and alpha from the previous {summary['warmup_months']} months only, then trades. "
            f"Figures cover {summary['oos_months']} out-of-sample months with {summary['cost_bps']} "
            "bps costs on every dollar traded. Sharpe assumes a zero risk-free rate. Turnover is "
            "the average monthly one-way turnover after the initial build."),
        attribution_note="Return attribution appears once the real-data backtest has run.",
    )
    sec_loaded = (cfg.data_dir / "edgar" / "facts.parquet").exists()
    summary["status_note"] = (
        "Everything below is computed from real data and written by `make report`."
        if sec_loaded else
        ("The engine runs on real prices and the official factor series, but SEC filings are "
         "not loaded yet, so market caps, value, profitability, investment, quality and sectors "
         "are pending; each section says what it could and could not use."
         if has_data else
         "No real data is loaded yet, so results come from a simulated market."))
    summary["status_note"] += (" Every result in this file is generated from `reports/summary.json`; "
                               "none is typed by hand. Figures quoted from published work link to "
                               "their source.")

    replication_csv = reports / "factor_replication.csv"
    if replication_csv.exists():
        summary.update(replication_summary(pd.read_csv(replication_csv)))
    quality = _read_json(reports / "quality_summary.json")
    if quality:
        summary.update(quality_result=quality_sentence(quality),
                       q_alpha=quality["q_alpha"], q_tstat=quality["q_tstat"])
    backtest = _read_json(reports / "backtest_summary.json") if has_data else None
    risk = _read_json(reports / "risk_summary.json") if has_data else None
    settings = portfolio_settings()
    if backtest:
        summary.update(live_backtest_fields(backtest, settings["risk"]["window_months"],
                                            settings["optimizer"]["cost_bps"]))
        summary["data_source"] = "real"
    summary.update(risk_fields(risk))
    summary.update(efficiency_fields(backtest, risk))
    summary["figures"] = (figures_markdown(reports) if has_data else
                          "_Figures appear here after `make report` runs on real data._")
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
