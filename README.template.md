# Why Stocks Move Together, and a Portfolio Built on It

A research engine that breaks stock returns into a few common drivers (factors),
tests a new one of its own, and builds a risk-controlled portfolio each month.

> **Status.** {{status_note}}

## What this is, in plain English
Most of a stock's daily move is not about the company. It is the whole market
rising, small companies outrunning large ones, cheap stocks catching up, or
recent winners continuing to win. Researchers call these shared drivers factors.
Once you know how much of each factor a stock carries, you can predict much of
its behavior and control the risk of a whole portfolio.

## Why this project is in my portfolio
- Rebuilds the Fama-French factors from public data and checks them against the
  official series. Result: {{replication_result}}.
- Tests an original quality factor against the known factors with Newey-West
  t-statistics. Result: {{quality_result}}.
- Solves a {{n_stocks}}-stock monthly portfolio in {{solve_ms}} ms (median, after
  a one-time {{first_solve_ms}} ms compile), with constraint violations of at
  most {{max_violation}}.

## Results at a glance ({{results_label}})
{{results_note}}

| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | Monthly turnover |
|---|---|---|---|---|---|
| Optimized | {{opt_ret}} | {{opt_vol}} | {{opt_sharpe}} | {{opt_dd}} | {{opt_to}} |
| Equal weight | {{ew_ret}} | {{ew_vol}} | {{ew_sharpe}} | {{ew_dd}} | {{ew_to}} |
| Cap weight | {{cw_ret}} | {{cw_vol}} | {{cw_sharpe}} | {{cw_dd}} | {{cw_to}} |

{{attribution_note}}

## Does the risk model work?
{{risk_note}}

{{figures}}

## How it works
1. Collect prices and company filings, each stamped with the day the public saw it.
2. Score stocks on size, value, profitability, investment, momentum, and quality.
3. Turn scores into factor returns and check them against academic originals.
4. Model risk with factors instead of thousands of pairwise correlations.
5. Each month, pick the best mix of stocks within risk and trading limits.
6. Explain the results: factor contributions plus residual return.

## The traps, and how this repo avoids them
| Trap | Plain-English version | Guard | Built yet? |
|---|---|---|---|
| Look-ahead in filings | Using a report before it was published | Filed-date as-of joins with a one-business-day lag, leak tests | Yes |
| Look-ahead in the backtest | Using the future to pick today's portfolio | Walk-forward estimation windows | Yes |
| Survivorship | Ignoring companies that failed | Historical membership; losses reported each year in `reports/universe_coverage.csv` | Measured, not fixed: free data lacks most delisted names |
| Factor zoo | Hundreds of published factors, many fake | Fama-MacBeth with controls, alpha vs six known factors, Newey-West t-stats | Built; runs once SEC filings are loaded |
| Unstable risk estimates | Too many correlations, too little data | Factor risk model, shrinkage, out-of-sample bias test | Yes |
| Ignoring costs | Paper profits from frantic trading | Turnover penalty and a cost on every dollar traded | Yes |

## Efficiencies that are easy to miss
"Expected effect" is the hypothesis; "Measured here" is what this repo found.

| Optimization | Why it is easy to miss | Expected effect | Measured here | Where else it applies |
| --- | --- | --- | --- | --- |
| Factor-exposure risk | Passing the full N by N covariance to quad_form is the textbook form | Far fewer parameters; faster and better conditioned | {{eff_factor_risk}} | Low-rank adaptation, matrix factorization |
| Parametrized cvxpy problem | Rebuilding the problem each month is simpler to write | The compiled problem is reused (requires the covariance's square root so the problem stays DPP) | {{eff_dpp}} | Dispatch, scheduling, model predictive control |
| Solver warm starts | Off by default and rarely mentioned | Fewer iterations for consecutive similar months | {{eff_warm}} | Re-planning loops and routing |
| SEC bulk companyfacts export | A per-company API is common in tutorials | One download instead of hundreds of rate-limited calls | {{eff_bulk}} | Bulk exports for CRM, SharePoint, or ticketing |
| DuckDB ASOF JOIN | pandas merge_asof works on small data | Multi-threaded, out-of-core point-in-time joins | {{eff_duckdb}} | Telemetry joins and slowly changing dimensions |
| Rank or winsorize signals | Raw values look more informative | One outlier cannot dominate a month | {{eff_rank}} | Feature scaling and score ensembles |
| L1 turnover penalty | Costs are often added only after a backtest | Sparse trades; most positions stay unchanged | {{eff_turnover}} | Change-minimizing updates and inventory rebalancing |
| Covariance shrinkage and factor structure | Sample covariance is the default | Lower forecast error and a better-conditioned matrix | {{eff_shrinkage}} | Anomaly detection and sensor networks |

## Glossary
- **Factor:** a shared driver of returns, measured as the return of a long-short portfolio (for example, cheap stocks minus expensive ones).
- **Exposure (beta):** how strongly a stock moves with a factor.
- **Alpha:** return left over after accounting for known factors.
- **Long-short portfolio:** owns some stocks and bets against others, so the market's overall move mostly cancels out.
- **Covariance:** how pairs of stocks move together; it sets a portfolio's risk.
- **Shrinkage:** pulling noisy estimates toward a simpler structure so they behave better out of sample.
- **Mean-variance optimization:** choosing weights that trade expected return against risk.
- **Turnover:** the share of the portfolio traded each month.
- **Sector neutral:** the portfolio holds each sector in the same proportion as its benchmark.
- **Point-in-time:** using only information that was public on the date in question.

## Run it yourself
```bash
export SEC_USER_AGENT="Your Name you@example.com"   # replace with your own; SEC fair access requires a contact
export FACTOR_DATA_DIR=/path/outside/cloud/sync # optional; the SEC bulk file is over 1 GB
uv sync
make data      # downloads and builds everything (or: --steps universe,prices,french,...)
make report    # re-runs the analysis on cached data and rewrites this README
make test
```

## Limitations
Free data misses most delisted stocks, so early years lean toward survivors, and
there are no delisting returns. Fundamentals are annual and quarterly only, used
as first reported. Sectors are a coarse SIC mapping, not GICS. The risk model is
estimated with the official factor series, which in live use are published with
a short delay. Next: liquidity-aware costs, alternative data, and a Bayesian
blend of factor forecasts.

## Questions this project prepares me to answer
Why use a factor risk model? What does shrinkage fix? How do you know a new
factor is real? What is the multiple-testing problem in finance research?

## Data sources and license
Code is licensed under Apache-2.0 (see `LICENSE`). Data is downloaded at run
time and not redistributed here: S&P 500 membership from
[fja05680/sp500](https://github.com/fja05680/sp500) (MIT), company filings from
SEC EDGAR, prices from Yahoo Finance via `yfinance`, and factor returns from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
Each source's own terms apply.
