# Factor Engine

A point-in-time research engine that splits stock returns into common drivers
(factors), tests a factor of its own, and builds a risk-controlled S&P 500
portfolio each month. Most of a stock's move comes from the market, size, value
or momentum rather than the company itself; measuring those exposures lets you
predict behavior and control a portfolio's risk.

> **Status.** <!--{{status_note}}-->Computed from real prices and the official factor series. SEC filings are not loaded, so market caps, value, profitability, investment, quality and sectors are pending. Every result is written by `make report`, never by hand; quoted figures link to their source.<!--/-->

## Stubbed: run it with your own data
This repository ships the engine, its tests and the reports from one run, but
**no data**: downloads are not committed and the SEC contact is a placeholder
(`you@example.com`). To try it yourself, either:

- **Fetch the public data** with your own contact. The SEC's
  [fair-access rules][sec-access] ask for one and allow up to 10 requests per
  second; the client stays at 8.
  ```bash
  export SEC_USER_AGENT="Your Name you@example.com"   # your own name and email
  export FACTOR_DATA_DIR=/path/for/data                # optional; default ./data
  uv sync
  make data && make report && make test               # or: uv run python scripts/run_all.py --data, then --report
  ```
- **Plug in your own data.** Put these files in `FACTOR_DATA_DIR`, with the same
  ticker spelling in each, and run `make report`:

  | File | Columns |
  |---|---|
  | `prices.parquet` | `date, ticker, close, adj_close, volume, split`: daily; `close` split-adjusted, `adj_close` also dividend-adjusted, `split` the ratio on split days and 1.0 otherwise |
  | `universe/monthly_members.parquet` | `date, ticker`: index members at each month end |
  | `french/ff_monthly.parquet` | `date, mkt_rf, smb, hml, rmw, cma, mom, rf`: month ends, decimals |
  | `edgar/facts.parquet`, `edgar/ticker_cik.parquet` | optional fundamentals, in the layout `make data` writes |
  | `edgar/sectors.parquet` | optional `ticker, sector`, for sector neutrality |

`make report` reruns the analysis and refreshes every number below. Each sits
between hidden HTML comment markers (view the raw file); edit the text around
them freely.

## Headline results
- **Factor replication.** The five [Fama-French factors][ff2015] plus
  [momentum][carhart1997], rebuilt from public data and compared with the
  [official series][french]: <!--{{replication_result}}-->correlations of market 0.96 (2007-02 to 2026-09, 236 months), momentum 0.93 (2008-02 to 2026-09, 224 months), using equal-weighted stand-ins until SEC filings are loaded; size, value, profitability, investment not built yet<!--/-->.
- **Original quality factor.** Gross profitability ([Novy-Marx 2013][novymarx2013]),
  low accruals ([Sloan 1996][sloan1996]) and steady earnings, tested with
  [Fama-MacBeth][fm1973] regressions and alpha against those six factors, using
  [Newey-West][nw1987] t-statistics: <!--{{quality_result}}-->not yet measured (needs SEC filings, which are not loaded yet)<!--/-->.
- **Optimizer.** Each month's portfolio (median <!--{{n_stocks}}-->407<!--/--> stocks) solves
  in <!--{{solve_ms}}-->22.2<!--/--> ms after a one-time <!--{{first_solve_ms}}-->307<!--/--> ms compile,
  with constraint violations of at most <!--{{max_violation}}-->1.7e-07<!--/-->. Wall-clock times on one machine.

## Backtest (<!--{{results_label}}-->real S&P 500 data, walk-forward, after costs<!--/-->)
<!--{{results_note}}-->
S&P 500 members, 2012-02 to 2026-09 (176 months out of sample, median 407 stocks with 60 months of history). Risk model and signal are re-estimated monthly from past data only; every dollar traded costs 10 bps. Signal: momentum. Waiting on SEC filings: a signal beyond momentum, sector neutrality, the cap-weight benchmark. Sharpe is over the one-month T-bill; turnover is monthly one-way.
<!--/-->

| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | Monthly turnover |
|---|---|---|---|---|---|
| Optimized | <!--{{opt_ret}}-->13.3%<!--/--> | <!--{{opt_vol}}-->15.2%<!--/--> | <!--{{opt_sharpe}}-->0.79<!--/--> | <!--{{opt_dd}}-->20.0%<!--/--> | <!--{{opt_to}}-->18.4%<!--/--> |
| Equal weight | <!--{{ew_ret}}-->13.1%<!--/--> | <!--{{ew_vol}}-->15.1%<!--/--> | <!--{{ew_sharpe}}-->0.79<!--/--> | <!--{{ew_dd}}-->26.9%<!--/--> | <!--{{ew_to}}-->2.8%<!--/--> |
| Cap weight | <!--{{cw_ret}}-->n/a<!--/--> | <!--{{cw_vol}}-->n/a<!--/--> | <!--{{cw_sharpe}}-->n/a<!--/--> | <!--{{cw_dd}}-->n/a<!--/--> | <!--{{cw_to}}-->n/a<!--/--> |

<!--{{attribution_note}}-->
Optimized return by source (monthly average × 12, so it sums exactly; the table compounds): cash rate +1.6%, market +7.9%, size -0.2%, value +0.3%, profitability 0.0%, investment +0.8%, momentum +0.2%, stock-specific residual +3.4%, trading costs -0.5%; total 13.7%.
<!--/-->

## Does the risk model work?
<!--{{risk_note}}-->
Bias statistic out of sample, 176 months (2012-02 to 2026-09), for equal-weight / random long-only / random long-short portfolios: factor model 1.09 / 1.07 / 0.96 (3 of 3 inside the 95% band), Ledoit-Wolf sample covariance 1.15 / 1.12 / 0.99 (1 of 3 inside). 1 means calibrated and above 1 means risk was underpredicted. The band, 0.89 to 1.11, is 1 ± √(2/T): the 95% range for normal returns, since the standard deviation of T standardized returns has a standard error of about 1/√(2T). Fat tails widen it.
<!--/-->

<!--{{figures}}-->
![Backtest: growth of $1 and return by source](reports/backtest.png)

![Risk model: predicted vs realized volatility](reports/risk_model.png)
<!--/-->

## How it guards against the usual traps
| Trap | Guard | Status |
|---|---|---|
| Look-ahead in filings | Filed-date as-of joins with a one-business-day lag; leak tests | Done |
| Look-ahead in the backtest | Walk-forward estimation windows | Done |
| Survivorship | Historical membership; yearly losses in `reports/universe_coverage.csv` | Measured, not fixed: free data lacks most delisted names |
| Factor zoo (316 factors catalogued by [Harvey, Liu & Zhu 2016][hlz2016]) | Fama-MacBeth with controls, alpha vs six factors, Newey-West t-stats | Built; needs SEC filings |
| Unstable risk estimates | Factor risk model, [Ledoit-Wolf][lw2004] shrinkage, out-of-sample bias test | Done |
| Ignoring costs | Turnover penalty and a cost on every dollar traded | Done |

## Efficiencies, measured
| Efficiency | Measured here |
|---|---|
| Factor-form risk instead of the full N×N covariance | <!--{{eff_factor_risk}}-->490 stocks, 6 factors: 120,295 covariance entries vs 3,451 parameters. Solver alone 183 vs 15 ms (12.3x); per month with setup 265 vs 17 ms (15.4x, which also counts recompiling the full form). Same weights to 8e-06<!--/--> |
| cvxpy problem compiled once with parameters (DPP) | <!--{{eff_dpp}}-->first solve 307 ms (compiles), then 22 ms median<!--/--> |
| Ledoit-Wolf shrinkage and factor structure | <!--{{eff_shrinkage}}-->bias 1.07 (factor model) vs 1.12 (sample) on random long-only portfolios; 1 = calibrated<!--/--> |
| L1 turnover penalty | <!--{{eff_turnover}}-->no A/B test; optimized turnover 18.4% a month<!--/--> |

Also used, not measured: solver warm starts (Clarabel reuses its workspace, not
the last solution), the SEC bulk `companyfacts.zip` download, DuckDB `ASOF JOIN`
and rank/winsorize transforms.

**Glossary.** *Factor*: a shared return driver, measured as a long-short
portfolio return. *Exposure (beta)*: how strongly a stock moves with a factor.
*Alpha*: return left after known factors. *Shrinkage*: pulling noisy estimates
toward a simpler structure. *Turnover*: share of the portfolio traded per month.
*Point-in-time*: using only information public on that date.

## Limitations
Free data misses most delisted stocks and their final returns, so early years
favor survivors. Fundamentals are used as first reported; sectors are a coarse
SIC mapping, not GICS; the official factor series used by the risk model arrive
with a short delay in live use.

## Sources, license and references
Code is Apache-2.0 (see `LICENSE`). Data is fetched at run time, not
redistributed: S&P 500 membership from [fja05680/sp500](https://github.com/fja05680/sp500)
(MIT), filings from [SEC EDGAR][sec-apis], prices from Yahoo Finance via
`yfinance`, and factors and the one-month T-bill rate from the
[Kenneth R. French Data Library][french]. Each source's terms apply.

- Carhart (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1), 57–82. [doi][carhart1997]
- Fama & French (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1–22. [doi][ff2015]
- Fama & MacBeth (1973). Risk, return, and equilibrium: Empirical tests. *Journal of Political Economy* 81(3), 607–636. [doi][fm1973]
- Harvey, Liu & Zhu (2016). …and the cross-section of expected returns. *Review of Financial Studies* 29(1), 5–68. [doi][hlz2016]
- Ledoit & Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365–411. [doi][lw2004]
- Newey & West (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. [doi][nw1987]
- Novy-Marx (2013). The other side of value: The gross profitability premium. *Journal of Financial Economics* 108(1), 1–28. [doi][novymarx2013]
- Sloan (1996). Do stock prices fully reflect information in accruals and cash flows about future earnings? *The Accounting Review* 71(3), 289–315. [JSTOR][sloan1996]

[carhart1997]: https://doi.org/10.1111/j.1540-6261.1997.tb03808.x
[ff2015]: https://doi.org/10.1016/j.jfineco.2014.10.010
[fm1973]: https://doi.org/10.1086/260061
[hlz2016]: https://doi.org/10.1093/rfs/hhv059
[lw2004]: https://doi.org/10.1016/S0047-259X(03)00096-4
[nw1987]: https://doi.org/10.2307/1913610
[novymarx2013]: https://doi.org/10.1016/j.jfineco.2013.01.003
[sloan1996]: https://www.jstor.org/stable/248290
[sec-access]: https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
[sec-apis]: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
[french]: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
