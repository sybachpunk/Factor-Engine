# Why Stocks Move Together, and a Portfolio Built on It

A research engine that breaks stock returns into a few common drivers (factors),
tests a new one of its own, and builds a risk-controlled portfolio each month.

> **Status.** <!--{{status_note}}-->The engine runs on real prices and the official factor series, but SEC filings are not loaded yet, so market caps, value, profitability, investment, quality and sectors are pending; each section says what it could and could not use. Every result in this file is generated from `reports/summary.json`; none is typed by hand. Figures quoted from published work link to their source.<!--/-->

## What this is, in plain English
Most of a stock's daily move is not about the company. It is the whole market
rising, small companies outrunning large ones, cheap stocks catching up, or
recent winners continuing to win. Researchers call these shared drivers factors.
Once you know how much of each factor a stock carries, you can predict much of
its behavior and control the risk of a whole portfolio.

## Why this project is in my portfolio
- Rebuilds the five [Fama-French factors][ff2015] plus [momentum][carhart1997]
  from public data and checks them against the official series from the
  [Kenneth R. French Data Library][french]. Result: <!--{{replication_result}}-->correlations of market 0.96 (2007-02 to 2026-09, 236 months), momentum 0.93 (2008-02 to 2026-09, 224 months), using equal-weighted stand-ins until SEC filings are loaded; size, value, profitability, investment not built yet<!--/-->.
- Tests an original quality factor, built from gross profitability
  ([Novy-Marx 2013][novymarx2013]), low accruals ([Sloan 1996][sloan1996]) and
  steady earnings, with [Fama-MacBeth][fm1973] regressions and its alpha against
  those six factors, using [Newey-West][nw1987] t-statistics. Result: <!--{{quality_result}}-->not yet measured (needs SEC filings, which are not loaded yet)<!--/-->.
- Solves each month's portfolio (a median of <!--{{n_stocks}}-->407<!--/--> stocks) in <!--{{solve_ms}}-->25.7<!--/--> ms
  (median, after a one-time <!--{{first_solve_ms}}-->355<!--/--> ms compile), with constraint
  violations of at most <!--{{max_violation}}-->1.7e-07<!--/-->. Timings are wall-clock on one machine
  and vary between runs.

## Results at a glance (<!--{{results_label}}-->real S&P 500 data, walk-forward, after costs<!--/-->)
<!--{{results_note}}-->
S&P 500 members from 2012-02 to 2026-09 (176 months out of sample), a median of 407 stocks with a full 60-month return history. Each month the risk model and the signal use only data up to that month (in live use the official factor series arrive with a short publication delay; see Limitations), and every dollar traded costs 10 bps. Expected returns use momentum only, because SEC filings are not loaded yet. Sector neutrality is off until SEC sector codes are loaded. Cap weight needs market caps from SEC filings, so it is not shown yet. Sharpe is measured over the one-month T-bill rate from the Kenneth French data library; turnover is the average monthly one-way turnover after the first month.
<!--/-->

| Portfolio | Annual return | Volatility | Sharpe | Max drawdown | Monthly turnover |
|---|---|---|---|---|---|
| Optimized | <!--{{opt_ret}}-->13.3%<!--/--> | <!--{{opt_vol}}-->15.2%<!--/--> | <!--{{opt_sharpe}}-->0.79<!--/--> | <!--{{opt_dd}}-->20.0%<!--/--> | <!--{{opt_to}}-->18.4%<!--/--> |
| Equal weight | <!--{{ew_ret}}-->13.1%<!--/--> | <!--{{ew_vol}}-->15.1%<!--/--> | <!--{{ew_sharpe}}-->0.79<!--/--> | <!--{{ew_dd}}-->26.9%<!--/--> | <!--{{ew_to}}-->2.8%<!--/--> |
| Cap weight | <!--{{cw_ret}}-->n/a<!--/--> | <!--{{cw_vol}}-->n/a<!--/--> | <!--{{cw_sharpe}}-->n/a<!--/--> | <!--{{cw_dd}}-->n/a<!--/--> | <!--{{cw_to}}-->n/a<!--/--> |

<!--{{attribution_note}}-->
Where the optimized portfolio's return came from (average monthly return times 12, so it adds up exactly; the table above compounds instead): cash rate +1.6%, market +7.9%, size -0.2%, value +0.3%, profitability 0.0%, investment +0.8%, momentum +0.2%, stock-specific residual +3.4%, trading costs -0.5%, total 13.7%.
<!--/-->

## Does the risk model work?
<!--{{risk_note}}-->
Out of sample over 176 months (2012-02 to 2026-09, median 407 stocks), the factor model's bias statistic was 1.09 for the equal-weight portfolio, 1.07 for random long-only and 0.96 for random long-short portfolios (3 of 3 inside the 95% band of 0.89 to 1.11). The Ledoit-Wolf sample covariance scored 1.15, 1.12 and 0.99 (1 of 3 inside). A value above 1 means risk was underpredicted. The band is 1 ± √(2/T) with T the number of months: if returns were normal, the standard deviation of T standardized returns would have a standard error of about 1/√(2T), so 1 ± 1.96/√(2T) ≈ 1 ± √(2/T) covers 95%. Fat-tailed returns widen it.
<!--/-->

<!--{{figures}}-->
![Backtest: growth of $1 and return by source](reports/backtest.png)

![Risk model: predicted vs realized volatility](reports/risk_model.png)
<!--/-->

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
| Factor zoo | Hundreds of published factors (316 catalogued by [Harvey, Liu & Zhu 2016][hlz2016]), many likely false | Fama-MacBeth with controls, alpha vs six known factors, Newey-West t-stats | Built; runs once SEC filings are loaded |
| Unstable risk estimates | Too many correlations, too little data | Factor risk model, [Ledoit-Wolf][lw2004] shrinkage, out-of-sample bias test | Yes |
| Ignoring costs | Paper profits from frantic trading | Turnover penalty and a cost on every dollar traded | Yes |

## Efficiencies that are easy to miss
"Expected effect" is the hypothesis; "Measured here" is what this repo found.

| Optimization | Why it is easy to miss | Expected effect | Measured here | Where else it applies |
| --- | --- | --- | --- | --- |
| Factor-exposure risk | Passing the full N by N covariance to quad_form is the textbook form | Far fewer parameters; faster and better conditioned | <!--{{eff_factor_risk}}-->490 stocks, 6 factors: 120,295 covariance entries vs 3,451 model parameters. Solver time alone 199 ms (full covariance) vs 23 ms (factor form), 8.7x. Per month including setup 282 ms vs 25 ms (11.2x), but that gap also counts recompiling the full-covariance problem every month. Same weights to 8e-06<!--/--> | Low-rank adaptation, matrix factorization |
| Parametrized cvxpy problem | Rebuilding the problem each month is simpler to write | The compiled problem is reused (requires the covariance's square root so the problem stays DPP) | <!--{{eff_dpp}}-->first solve 355 ms (includes compiling), then 26 ms median<!--/--> | Dispatch, scheduling, model predictive control |
| Solver warm starts | Off by default and rarely mentioned | Fewer iterations for consecutive similar months | <!--{{eff_warm}}-->not measured: Clarabel reuses its workspace, not the previous solution<!--/--> | Re-planning loops and routing |
| SEC bulk companyfacts export | A per-company API is common in tutorials | One download instead of hundreds of rate-limited calls | <!--{{eff_bulk}}-->not measured yet<!--/--> | Bulk exports for CRM, SharePoint, or ticketing |
| DuckDB ASOF JOIN | pandas merge_asof works on small data | Multi-threaded, out-of-core point-in-time joins | <!--{{eff_duckdb}}-->not measured<!--/--> | Telemetry joins and slowly changing dimensions |
| Rank or winsorize signals | Raw values look more informative | One outlier cannot dominate a month | <!--{{eff_rank}}-->not measured<!--/--> | Feature scaling and score ensembles |
| L1 turnover penalty | Costs are often added only after a backtest | Sparse trades; most positions stay unchanged | <!--{{eff_turnover}}-->not an A/B test; optimized monthly turnover 18.4%<!--/--> | Change-minimizing updates and inventory rebalancing |
| Covariance shrinkage and factor structure | Sample covariance is the default | Lower forecast error and a better-conditioned matrix | <!--{{eff_shrinkage}}-->bias 1.07 (factor model) vs 1.12 (Ledoit-Wolf sample) on random long-only portfolios; 1 = calibrated<!--/--> | Anomaly detection and sensor networks |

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
The SEC's [fair-access rules][sec-access] ask automated clients to declare a
User-Agent with contact details and to stay at or below 10 requests per second;
the client here sends `SEC_USER_AGENT` and stays at 8.

```bash
export SEC_USER_AGENT="Your Name you@example.com"   # replace with your own contact
export FACTOR_DATA_DIR=/path/outside/cloud/sync # optional; keeps large downloads out of synced folders
uv sync
make data      # downloads and builds everything (or: --steps universe,prices,french,...)
make report    # re-runs the analysis on cached data and refreshes the numbers in this README
make test
```

Every result in this README sits between a pair of hidden HTML comment markers
that name the value (view the raw file to see them). `make report` replaces only
what is between the markers, so the prose can be edited like any README while
the numbers always come from `reports/summary.json`.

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
[SEC EDGAR][sec-apis], prices from Yahoo Finance via `yfinance`, and factor
returns and the one-month T-bill rate from the [Kenneth R. French Data Library][french].
Each source's own terms apply.

## References
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1), 57–82. [doi:10.1111/j.1540-6261.1997.tb03808.x][carhart1997]
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1–22. [doi:10.1016/j.jfineco.2014.10.010][ff2015]
- Fama, E. F., & MacBeth, J. D. (1973). Risk, return, and equilibrium: Empirical tests. *Journal of Political Economy* 81(3), 607–636. [doi:10.1086/260061][fm1973]
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). …and the cross-section of expected returns. *Review of Financial Studies* 29(1), 5–68. [doi:10.1093/rfs/hhv059][hlz2016]
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365–411. [doi:10.1016/S0047-259X(03)00096-4][lw2004]
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. [doi:10.2307/1913610][nw1987]
- Novy-Marx, R. (2013). The other side of value: The gross profitability premium. *Journal of Financial Economics* 108(1), 1–28. [doi:10.1016/j.jfineco.2013.01.003][novymarx2013]
- Sloan, R. G. (1996). Do stock prices fully reflect information in accruals and cash flows about future earnings? *The Accounting Review* 71(3), 289–315. [JSTOR 248290][sloan1996]
- U.S. Securities and Exchange Commission. [Accessing EDGAR Data][sec-access] and [EDGAR Application Programming Interfaces][sec-apis].
- Kenneth R. French. [Data Library][french].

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
