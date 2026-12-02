"""Is the quality factor real? Fama-MacBeth, spanning alpha with Newey-West t-stats, tear sheet.

Fama-MacBeth asks whether quality predicts next month's returns in the cross-section
after controlling for the other characteristics. The spanning regression asks
whether the quality long-short portfolio earns returns the six known factors
cannot explain (its alpha). Both use Newey-West standard errors, because monthly
coefficient and factor series are autocorrelated.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
# Import the regression class directly: statsmodels.api also loads compiled
# smoothers that Windows Application Control can block, and none are needed here.
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

from .factors import FACTORS, leg_turnover, quality_factor, spread_weights
from .performance import performance_stats
from .signals.transforms import winsorize_zscore

CONTROLS = ["size", "book_to_market", "operating_profitability", "investment", "momentum"]
FACTOR_LABELS = {"mkt_rf": "Market", "smb": "Size", "hml": "Value", "rmw": "Profitability",
                 "cma": "Investment", "mom": "Momentum"}


def default_lags(n_obs: int) -> int:
    """Newey-West (1994) rule of thumb: floor(4 * (T / 100) ^ (2 / 9))."""
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


def newey_west_mean(series: pd.Series, lags: int | None = None) -> dict:
    """Mean of a time series with its Newey-West standard error and t-statistic."""
    values = series.dropna().to_numpy()
    lags = default_lags(len(values)) if lags is None else lags
    fit = OLS(values, np.ones((len(values), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean": float(fit.params[0]), "se": float(fit.bse[0]), "t": float(fit.tvalues[0]),
            "months": len(values), "lags": lags}


def fama_macbeth(panel: pd.DataFrame, regressors: list[str], target: str = "next_return",
                 min_obs: int = 30) -> pd.DataFrame:
    """Monthly cross-sectional OLS of ``target`` on z-scored regressors.

    Each month uses only stocks with every regressor present; regressors are
    winsorized and standardized within that month, so a coefficient is the
    return per one standard deviation of the characteristic. Months with fewer
    than ``min_obs`` stocks are skipped. Returns one row of coefficients per month.
    """
    rows = {}
    for date, month in panel.groupby("date", sort=True):
        complete = month.dropna(subset=regressors + [target])
        if len(complete) < min_obs:
            continue
        x = np.column_stack([np.ones(len(complete))]
                            + [winsorize_zscore(complete[c]).to_numpy() for c in regressors])
        coef, *_ = np.linalg.lstsq(x, complete[target].to_numpy(), rcond=None)
        rows[date] = dict(zip(["intercept"] + regressors, coef), n_stocks=len(complete))
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("date")


def summarize_fama_macbeth(coefficients: pd.DataFrame, lags: int | None = None) -> pd.DataFrame:
    rows = []
    for column in coefficients.columns.drop("n_stocks"):
        stats = newey_west_mean(coefficients[column], lags)
        rows.append({"variable": column, "mean_monthly": stats["mean"], "nw_t": stats["t"],
                     "months": stats["months"], "lags": stats["lags"]})
    return pd.DataFrame(rows)


def spanning_alpha(factor: pd.Series, known: pd.DataFrame, lags: int | None = None) -> dict:
    """Time-series regression of factor returns on known factors, Newey-West errors."""
    data = pd.concat([factor.rename("y"), known], axis=1, join="inner").dropna()
    lags = default_lags(len(data)) if lags is None else lags
    x = add_constant(data[known.columns])
    fit = OLS(data["y"], x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "alpha_monthly": float(fit.params["const"]),
        "alpha_annual": float(fit.params["const"] * 12),
        "alpha_t": float(fit.tvalues["const"]),
        "betas": {k: float(fit.params[k]) for k in known.columns},
        "beta_t": {k: float(fit.tvalues[k]) for k in known.columns},
        "r_squared": float(fit.rsquared),
        "months": int(len(data)),
        "lags": lags,
        "start": data.index.min().strftime("%Y-%m"),
        "end": data.index.max().strftime("%Y-%m"),
    }


def tear_sheet(returns: pd.Series, known: pd.DataFrame, turnover: pd.Series,
               alpha: dict, fm_summary: pd.DataFrame, png_path: Path, md_path: Path) -> dict:
    """One page: growth of $1, drawdown, rolling 12-month return, correlations; plus a table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = returns.dropna()
    stats = performance_stats(returns.to_numpy())
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    rolling = (1 + returns).rolling(12).apply(np.prod, raw=True) - 1
    correlations = known.reindex(returns.index).corrwith(returns).rename(FACTOR_LABELS)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    fig.suptitle(f"Quality factor (high minus low), {returns.index.min():%Y-%m} to "
                 f"{returns.index.max():%Y-%m}", fontsize=13)
    axes[0, 0].plot(wealth.index, wealth.to_numpy(), color="#1f5f99")
    axes[0, 0].set_title("Growth of $1")
    axes[0, 1].fill_between(drawdown.index, drawdown.to_numpy(), 0, color="#b23a3a", alpha=0.6)
    axes[0, 1].set_title(f"Drawdown (max {stats.max_drawdown:.1%})")
    axes[1, 0].bar(rolling.index, rolling.to_numpy(), width=25, color="#5b8c5a")
    axes[1, 0].axhline(0, color="black", linewidth=0.6)
    axes[1, 0].set_title("Rolling 12-month return")
    axes[1, 1].barh(correlations.index, correlations.to_numpy(), color="#6c6c9c")
    axes[1, 1].axvline(0, color="black", linewidth=0.6)
    axes[1, 1].set_xlim(-1, 1)
    axes[1, 1].set_title("Correlation with known factors")
    from matplotlib.ticker import PercentFormatter
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1.0))
    for axis in axes.flat:
        axis.grid(alpha=0.3)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)

    headline = {
        "annual_return": stats.annual_return, "volatility": stats.volatility,
        "sharpe": stats.sharpe, "max_drawdown": stats.max_drawdown,
        "turnover_monthly": float(turnover.mean()) if len(turnover) else float("nan"),
    }
    quality_row = fm_summary.set_index("variable").loc["quality"] if "quality" in set(
        fm_summary["variable"]) else None
    lines = [
        "# Quality factor tear sheet", "",
        f"![tear sheet]({png_path.name})", "",
        "| Measure | Value |", "|---|---|",
        f"| Annual return | {stats.annual_return:.1%} |",
        f"| Volatility | {stats.volatility:.1%} |",
        f"| Sharpe | {stats.sharpe:.2f} |",
        f"| Max drawdown | {stats.max_drawdown:.1%} |",
        f"| Monthly turnover (per leg, one-way) | {headline['turnover_monthly']:.1%} |",
        f"| Alpha vs six factors (annual) | {alpha['alpha_annual']:.1%} (Newey-West t {alpha['alpha_t']:.2f}) |",
        f"| R-squared on six factors | {alpha['r_squared']:.2f} |",
    ]
    if quality_row is not None:
        lines.append(f"| Fama-MacBeth slope per s.d. (monthly) | {quality_row['mean_monthly']:.2%} "
                     f"(Newey-West t {quality_row['nw_t']:.2f}) |")
    lines += ["", "| Factor | Correlation | Loading (t) |", "|---|---|---|"]
    for key, label in FACTOR_LABELS.items():
        if key in alpha["betas"]:
            lines.append(f"| {label} | {correlations.get(label, float('nan')):.2f} | "
                         f"{alpha['betas'][key]:.2f} ({alpha['beta_t'][key]:.1f}) |")
    lines += ["", f"{alpha['months']} months, {alpha['start']} to {alpha['end']}; "
              f"Newey-West lags {alpha['lags']}. Known factors are the official Kenneth French series."]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return headline


def quality_report(panel: pd.DataFrame, official: pd.DataFrame, reports_dir: Path) -> dict | None:
    """Run every Phase 4 test on the quality factor and write the reports.

    Returns the summary written to quality_summary.json, or None without quality data.
    """
    if "quality" not in panel or panel["quality"].notna().sum() == 0:
        return None
    returns = quality_factor(panel)
    if returns.dropna().empty:
        return None
    known = official[[f for f in FACTORS if f in official]]
    alpha = spanning_alpha(returns, known)
    coefficients = fama_macbeth(panel, ["quality"] + CONTROLS)
    fm_summary = summarize_fama_macbeth(coefficients)
    turnover = leg_turnover(spread_weights(panel, "quality", 1), panel)

    reports_dir.mkdir(parents=True, exist_ok=True)
    returns.rename_axis("date").to_csv(reports_dir / "quality_factor_returns.csv")
    fm_summary.to_csv(reports_dir / "quality_fama_macbeth.csv", index=False, float_format="%.5f")
    headline = tear_sheet(returns, known, turnover, alpha, fm_summary,
                          reports_dir / "quality_tearsheet.png", reports_dir / "quality_tearsheet.md")
    fm_quality = fm_summary.set_index("variable").loc["quality"]
    summary = {
        "q_alpha": f"{alpha['alpha_annual']:.1%}",
        "q_tstat": f"{alpha['alpha_t']:.1f}",
        "q_fm_t": f"{fm_quality['nw_t']:.1f}",
        "q_start": alpha["start"], "q_end": alpha["end"], "q_months": alpha["months"],
        "alpha": alpha, **{f"q_{k}": v for k, v in headline.items()},
    }
    (reports_dir / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def quality_sentence(summary: dict) -> str:
    return (f"alpha of {summary['q_alpha']} per year (Newey-West t-stat {summary['q_tstat']}) "
            f"against the five Fama-French factors plus momentum, {summary['q_start']} to "
            f"{summary['q_end']}; Fama-MacBeth t-stat {summary['q_fm_t']} with controls")
