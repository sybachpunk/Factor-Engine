"""Walk-forward backtest on real data: optimized versus equal weight and cap weight.

Each month t, using only data up to t:
  1. Risk model from the previous ``window_months`` of excess returns of the
     stocks that are index members at t and have a full window.
  2. Expected returns = ic * residual volatility * composite signal z-score.
  3. Optimize (sector neutral to the equal-weight portfolio when sectors exist),
     trading from the weights that drifted over the past month.
  4. Earn month t + 1 returns, net of costs on every dollar traded.
Returns are attributed to the six known factors through the portfolio's
exposures at t and the official factor returns in t + 1; the rest is residual.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .attribution import factor_attribution
from .factors import FACTORS
from .optimize import MonthlyOptimizer, SolveResult
from .performance import performance_stats
from .risk import RiskModel, complete_window, estimate_risk_model

SIGNAL_COLUMNS = ["book_to_market", "momentum", "operating_profitability", "investment", "quality"]


@dataclass
class Book:
    """A portfolio's holdings, carried between months and drifting with returns."""
    weights: dict[str, float] = field(default_factory=dict)

    def rebalance(self, target: dict[str, float], total_returns: dict[str, float],
                  cost_bps: float) -> tuple[float, float, float]:
        """Trade to ``target``, earn one month, drift. Returns (net, gross, one-way turnover)."""
        names = set(target) | set(self.weights)
        traded = sum(abs(target.get(n, 0.0) - self.weights.get(n, 0.0)) for n in names)
        gross = sum(w * total_returns.get(n, 0.0) for n, w in target.items())
        growth = 1.0 + gross
        self.weights = {n: w * (1 + total_returns.get(n, 0.0)) / growth for n, w in target.items()}
        return gross - traded * cost_bps / 10_000, gross, traded / 2


@dataclass
class LiveBacktest:
    returns: pd.DataFrame          # net returns: opt, ew, cw (index = month earned)
    turnover: pd.DataFrame         # one-way turnover per portfolio
    attribution: pd.DataFrame      # optimized: rf, factor contributions, residual, cost
    solves: list[SolveResult]
    details: dict
    last_model: RiskModel | None = None       # final month's inputs, for benchmarking
    last_expected: np.ndarray | None = None


def monthly_excess_returns(daily_prices: pd.DataFrame, risk_free: pd.Series) -> pd.DataFrame:
    """Months x tickers of total return minus the risk-free rate."""
    from .signals.characteristics import monthly_prices
    adj = monthly_prices(daily_prices)["adj_close"]
    total = adj / adj.shift(1) - 1
    return total.sub(risk_free.reindex(total.index), axis=0)


def composite_signal(month: pd.DataFrame, signs: dict[str, float],
                     min_coverage: float) -> tuple[pd.Series, list[str]]:
    """Average of the signed z-scores of the signals that enough stocks have."""
    used = [c for c in signs if c in month and month[c].notna().mean() >= min_coverage
            and f"{c}_z" in month]
    if not used:
        return pd.Series(0.0, index=month.index), []
    parts = [signs[c] * month[f"{c}_z"].where(month[c].notna()) for c in used]
    return pd.concat(parts, axis=1).mean(axis=1).fillna(0.0), used


def run_live_backtest(panel: pd.DataFrame, excess: pd.DataFrame, factors: pd.DataFrame,
                      settings: dict, sectors: dict[str, str] | None = None) -> LiveBacktest:
    """``factors``: the official monthly series (six factors plus rf), month-end index."""
    risk_cfg, signal_cfg, opt_cfg = settings["risk"], settings["signal"], settings["optimizer"]
    window = risk_cfg["window_months"]
    risk_free = factors["rf"] if "rf" in factors else pd.Series(0.0, index=factors.index)
    factors = factors[[f for f in FACTORS if f in factors]].dropna()
    dates = excess.index.intersection(factors.index)
    panel = panel.set_index(["date", "ticker"]).sort_index()
    panel_dates = set(panel.index.get_level_values(0))

    # Pass 1: risk models and inputs per month (needed first to size the optimizer).
    months = []
    for i in range(window - 1, len(dates) - 1):
        today, next_month = dates[i], dates[i + 1]
        if today not in panel_dates:
            continue
        members = panel.loc[today].index
        estimation = excess.iloc[i - window + 1: i + 1]
        estimation = complete_window(estimation[[t for t in members if t in estimation.columns]])
        if estimation.shape[1] < risk_cfg["min_stocks"]:
            continue
        model = estimate_risk_model(estimation, factors.loc[estimation.index])
        month = panel.loc[today].reindex(model.tickers)
        score, used = composite_signal(month, signal_cfg["signs"], signal_cfg["min_coverage"])
        expected = signal_cfg["ic"] * np.sqrt(model.specific_variance) * score.to_numpy()
        months.append((today, next_month, model, expected, month, used))
    if not months:
        raise RuntimeError("No month had enough stocks with a full estimation window")

    use_sectors = bool(sectors) and opt_cfg.get("sector_neutral", True)
    labels = {t: sectors.get(t, "Unknown") for t in panel.index.get_level_values(1)} if use_sectors else {}
    n_sectors = len(set(labels.values())) if use_sectors else 0
    optimizer = MonthlyOptimizer(
        max(len(m[2].tickers) for m in months), len(factors.columns),
        lambda_risk=opt_cfg["lambda_risk"], lambda_turnover=opt_cfg["lambda_turnover"],
        position_cap=opt_cfg["position_cap"], gross_cap=opt_cfg["gross_cap"], n_sectors=n_sectors)

    books = {"opt": Book(), "ew": Book(), "cw": Book()}
    cost = opt_cfg["cost_bps"]
    rows, turnover_rows, attribution_rows, solves = [], [], [], []
    missing_next = 0
    for today, next_month, model, expected, month, used in months:
        tickers = model.tickers
        excess_next = excess.loc[next_month, tickers]
        missing_next += int(excess_next.isna().sum())
        rf_next = float(risk_free.get(next_month, 0.0))
        rf_next = rf_next if not np.isnan(rf_next) else 0.0
        total_next = (excess_next.fillna(0.0) + rf_next).to_dict()   # no return -> flat

        current = np.array([books["opt"].weights.get(t, 0.0) for t in tickers])
        equal = np.full(len(tickers), 1.0 / len(tickers))
        result = optimizer.solve(
            expected, model.exposures, model.factor_cov, model.specific_variance, current,
            sectors=[labels[t] for t in tickers] if use_sectors else None,
            sector_benchmark=equal if use_sectors else None)
        solves.append(result)

        targets = {"opt": dict(zip(tickers, result.weights)), "ew": dict(zip(tickers, equal))}
        caps = month["market_cap"] if "market_cap" in month else pd.Series(dtype=float)
        if caps.notna().mean() > 0.9:
            caps = caps.fillna(0.0)
            targets["cw"] = dict(zip(tickers, (caps / caps.sum()).to_numpy()))
        row, turns = {"date": next_month}, {"date": next_month}
        for name, target in targets.items():
            net, gross, one_way = books[name].rebalance(target, total_next, cost)
            row[name], turns[name] = net, one_way
            if name == "opt":
                cash = rf_next * result.weights.sum()
                attribution_rows.append({
                    "date": next_month, "rf": cash, "excess": gross - cash, "cost": net - gross,
                    "total": net, "exposures": model.exposures.T @ result.weights,
                    "factors": factors.loc[next_month, model.factor_names].to_numpy()})
        rows.append(row)
        turnover_rows.append(turns)

    returns = pd.DataFrame(rows).set_index("date")
    attribution = _attribute(attribution_rows, list(factors.columns))
    details = {
        "months": len(returns), "start": returns.index.min().strftime("%Y-%m"),
        "end": returns.index.max().strftime("%Y-%m"),
        "median_stocks": int(np.median([len(m[2].tickers) for m in months])),
        "signals_used": sorted({s for m in months for s in m[5]}),
        "sector_neutral": use_sectors, "n_sectors": n_sectors,
        "missing_next_returns": missing_next,
        "first_solve_ms": solves[0].elapsed_ms,
        "median_solve_ms": float(np.median([s.elapsed_ms for s in solves[1:]] or [solves[0].elapsed_ms])),
        "max_violation": max(s.max_violation for s in solves),
    }
    return LiveBacktest(returns, pd.DataFrame(turnover_rows).set_index("date"),
                        attribution, solves, details,
                        last_model=months[-1][2], last_expected=months[-1][3])


def _attribute(rows: list[dict], factor_names: list[str]) -> pd.DataFrame:
    """Columns: rf, one per factor, residual, cost, total (they sum to total)."""
    split = factor_attribution(np.array([r["excess"] for r in rows]),
                               np.vstack([r["exposures"] for r in rows]),
                               np.vstack([r["factors"] for r in rows]))
    frame = pd.DataFrame(split["contributions"], columns=factor_names,
                         index=pd.DatetimeIndex([r["date"] for r in rows], name="date"))
    frame.insert(0, "rf", [r["rf"] for r in rows])
    frame["residual"] = split["residual"]
    frame["cost"] = [r["cost"] for r in rows]
    frame["total"] = [r["total"] for r in rows]
    return frame


def plot_backtest(result: LiveBacktest, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = {"opt": "Optimized", "ew": "Equal weight", "cw": "Cap weight"}
    colors = {"opt": "#1f5f99", "ew": "#5b8c5a", "cw": "#c07a1a"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [2, 1]})
    for column in result.returns.columns:
        wealth = (1 + result.returns[column].dropna()).cumprod()
        left.plot(wealth.index, wealth.to_numpy(), label=labels[column], color=colors[column])
    left.set_title("Growth of $1, after costs")
    left.legend(fontsize=8)
    left.grid(alpha=0.3)

    names = {"rf": "Cash rate", "mkt_rf": "Market", "smb": "Size", "hml": "Value",
             "rmw": "Profitability", "cma": "Investment", "mom": "Momentum",
             "residual": "Residual (stock-specific)", "cost": "Trading costs"}
    parts = result.attribution.drop(columns=["total"]).mean() * 12
    right.barh([names.get(p, p) for p in parts.index], parts.to_numpy(), color=["#888888"] + ["#6c6c9c"] * (len(parts) - 3)
               + ["#b23a3a", "#444444"])
    right.axvline(0, color="black", linewidth=0.6)
    right.xaxis.set_major_formatter(PercentFormatter(1.0))
    right.set_title("Optimized: average annual return by source")
    right.grid(alpha=0.3, axis="x")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_backtest_reports(result: LiveBacktest, reports_dir: Path) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    result.returns.join(result.turnover.add_suffix("_turnover")).to_csv(
        reports_dir / "backtest_returns.csv", float_format="%.6f")
    result.attribution.to_csv(reports_dir / "backtest_attribution.csv", float_format="%.6f")
    plot_backtest(result, reports_dir / "backtest.png")
    summary = {"details": result.details, "portfolios": {}}
    risk_free = result.attribution["rf"]
    for name in result.returns.columns:
        series = result.returns[name].dropna()
        stats = performance_stats(series.to_numpy(), risk_free_per_period=risk_free.reindex(
            series.index).fillna(0.0).to_numpy())
        summary["portfolios"][name] = {
            "annual_return": stats.annual_return, "volatility": stats.volatility,
            "sharpe": stats.sharpe, "max_drawdown": stats.max_drawdown,
            "turnover": float(result.turnover[name].iloc[1:].mean()), "months": len(series)}
    summary["attribution_annual"] = (result.attribution.mean() * 12).to_dict()
    (reports_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
