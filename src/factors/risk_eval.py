"""Out-of-sample test of volatility forecasts: factor model versus Ledoit-Wolf sample covariance.

Each month t, both models are estimated from the ``window`` months ending at t.
Test portfolios are formed from that month's index members, and each model's
predicted volatility is compared with the portfolio's realized excess return in
month t + 1. The bias statistic is the standard deviation of
realized / predicted: 1 means forecasts are right on average, above 1 means risk
was underpredicted. With T independent forecasts, a well-calibrated model's
bias falls inside 1 +/- sqrt(2 / T) about 95% of the time.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .risk import RiskModel, complete_window, estimate_risk_model, ledoit_wolf_covariance

PORTFOLIO_TYPES = ["equal_weight", "random_long_only", "random_long_short"]


@dataclass
class RiskEvaluation:
    table: pd.DataFrame        # one row per (model, portfolio type)
    equal_weight: pd.DataFrame  # monthly predicted vol by model, and realized return


def make_test_portfolios(n_stocks: int, rng: np.random.Generator, n_random: int = 20,
                    names: int = 50) -> dict[str, np.ndarray]:
    """Weight matrices (portfolios x stocks) for each portfolio type."""
    names = min(names, n_stocks)
    long_only = np.zeros((n_random, n_stocks))
    long_short = np.zeros((n_random, n_stocks))
    for i in range(n_random):
        chosen = rng.choice(n_stocks, names, replace=False)
        long_only[i, chosen] = rng.dirichlet(np.ones(names))
        longs, shorts = chosen[: names // 2], chosen[names // 2:]
        long_short[i, longs] = rng.dirichlet(np.ones(len(longs)))
        long_short[i, shorts] = -rng.dirichlet(np.ones(len(shorts)))
    return {"equal_weight": np.full((1, n_stocks), 1.0 / n_stocks),
            "random_long_only": long_only, "random_long_short": long_short}


def factor_variances(model: RiskModel, weights: np.ndarray) -> np.ndarray:
    exposures = weights @ model.exposures
    return (np.einsum("pk,kl,pl->p", exposures, model.factor_cov, exposures)
            + (weights ** 2) @ model.specific_variance)


def evaluate_risk_models(excess: pd.DataFrame, factors: pd.DataFrame,
                         members: dict[pd.Timestamp, set[str]] | None = None,
                         window: int = 60, n_random: int = 20, min_stocks: int = 50,
                         seed: int = 0) -> RiskEvaluation:
    """Walk forward through months; see the module docstring.

    excess:  months x stocks excess returns (NaN where a stock has no return).
    factors: months x factors, same month-end index.
    members: optional universe per month; stocks outside it are ignored that month.
    """
    rng = np.random.default_rng(seed)
    factors = factors.dropna()
    dates = excess.index.intersection(factors.index)
    excess = excess.loc[dates]
    records, ew_rows = [], []
    for i in range(window - 1, len(dates) - 1):
        today, next_month = dates[i], dates[i + 1]
        estimation = excess.iloc[i - window + 1: i + 1]
        if members is not None:
            estimation = estimation[[c for c in estimation.columns if c in members.get(today, set())]]
        estimation = complete_window(estimation)
        if estimation.shape[1] < min_stocks:
            continue
        model = estimate_risk_model(estimation, factors.loc[estimation.index])
        sample = ledoit_wolf_covariance(estimation.to_numpy())
        realized_next = excess.loc[next_month, estimation.columns].fillna(0.0).to_numpy()

        for kind, weights in make_test_portfolios(estimation.shape[1], rng, n_random).items():
            predicted = {"factor": factor_variances(model, weights),
                         "ledoit_wolf": np.einsum("pi,ij,pj->p", weights, sample, weights)}
            realized = weights @ realized_next
            for name, variance in predicted.items():
                for value, var in zip(realized, variance):
                    records.append((name, kind, today, value / np.sqrt(var)))
            if kind == "equal_weight":
                ew_rows.append({"date": next_month, "realized": realized[0],
                                "factor": np.sqrt(predicted["factor"][0]),
                                "ledoit_wolf": np.sqrt(predicted["ledoit_wolf"][0]),
                                "n_stocks": estimation.shape[1]})

    z = pd.DataFrame(records, columns=["model", "portfolio", "date", "z"])
    rows = []
    for (model, kind), group in z.groupby(["model", "portfolio"], sort=False):
        months = group["date"].nunique()
        band = np.sqrt(2 / months)
        bias = group["z"].std(ddof=1)
        rows.append({"model": model, "portfolio": kind, "forecasts": len(group), "months": months,
                     "bias": bias, "band_low": 1 - band, "band_high": 1 + band,
                     "within_band": bool(abs(bias - 1) <= band)})
    ew = pd.DataFrame(ew_rows, columns=["date", "realized", "factor", "ledoit_wolf", "n_stocks"])
    return RiskEvaluation(pd.DataFrame(rows), ew.set_index("date"))


def plot_risk_evaluation(evaluation: RiskEvaluation, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ew = evaluation.equal_weight
    realized_vol = ew["realized"].rolling(12).std() * np.sqrt(12)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [2, 1]})
    left.plot(ew.index, ew["factor"] * np.sqrt(12), label="Factor model (predicted)", color="#1f5f99")
    left.plot(ew.index, ew["ledoit_wolf"] * np.sqrt(12), label="Ledoit-Wolf sample (predicted)",
              color="#c07a1a")
    left.plot(realized_vol.index, realized_vol, label="Realized (trailing 12 months)", color="black",
              linewidth=1)
    left.yaxis.set_major_formatter(PercentFormatter(1.0))
    left.set_title("Equal-weight portfolio: predicted vs realized volatility (annualized)")
    left.legend(fontsize=8)
    left.grid(alpha=0.3)

    table = evaluation.table
    kinds = PORTFOLIO_TYPES
    x = np.arange(len(kinds))
    for offset, (model, color) in zip((-0.2, 0.2), (("factor", "#1f5f99"), ("ledoit_wolf", "#c07a1a"))):
        values = [table.query("model == @model and portfolio == @k")["bias"].squeeze() for k in kinds]
        right.bar(x + offset, values, width=0.4, color=color, label=model.replace("_", "-"))
    band = table.groupby("portfolio")[["band_low", "band_high"]].first().reindex(kinds)
    for i, (low, high) in enumerate(band.to_numpy()):
        right.fill_between([i - 0.45, i + 0.45], low, high, color="grey", alpha=0.25, linewidth=0)
    right.axhline(1, color="black", linewidth=0.7)
    right.set_xticks(x, ["Equal\nweight", "Random\nlong-only", "Random\nlong-short"])
    right.set_title("Bias statistic (1 = calibrated)\ngrey: 95% band", fontsize=10)
    right.legend(fontsize=8)
    right.grid(alpha=0.3, axis="y")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_risk_reports(evaluation: RiskEvaluation, reports_dir: Path) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    evaluation.table.to_csv(reports_dir / "risk_model_evaluation.csv", index=False, float_format="%.4f")
    plot_risk_evaluation(evaluation, reports_dir / "risk_model.png")
    table = evaluation.table.set_index(["model", "portfolio"])
    summary = {
        "risk_months": int(table["months"].max()),
        "risk_start": evaluation.equal_weight.index.min().strftime("%Y-%m"),
        "risk_end": evaluation.equal_weight.index.max().strftime("%Y-%m"),
        "median_stocks": int(evaluation.equal_weight["n_stocks"].median()),
    }
    for model in ("factor", "ledoit_wolf"):
        for kind in PORTFOLIO_TYPES:
            summary[f"bias_{model}_{kind}"] = round(float(table.loc[(model, kind), "bias"]), 3)
    (reports_dir / "risk_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
