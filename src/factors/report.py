import json
from pathlib import Path

import pandas as pd

FACTOR_NAMES = {"mkt_rf": "market", "smb": "size", "hml": "value", "rmw": "profitability",
                "cma": "investment", "mom": "momentum"}


NOT_MEASURED_YET = "not measured yet"
ATTRIBUTION_NAMES = {"rf": "cash rate", "mkt_rf": "market", "smb": "size", "hml": "value",
                     "rmw": "profitability", "cma": "investment", "mom": "momentum",
                     "residual": "stock-specific residual", "cost": "trading costs"}


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _signed_pct(value: float) -> str:
    """'+1.6%' / '-0.2%', and a plain '0.0%' when it rounds to zero (never '-0.0%')."""
    text = f"{value:+.1%}"
    return "0.0%" if text in ("+0.0%", "-0.0%") else text


def _signal_text(signals: list[str]) -> str:
    names = [s.replace("_", " ") for s in signals]
    return ", ".join(names) if names else "no signal (risk control only)"


def live_backtest_fields(backtest: dict, window: int, cost_bps: float) -> dict:
    """README fields for the real-data backtest (replaces the synthetic demo's)."""
    details, portfolios = backtest["details"], backtest["portfolios"]
    fields = {
        "results_label": "real S&P 500 data, walk-forward, after costs",
        "n_stocks": str(details["median_stocks"]),
        "oos_months": str(details["months"]),
        "first_solve_ms": f"{details['first_solve_ms']:.0f}",
        "solve_ms": f"{details['median_solve_ms']:.1f}",
        "max_violation": f"{details['max_violation']:.1e}",
    }
    for prefix in ("opt", "ew", "cw"):
        stats = portfolios.get(prefix)
        for key, field_name, fmt in (("annual_return", "ret", "{:.1%}"), ("volatility", "vol", "{:.1%}"),
                                     ("sharpe", "sharpe", "{:.2f}"), ("max_drawdown", "dd", "{:.1%}"),
                                     ("turnover", "to", "{:.1%}")):
            fields[f"{prefix}_{field_name}"] = fmt.format(stats[key]) if stats else "n/a"
    momentum_only = details["signals_used"] == ["momentum"]
    notes = [
        f"S&P 500 members from {details['start']} to {details['end']} ({details['months']} months "
        f"out of sample), a median of {details['median_stocks']} stocks with a full {window}-month "
        "return history. Each month the risk model and the signal use only data up to that month "
        "(in live use the official factor series arrive with a short publication delay; see "
        f"Limitations), and every dollar traded costs {cost_bps:.0f} bps.",
        f"Expected returns use {_signal_text(details['signals_used'])}"
        + (" only, because SEC filings are not loaded yet." if momentum_only else "."),
        ("Positions are sector neutral to the equal-weight portfolio."
         if details["sector_neutral"] else "Sector neutrality is off until SEC sector codes are loaded."),
    ]
    if "cw" not in portfolios:
        notes.append("Cap weight needs market caps from SEC filings, so it is not shown yet.")
    notes.append("Sharpe is measured over the one-month T-bill rate from the Kenneth French data "
                 "library; turnover is the average monthly one-way turnover after the first month.")
    fields["results_note"] = " ".join(notes)

    parts = backtest["attribution_annual"]
    ordered = [k for k in ATTRIBUTION_NAMES if k in parts]
    pieces = ", ".join(f"{ATTRIBUTION_NAMES[k]} {_signed_pct(parts[k])}" for k in ordered)
    fields["attribution_note"] = (
        f"Where the optimized portfolio's return came from (average monthly return times 12, "
        f"so it adds up exactly; the table above compounds instead): {pieces}, "
        f"total {parts['total']:.1%}.")
    return fields


def risk_fields(risk: dict | None) -> dict:
    if not risk:
        return {"risk_note": f"Risk model check: {NOT_MEASURED_YET}."}
    band = (1 - (2 / risk["risk_months"]) ** 0.5, 1 + (2 / risk["risk_months"]) ** 0.5)

    def trio(model):
        values = [risk[f"bias_{model}_{k}"] for k in ("equal_weight", "random_long_only",
                                                      "random_long_short")]
        inside = sum(band[0] <= v <= band[1] for v in values)
        return values, inside

    factor, factor_in = trio("factor")
    sample, sample_in = trio("ledoit_wolf")
    return {"risk_note": (
        f"Out of sample over {risk['risk_months']} months ({risk['risk_start']} to {risk['risk_end']}, "
        f"median {risk['median_stocks']} stocks), the factor model's bias statistic was "
        f"{factor[0]:.2f} for the equal-weight portfolio, {factor[1]:.2f} for random long-only and "
        f"{factor[2]:.2f} for random long-short portfolios ({factor_in} of 3 inside the 95% band of "
        f"{band[0]:.2f} to {band[1]:.2f}). The Ledoit-Wolf sample covariance scored {sample[0]:.2f}, "
        f"{sample[1]:.2f} and {sample[2]:.2f} ({sample_in} of 3 inside). A value above 1 means risk "
        "was underpredicted. The band is 1 ± √(2/T) with T the number of months: if returns were "
        "normal, the standard deviation of T standardized returns would have a standard error of "
        "about 1/√(2T), so 1 ± 1.96/√(2T) ≈ 1 ± √(2/T) covers 95%. Fat-tailed returns widen it.")}


def efficiency_fields(backtest: dict | None, risk: dict | None) -> dict:
    fields = {key: NOT_MEASURED_YET for key in
              ("eff_factor_risk", "eff_dpp", "eff_shrinkage", "eff_turnover")}
    fields.update(eff_warm="not measured: Clarabel reuses its workspace, not the previous solution",
                  eff_bulk=NOT_MEASURED_YET, eff_duckdb="not measured", eff_rank="not measured")
    if backtest and "risk_form_benchmark" in backtest:
        b = backtest["risk_form_benchmark"]
        fields["eff_factor_risk"] = (
            f"{b['n_stocks']} stocks, {b['n_factors']} factors: {b['covariance_entries']:,} covariance "
            f"entries vs {b['factor_parameters']:,} model parameters. Solver time alone "
            f"{b['textbook_solver_ms']:.0f} ms (full covariance) vs {b['factor_solver_ms']:.0f} ms "
            f"(factor form), {b['solver_speedup']:.1f}x. Per month including setup "
            f"{b['textbook_ms']:.0f} ms vs {b['factor_steady_ms']:.0f} ms ({b['speedup']:.1f}x), but "
            "that gap also counts recompiling the full-covariance problem every month. "
            f"Same weights to {b['max_weight_difference']:.0e}")
    if backtest:
        d = backtest["details"]
        fields["eff_dpp"] = (f"first solve {d['first_solve_ms']:.0f} ms (includes compiling), "
                             f"then {d['median_solve_ms']:.0f} ms median")
        fields["eff_turnover"] = (f"not an A/B test; optimized monthly turnover "
                                  f"{backtest['portfolios']['opt']['turnover']:.1%}")
    if risk:
        fields["eff_shrinkage"] = (
            f"bias {risk['bias_factor_random_long_only']:.2f} (factor model) vs "
            f"{risk['bias_ledoit_wolf_random_long_only']:.2f} (Ledoit-Wolf sample) on random "
            "long-only portfolios; 1 = calibrated")
    return fields


def figures_markdown(reports_dir: Path) -> str:
    figures = [("backtest.png", "Backtest: growth of $1 and return by source"),
               ("risk_model.png", "Risk model: predicted vs realized volatility"),
               ("quality_tearsheet.png", "Quality factor tear sheet")]
    lines = [f"![{alt}](reports/{name})" for name, alt in figures if (reports_dir / name).exists()]
    return "\n\n".join(lines) if lines else "_Figures appear here after `make report` runs on real data._"


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def replication_summary(table: pd.DataFrame) -> dict:
    """README-ready replication sentence and per-factor correlations from the CSV table."""
    if "correlation" not in table:
        table = table.assign(correlation=float("nan"))
    built = table.dropna(subset=["correlation"])
    summary = {f"corr_{row.factor}": f"{row.correlation:.2f}" for row in built.itertuples()}
    if built.empty:
        summary["replication_result"] = "not yet measured (needs the live data loaders)"
        return summary
    parts = ", ".join(f"{FACTOR_NAMES[row.factor]} {row.correlation:.2f} "
                      f"({row.start} to {row.end}, {int(row.months)} months)"
                      for row in built.itertuples())
    sentence = f"correlations of {parts}"
    if built["method"].str.contains("stand-in").any():
        sentence += ", using equal-weighted stand-ins until SEC filings are loaded"
    missing = [FACTOR_NAMES[f] for f in table["factor"] if f not in set(built["factor"])]
    if missing:
        sentence += f"; {', '.join(missing)} not built yet"
    summary["replication_result"] = sentence
    return summary
