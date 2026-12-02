import importlib.util

import pytest

from factors.config import ROOT, DataConfig, load_data_config
from factors.report import efficiency_fields, live_backtest_fields, risk_fields
from factors.report_template import MARKER, fill_readme, marked_keys

BACKTEST = {
    "details": {"months": 176, "start": "2012-02", "end": "2026-09", "median_stocks": 407,
                "signals_used": ["momentum"], "sector_neutral": False, "first_solve_ms": 331.0,
                "median_solve_ms": 24.6, "max_violation": 1.7e-7},
    "portfolios": {name: {"annual_return": 0.13, "volatility": 0.15, "sharpe": 0.79,
                          "max_drawdown": 0.2, "turnover": 0.18} for name in ("opt", "ew")},
    "attribution_annual": {"rf": 0.016, "mkt_rf": 0.079, "rmw": -0.00004, "residual": 0.034,
                           "cost": -0.004, "total": 0.125},
    "risk_form_benchmark": {"n_stocks": 490, "n_factors": 6, "covariance_entries": 120295,
                            "factor_parameters": 3451, "textbook_ms": 273.0, "factor_steady_ms": 20.0,
                            "speedup": 13.6, "textbook_solver_ms": 60.0, "factor_solver_ms": 15.0,
                            "solver_speedup": 4.0, "max_weight_difference": 8.1e-6},
}
RISK = {"risk_months": 176, "risk_start": "2012-02", "risk_end": "2026-09", "median_stocks": 407,
        **{f"bias_{m}_{k}": v for m, values in
           (("factor", (1.093, 1.068, 0.961)), ("ledoit_wolf", (1.154, 1.121, 0.988)))
           for k, v in zip(("equal_weight", "random_long_only", "random_long_short"), values)}}


def test_live_fields_disclose_what_is_missing():
    fields = live_backtest_fields(BACKTEST, window=60, cost_bps=10)
    assert fields["cw_ret"] == "n/a" and fields["opt_sharpe"] == "0.79"
    assert "Signal: momentum." in fields["results_note"]
    assert ("Waiting on SEC filings: a signal beyond momentum, sector neutrality, "
            "the cap-weight benchmark.") in fields["results_note"]
    assert "10 bps" in fields["results_note"]
    assert "market +7.9%" in fields["attribution_note"]
    assert "profitability 0.0%" in fields["attribution_note"]      # never "-0.0%"


def test_risk_fields_count_band_hits():
    note = risk_fields(RISK)["risk_note"]
    assert "factor model 1.09 / 1.07 / 0.96 (3 of 3 inside the 95% band)" in note
    assert "Ledoit-Wolf sample covariance 1.15 / 1.12 / 0.99 (1 of 3 inside)" in note
    assert "The band, 0.89 to 1.11," in note
    assert "not measured" in risk_fields(None)["risk_note"]


def test_efficiency_fields_only_claim_what_was_measured():
    measured = efficiency_fields(BACKTEST, RISK)
    assert "120,295" in measured["eff_factor_risk"]
    # The solver-only speedup is reported separately from the one that includes recompiling.
    assert "Solver alone 60 vs 15 ms (4.0x)" in measured["eff_factor_risk"]
    assert "also counts recompiling" in measured["eff_factor_risk"]
    assert measured["eff_bulk"] == "not measured yet"
    unmeasured = efficiency_fields(None, None)
    assert all(v.startswith("not measured") for v in unmeasured.values())


def test_readme_values_all_come_from_the_summary(tmp_path, monkeypatch):
    """Every marked value in the real README.md can be filled, even with no data loaded."""
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "scripts" / "run_all.py")
    run_all = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_all)
    monkeypatch.setenv("FACTOR_DATA_DIR", str(tmp_path / "data"))
    base = load_data_config()
    cfg = DataConfig(raw=base.raw, data_dir=base.data_dir, reports_dir=tmp_path / "reports")
    summary = run_all.build_summary(cfg, has_data=False)
    original = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(marked_keys(original)) >= 30
    readme = fill_readme(original, summary)                  # raises if any value is missing
    assert "synthetic market" in readme and "No real data is loaded yet" in readme
    # Prose outside the markers is untouched.
    outside = lambda text: MARKER.sub("", text)
    assert outside(readme) == outside(original)


def test_block_markers_sit_on_their_own_lines():
    """A line starting with '<!--' (even indented) is raw HTML in Markdown and can cut a
    paragraph or list item short, so any marker that opens a line must be alone on it."""
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("<!--"):
            assert stripped.endswith("-->") and stripped.count("<!--") == 1, line
