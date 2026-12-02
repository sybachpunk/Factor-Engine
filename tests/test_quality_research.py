import json

import numpy as np
import pandas as pd
import pytest

from factors.factors import FACTORS, leg_turnover, quality_factor
from factors.research import (fama_macbeth, newey_west_mean, quality_report, quality_sentence,
                              spanning_alpha, summarize_fama_macbeth)

MONTHS = pd.date_range("2015-01-31", periods=72, freq="ME")
LABELS = MONTHS + pd.offsets.MonthEnd(1)


def research_panel(n=120, seed=7, slope=0.004):
    """Quality predicts next month's return by ``slope`` per standard deviation."""
    rng = np.random.default_rng(seed)
    frames = []
    for date in MONTHS:
        quality = rng.normal(size=n)
        frames.append(pd.DataFrame({
            "date": date, "ticker": [f"T{i:03d}" for i in range(n)],
            "market_cap": rng.lognormal(10, 1, n), "quality": quality,
            "size": rng.normal(size=n), "book_to_market": rng.normal(size=n),
            "operating_profitability": rng.normal(size=n), "investment": rng.normal(size=n),
            "momentum": rng.normal(size=n),
            "next_return": slope * (quality - quality.mean()) / quality.std() + rng.normal(0, 0.02, n),
        }))
    return pd.concat(frames, ignore_index=True)


def official_factors(seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.005, 0.03, (len(LABELS), len(FACTORS))),
                        index=LABELS, columns=FACTORS).assign(rf=0.001)


def test_fama_macbeth_recovers_planted_slope_and_ignores_noise():
    coefficients = fama_macbeth(research_panel(), ["quality", "size", "momentum"])
    summary = summarize_fama_macbeth(coefficients).set_index("variable")
    assert len(coefficients) == len(MONTHS)
    assert summary.loc["quality", "mean_monthly"] == pytest.approx(0.004, abs=0.0006)
    assert summary.loc["quality", "nw_t"] > 8
    assert abs(summary.loc["size", "nw_t"]) < 3 and abs(summary.loc["momentum", "nw_t"]) < 3


def test_fama_macbeth_skips_thin_months():
    panel = research_panel(n=20)
    assert fama_macbeth(panel, ["quality"], min_obs=30).empty


def test_newey_west_matches_ols_for_iid_and_widens_for_autocorrelation():
    rng = np.random.default_rng(0)
    iid = pd.Series(rng.normal(0.01, 0.05, 600))
    naive_se = iid.std(ddof=1) / np.sqrt(len(iid))
    assert newey_west_mean(iid)["se"] == pytest.approx(naive_se, rel=0.15)
    shocks = rng.normal(0, 0.05, 600)
    ar = np.zeros(600)
    for t in range(1, 600):
        ar[t] = 0.7 * ar[t - 1] + shocks[t]
    ar = pd.Series(ar)
    assert newey_west_mean(ar)["se"] > 1.5 * ar.std(ddof=1) / np.sqrt(len(ar))


def test_spanning_alpha_separates_alpha_from_loadings():
    known = official_factors()[FACTORS]
    rng = np.random.default_rng(1)
    factor = 0.003 + 0.5 * known["hml"] - 0.3 * known["mom"] + rng.normal(0, 0.002, len(known))
    result = spanning_alpha(factor, known)
    assert result["alpha_annual"] == pytest.approx(0.036, abs=0.004)
    assert result["betas"]["hml"] == pytest.approx(0.5, abs=0.03)
    assert result["betas"]["mom"] == pytest.approx(-0.3, abs=0.03)
    assert result["alpha_t"] > 5 and result["r_squared"] > 0.9


def test_turnover_zero_for_unchanged_weights_and_one_for_full_swap():
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])
    panel = pd.DataFrame({"date": np.repeat(dates, 4), "ticker": list("ABCD") * 3, "next_return": 0.0})
    same = pd.DataFrame({"date": np.repeat(dates, 2), "ticker": ["A", "B"] * 3,
                         "leg": "long", "weight": 0.5})
    assert leg_turnover(same, panel).to_numpy() == pytest.approx(0.0)
    swap = same.copy()
    swap.loc[swap["date"] == dates[1], "ticker"] = ["C", "D"]
    assert leg_turnover(swap, panel).to_numpy() == pytest.approx([1.0, 1.0])


def test_quality_factor_earns_planted_spread():
    returns = quality_factor(research_panel()).dropna()
    assert len(returns) == len(MONTHS) and returns.mean() > 0


def test_quality_report_writes_every_artifact(tmp_path):
    summary = quality_report(research_panel(), official_factors(), tmp_path)
    for name in ["quality_tearsheet.png", "quality_tearsheet.md", "quality_fama_macbeth.csv",
                 "quality_factor_returns.csv", "quality_summary.json"]:
        assert (tmp_path / name).exists(), name
    saved = json.loads((tmp_path / "quality_summary.json").read_text(encoding="utf-8"))
    assert saved["q_alpha"].endswith("%") and float(saved["q_tstat"]) > 2
    assert "Newey-West" in quality_sentence(saved)
    assert "Alpha vs six factors" in (tmp_path / "quality_tearsheet.md").read_text(encoding="utf-8")


def test_quality_report_skips_without_scores(tmp_path):
    panel = research_panel().assign(quality=np.nan)
    assert quality_report(panel, official_factors(), tmp_path) is None
