import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from factors.report_template import fill_readme
from factors.risk import estimate_exposures
from factors.signals.quality import quality_score
from factors.signals.transforms import (empirical_bayes_shrink, grouped_rank, grouped_winsorize,
                                        grouped_zscore, winsorize, winsorize_rank, winsorize_zscore)


def test_estimate_exposures_recovers_planted_betas_and_alpha():
    rng = np.random.default_rng(3)
    factors = rng.normal(0, 0.03, (60, 3))
    betas = rng.normal(1.0, 0.3, (5, 3))
    alpha = np.array([0.01, 0.0, -0.005, 0.002, 0.0])
    estimate = estimate_exposures(alpha + factors @ betas.T, factors)
    assert np.allclose(estimate.betas, betas, atol=1e-10)
    assert np.allclose(estimate.alpha, alpha, atol=1e-10)
    assert np.allclose(estimate.specific_variance, 0.0, atol=1e-20)


def test_empirical_bayes_shrinks_pure_noise_to_zero():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 2000)
    shrunk = empirical_bayes_shrink(noise, np.full(2000, 0.01 ** 2))
    assert np.abs(shrunk).max() < 0.1 * np.abs(noise).max()


def test_empirical_bayes_keeps_clean_signal():
    signal = np.linspace(-0.05, 0.05, 101)
    assert np.allclose(empirical_bayes_shrink(signal, np.full(101, 1e-12)), signal, rtol=1e-6)


def test_winsorize_zscore_limits_an_outlier():
    values = pd.Series(np.r_[np.linspace(-1, 1, 99), 1e6])
    scored = winsorize_zscore(values)
    assert scored.abs().max() < 5
    assert scored.mean() == pytest.approx(0.0, abs=1e-12)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 4),
                          st.one_of(st.none(), st.integers(-5, 5).map(float),
                                    st.floats(-1e6, 1e6, allow_nan=False))),
                min_size=1, max_size=300))
def test_grouped_transforms_match_per_group_versions(rows):
    groups = pd.Series([g for g, _ in rows])
    values = pd.Series([np.nan if v is None else v for _, v in rows], dtype=float)
    expected_clip = values.groupby(groups).transform(winsorize)
    expected_rank = values.groupby(groups).transform(winsorize_rank)
    expected_z = values.groupby(groups).transform(winsorize_zscore)
    pd.testing.assert_series_equal(grouped_winsorize(values, groups), expected_clip, check_names=False)
    pd.testing.assert_series_equal(grouped_rank(values, groups).fillna(0.0), expected_rank,
                                   check_names=False)
    pd.testing.assert_series_equal(grouped_zscore(values, groups), expected_z, check_names=False,
                                   atol=1e-9)


def test_higher_accruals_lower_quality():
    frame = pd.DataFrame({"date": ["2024-01-31"] * 3, "accruals": [0.1, 0.2, 0.3]})
    score = quality_score(frame, min_components=1)
    assert score.iloc[0] > score.iloc[1] > score.iloc[2]


def test_quality_needs_two_components_by_default():
    frame = pd.DataFrame({"date": ["2024-01-31"] * 3,
                          "gross_profitability": [0.1, 0.2, 0.3],
                          "accruals": [0.05, np.nan, 0.01],
                          "earnings_stability": np.nan})
    score = quality_score(frame)
    assert score.notna().tolist() == [True, False, True]
    assert score.iloc[2] > score.iloc[0]        # more profitable and fewer accruals


README_SAMPLE = (
    "Sharpe <!--{{sharpe}}-->0.10<!--/--> and {braces} stay. <!-- ordinary comment -->\n"
    "<!--{{note}}-->\n"
    "Old paragraph\nover two lines.\n"
    "<!--/-->\n"
)


def test_fill_readme_replaces_only_marked_values():
    filled = fill_readme(README_SAMPLE, {"sharpe": "0.79", "note": "New *paragraph*."})
    assert filled == (
        "Sharpe <!--{{sharpe}}-->0.79<!--/--> and {braces} stay. <!-- ordinary comment -->\n"
        "<!--{{note}}-->\n"
        "New *paragraph*.\n"
        "<!--/-->\n"
    )


def test_fill_readme_is_idempotent_and_handles_special_characters():
    summary = {"sharpe": "0.79", "note": r"Cost \1 and $5 ± √2"}
    once = fill_readme(README_SAMPLE, summary)
    assert fill_readme(once, summary) == once
    assert r"Cost \1 and $5 ± √2" in once


def test_fill_readme_refuses_missing_values():
    with pytest.raises(KeyError, match="missing: note"):
        fill_readme(README_SAMPLE, {"sharpe": "1"})
