import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from factors.attribution import factor_attribution


def test_pure_factor_return_has_zero_residual():
    rng = np.random.default_rng(0)
    exposures = rng.normal(size=(12, 3))
    factor_returns = rng.normal(0, 0.02, size=(12, 3))
    portfolio = (exposures * factor_returns).sum(axis=1)
    result = factor_attribution(portfolio, exposures, factor_returns)
    assert result["contributions"].shape == (12, 3)
    assert np.allclose(result["residual"], 0.0, atol=1e-12)


def test_planted_residual_is_recovered():
    exposures = np.array([[1.0, 0.5], [1.2, -0.3]])
    factor_returns = np.array([[0.02, 0.01], [-0.01, 0.03]])
    planted = np.array([0.004, -0.002])
    portfolio = (exposures * factor_returns).sum(axis=1) + planted
    result = factor_attribution(portfolio, exposures, factor_returns)
    assert np.allclose(result["residual"], planted, atol=1e-12)
    assert np.allclose(result["contributions"][0], [0.02, 0.005])


returns = st.floats(-0.5, 0.5, allow_nan=False)


@settings(max_examples=50)
@given(st.integers(1, 24).flatmap(lambda t: st.tuples(
    arrays(float, t, elements=returns),
    arrays(float, (t, 4), elements=st.floats(-3, 3, allow_nan=False)),
    arrays(float, (t, 4), elements=returns),
)))
def test_contributions_plus_residual_sum_to_total(data):
    portfolio, exposures, factor_returns = data
    result = factor_attribution(portfolio, exposures, factor_returns)
    total = result["contributions"].sum(axis=1) + result["residual"]
    assert np.allclose(total, portfolio, atol=1e-9)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        factor_attribution(np.zeros(2), np.zeros((2, 3)), np.zeros((3, 2)))
