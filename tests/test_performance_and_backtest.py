import numpy as np
import pytest

from factors.backtest import MonthInputs, drift_weights, run_backtest, run_fixed_targets
from factors.optimize import MonthlyOptimizer
from factors.performance import performance_stats


def test_drawdown_is_relative_to_peak():
    # wealth 1 -> 1.5 -> 0.75: a 50% loss from the peak
    assert performance_stats([0.5, -0.5]).max_drawdown == pytest.approx(0.5)


def test_sharpe_and_volatility_known_values():
    stats = performance_stats([0.01, 0.03])
    assert stats.volatility == pytest.approx(np.std([0.01, 0.03], ddof=1) * np.sqrt(12))
    assert stats.sharpe == pytest.approx(0.02 * 12 / stats.volatility)
    assert stats.annual_return == pytest.approx((1.01 * 1.03) ** 6 - 1)


def test_drift_weights_follow_returns():
    drifted = drift_weights(np.array([0.5, 0.5]), np.array([0.10, -0.10]))
    assert np.allclose(drifted, [0.55, 0.45])


def test_buy_and_hold_trades_only_once():
    rng = np.random.default_rng(0)
    realized = rng.normal(0.01, 0.05, (6, 4))
    weights = [np.full(4, 0.25)]
    for row in realized[:-1]:
        weights.append(drift_weights(weights[-1], row))
    result = run_fixed_targets(np.array(weights), realized, cost_bps=10.0)
    assert result.turnover[0] == pytest.approx(0.5)   # building from cash: one-way = 1 / 2
    assert np.allclose(result.turnover[1:], 0.0, atol=1e-12)


def test_costs_are_charged_on_every_dollar_traded():
    realized = np.zeros((1, 2))
    result = run_fixed_targets(np.array([[0.5, 0.5]]), realized, cost_bps=10.0)
    assert result.returns[0] == pytest.approx(-1.0 * 10 / 10_000)


def test_optimizer_backtest_uses_each_months_inputs():
    n = 4
    realized = np.zeros((2, n))
    favour_first = np.array([0.05, 0.0, 0.0, 0.0])
    favour_last = favour_first[::-1].copy()
    common = dict(exposures=np.ones((n, 1)), factor_cov=np.array([[0.01]]),
                  specific_variance=np.full(n, 0.01))
    months = [MonthInputs(expected=favour_first, **common),
              MonthInputs(expected=favour_last, **common)]
    optimizer = MonthlyOptimizer(n, 1, lambda_risk=0.1, lambda_turnover=0.0, position_cap=0.5)
    result = run_backtest(months, realized, optimizer)
    assert result.weights[0].argmax() == 0
    assert result.weights[1].argmax() == n - 1
    assert all(s.max_violation < 1e-6 for s in result.solves)
