import numpy as np

from factors.optimize import MonthlyOptimizer, psd_sqrt

LOOSE = {"position_cap": 10.0, "gross_cap": 100.0, "lambda_turnover": 0.0}


def closed_form_full_investment(expected, covariance, lambda_risk):
    """argmax mu'w - lambda w'Sw subject to sum(w) = 1."""
    inverse = np.linalg.inv(covariance)
    ones = np.ones(len(expected))
    multiplier = (ones @ inverse @ expected - 2 * lambda_risk) / (ones @ inverse @ ones)
    return inverse @ (expected - multiplier * ones) / (2 * lambda_risk)


def test_problem_is_dpp_so_it_compiles_once():
    assert MonthlyOptimizer(50, 4).problem.is_dpp()


def test_psd_sqrt_handles_singular_matrix():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    root = psd_sqrt(singular)
    assert np.allclose(root @ root.T, singular, atol=1e-12)


def test_diagonal_risk_matches_closed_form():
    optimizer = MonthlyOptimizer(3, 1, lambda_risk=1.0, **LOOSE)
    expected = np.array([0.10, 0.05, 0.0])
    result = optimizer.solve(expected, np.zeros((3, 1)), np.zeros((1, 1)),
                             np.ones(3), current=np.zeros(3))
    # w_i = (mu_i - nu) / 2 with nu = (0.15 - 2) / 3
    assert np.allclose(result.weights, [0.358333, 0.333333, 0.308333], atol=1e-5)


def test_factor_risk_matches_full_covariance_closed_form():
    rng = np.random.default_rng(1)
    n, k, lambda_risk = 6, 2, 2.0
    exposures = rng.normal(size=(n, k))
    factor_cov = np.array([[0.04, 0.01], [0.01, 0.02]])
    specific = rng.uniform(0.01, 0.05, n)
    expected = rng.normal(0.0, 0.02, n)
    optimizer = MonthlyOptimizer(n, k, lambda_risk=lambda_risk, **LOOSE)
    result = optimizer.solve(expected, exposures, factor_cov, specific, np.zeros(n))
    covariance = exposures @ factor_cov @ exposures.T + np.diag(specific)
    assert np.allclose(result.weights, closed_form_full_investment(expected, covariance, lambda_risk),
                       atol=1e-5)


def test_caps_bind_and_violations_are_tiny():
    n = 10
    optimizer = MonthlyOptimizer(n, 1, lambda_risk=0.01, position_cap=0.2, gross_cap=1.6)
    result = optimizer.solve(np.linspace(-0.1, 0.1, n), np.ones((n, 1)), np.array([[0.01]]),
                             np.full(n, 0.01), np.ones(n) / n)
    assert result.status == "optimal"
    assert result.max_violation < 1e-6
    assert abs(result.weights.sum() - 1.0) < 1e-6
    assert np.abs(result.weights).max() <= 0.2 + 1e-6
    assert np.abs(result.weights).sum() <= 1.6 + 1e-6


def test_large_turnover_penalty_keeps_current_portfolio():
    n = 5
    current = np.ones(n) / n
    optimizer = MonthlyOptimizer(n, 1, lambda_turnover=1.0, position_cap=1.0)
    result = optimizer.solve(np.linspace(0, 0.01, n), np.ones((n, 1)), np.array([[0.01]]),
                             np.full(n, 0.01), current)
    assert np.allclose(result.weights, current, atol=1e-6)


def test_dollar_neutral():
    optimizer = MonthlyOptimizer(2, 1, dollar_neutral=True, position_cap=0.6)
    result = optimizer.solve(np.array([0.1, 0.0]), np.ones((2, 1)), np.array([[0.01]]),
                             np.full(2, 0.01), np.zeros(2))
    assert abs(result.weights.sum()) < 1e-6
    assert result.weights[0] > 0 > result.weights[1]
