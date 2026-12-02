"""Monthly rebalancing with drift, turnover and linear costs.

Each period: trade from the drifted weights to the target, pay
``cost_bps`` on every dollar traded, earn target-weight returns, then let the
weights drift with those returns into the next period.
"""
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .optimize import MonthlyOptimizer, SolveResult


@dataclass(frozen=True)
class MonthInputs:
    """Everything the optimizer may know at the start of one month."""
    expected: np.ndarray
    exposures: np.ndarray
    factor_cov: np.ndarray
    specific_variance: np.ndarray


@dataclass
class BacktestResult:
    returns: np.ndarray          # (T,) net of costs
    turnover: np.ndarray         # (T,) one-way: half the sum of absolute trades
    weights: np.ndarray          # (T, N) held during each period
    solves: list[SolveResult] = field(default_factory=list)


def drift_weights(weights: np.ndarray, period_returns: np.ndarray) -> np.ndarray:
    """Weights at the end of a period, relative to end-of-period portfolio value."""
    growth = 1.0 + float(weights @ period_returns)
    return weights * (1.0 + period_returns) / growth


def _trade(target, current, period_returns, cost_bps):
    traded = float(np.abs(target - current).sum())
    net_return = float(target @ period_returns) - traded * cost_bps / 10_000
    return net_return, traded / 2, drift_weights(target, period_returns)


def run_fixed_targets(targets: np.ndarray, realized: np.ndarray, cost_bps: float = 10.0,
                      initial_weights: np.ndarray | None = None) -> BacktestResult:
    """Backtest precomputed target weights, shape (T, N), against realized returns (T, N)."""
    current = np.zeros(realized.shape[1]) if initial_weights is None else initial_weights
    returns, turnover = [], []
    for target, period_returns in zip(targets, realized):
        net_return, one_way, current = _trade(target, current, period_returns, cost_bps)
        returns.append(net_return)
        turnover.append(one_way)
    return BacktestResult(np.array(returns), np.array(turnover), np.asarray(targets))


def run_backtest(months: Sequence[MonthInputs], realized: np.ndarray,
                 optimizer: MonthlyOptimizer, cost_bps: float = 10.0,
                 initial_weights: np.ndarray | None = None) -> BacktestResult:
    """Walk forward: solve with month t's inputs, then earn realized[t]."""
    if len(months) != len(realized):
        raise ValueError("Need one MonthInputs per realized period")
    current = np.zeros(realized.shape[1]) if initial_weights is None else initial_weights
    returns, turnover, weights, solves = [], [], [], []
    for inputs, period_returns in zip(months, realized):
        result = optimizer.solve(inputs.expected, inputs.exposures, inputs.factor_cov,
                                 inputs.specific_variance, current)
        net_return, one_way, current = _trade(result.weights, current, period_returns, cost_bps)
        returns.append(net_return)
        turnover.append(one_way)
        weights.append(result.weights)
        solves.append(result)
    return BacktestResult(np.array(returns), np.array(turnover), np.array(weights), solves)
