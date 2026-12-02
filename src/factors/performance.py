from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerformanceStats:
    annual_return: float   # compound annual growth rate
    volatility: float      # annualized standard deviation
    sharpe: float          # annualized mean excess return over volatility
    max_drawdown: float    # largest peak-to-trough loss, as a fraction of the peak


def performance_stats(returns, periods_per_year: int = 12,
                      risk_free_per_period=0.0) -> PerformanceStats:
    """``risk_free_per_period`` is a scalar or one rate per period (for Sharpe only)."""
    returns = np.asarray(returns, dtype=float)
    risk_free_per_period = np.asarray(risk_free_per_period, dtype=float)
    if returns.size < 2:
        raise ValueError("Need at least two periods")
    annual_return = float(np.prod(1 + returns) ** (periods_per_year / returns.size) - 1)
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    excess_mean = float(np.mean(returns - risk_free_per_period)) * periods_per_year
    sharpe = excess_mean / volatility if volatility > 0 else float("nan")
    wealth = np.r_[1.0, np.cumprod(1 + returns)]
    peak = np.maximum.accumulate(wealth)
    max_drawdown = float(np.max(1 - wealth / peak))
    return PerformanceStats(annual_return, volatility, sharpe, max_drawdown)
