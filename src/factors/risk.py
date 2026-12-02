from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf


@dataclass(frozen=True)
class ExposureEstimate:
    alpha: np.ndarray              # (N,) intercept per stock, per period
    alpha_variance: np.ndarray     # (N,) sampling variance of each alpha estimate
    betas: np.ndarray              # (N, K) factor exposures
    specific_variance: np.ndarray  # (N,) residual variance per period


def estimate_exposures(stock_returns: np.ndarray, factor_returns: np.ndarray) -> ExposureEstimate:
    """Time-series OLS of each stock on the factors over one window.

    stock_returns: (W, N); factor_returns: (W, K). Uses only the rows passed in,
    so the caller controls the look-back window.
    """
    window, n_factors = factor_returns.shape
    dof = window - n_factors - 1
    if dof <= 0:
        raise ValueError("Window too short for the number of factors")
    design = np.column_stack([np.ones(window), factor_returns])
    coef, *_ = np.linalg.lstsq(design, stock_returns, rcond=None)
    residuals = stock_returns - design @ coef
    specific_variance = (residuals ** 2).sum(axis=0) / dof
    intercept_scale = np.linalg.inv(design.T @ design)[0, 0]
    return ExposureEstimate(
        alpha=coef[0],
        alpha_variance=specific_variance * intercept_scale,
        betas=coef[1:].T,
        specific_variance=specific_variance,
    )


def ledoit_wolf_covariance(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance (rows = observations), in the input's period units.

    Uses sklearn's ``ledoit_wolf`` function rather than the ``LedoitWolf``
    estimator: the estimator also inverts the matrix to store its precision,
    which for 500 stocks cost about ten times more than the shrinkage itself.
    """
    covariance, _ = ledoit_wolf(np.asarray(returns, dtype=float))
    return covariance


def shrunk_factor_covariance(factor_returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance of factor returns."""
    return ledoit_wolf_covariance(factor_returns)


def factor_risk_model(exposures: np.ndarray, factor_cov: np.ndarray,
                      specific_variance: np.ndarray) -> np.ndarray:
    """Full N by N covariance B F B-transpose + D, for comparison and diagnostics."""
    covariance = exposures @ factor_cov @ exposures.T
    covariance[np.diag_indices_from(covariance)] += specific_variance
    return covariance


@dataclass(frozen=True)
class RiskModel:
    """Covariance = B F B-transpose + D, kept in factored form."""
    tickers: list[str]
    factor_names: list[str]
    exposures: np.ndarray          # (N, K)
    factor_cov: np.ndarray         # (K, K)
    specific_variance: np.ndarray  # (N,)

    def portfolio_variance(self, weights: np.ndarray) -> float:
        factor_exposure = self.exposures.T @ weights
        return float(factor_exposure @ self.factor_cov @ factor_exposure
                     + np.sum(weights ** 2 * self.specific_variance))

    def full_covariance(self) -> np.ndarray:
        return factor_risk_model(self.exposures, self.factor_cov, self.specific_variance)


def complete_window(excess_returns: pd.DataFrame) -> pd.DataFrame:
    """Columns (stocks) with a return in every month of the window."""
    return excess_returns.loc[:, excess_returns.notna().all(axis=0)]


def estimate_risk_model(excess_returns: pd.DataFrame, factor_returns: pd.DataFrame,
                        specific_floor: float = 1e-6) -> RiskModel:
    """Factor risk model from one estimation window (rows = months).

    excess_returns: months x stocks, already restricted to complete columns.
    factor_returns: months x factors over the same months.
    Exposures come from time-series OLS (with an intercept), the factor
    covariance is Ledoit-Wolf shrunk, and specific variance is the residual
    variance, floored so the optimizer's problem stays strictly convex.
    """
    factor_window = factor_returns.reindex(excess_returns.index)
    if factor_window.isna().any().any():
        raise ValueError("Factor returns are missing for some months of the window")
    factors = factor_window.to_numpy()
    estimate = estimate_exposures(excess_returns.to_numpy(), factors)
    return RiskModel(
        tickers=list(excess_returns.columns),
        factor_names=list(factor_returns.columns),
        exposures=estimate.betas,
        factor_cov=shrunk_factor_covariance(factors),
        specific_variance=np.maximum(estimate.specific_variance, specific_floor),
    )
