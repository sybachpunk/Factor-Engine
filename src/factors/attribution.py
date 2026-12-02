import numpy as np


def factor_attribution(portfolio_returns: np.ndarray, exposures: np.ndarray,
                       factor_returns: np.ndarray) -> dict:
    """Split each period's portfolio return into factor contributions plus residual.

    portfolio_returns: shape (T,), one return per period.
    exposures:         shape (T, K), portfolio exposure to each factor, held during the period.
    factor_returns:    shape (T, K), factor returns over the same periods.

    contributions[t, k] = exposures[t, k] * factor_returns[t, k]
    residual[t]         = portfolio_returns[t] - sum over k of contributions[t, k]
    """
    portfolio_returns = np.asarray(portfolio_returns, dtype=float)
    exposures = np.asarray(exposures, dtype=float)
    factor_returns = np.asarray(factor_returns, dtype=float)
    if exposures.shape != factor_returns.shape:
        raise ValueError(f"exposures {exposures.shape} and factor_returns "
                         f"{factor_returns.shape} must have the same (T, K) shape")
    if portfolio_returns.shape != (exposures.shape[0],):
        raise ValueError("portfolio_returns must have one value per period")
    contributions = exposures * factor_returns
    residual = portfolio_returns - contributions.sum(axis=1)
    return {"contributions": contributions, "residual": residual}
