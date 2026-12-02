import numpy as np
import pandas as pd


def winsorize(series: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    """Clip the floor(n * tail) most extreme values in each tail to the next value in.

    Interpolated quantiles misbehave in small cross-sections: with 100 names the
    linear 99th percentile sits between the two largest values, so an outlier
    still dominates; with 3 names a 1% tail should clip nothing at all.
    """
    observed = np.sort(series.dropna().to_numpy())
    n = observed.size
    if n == 0:
        return series
    n_low = int(np.floor(round(n * limits[0], 9)))
    n_high = int(np.floor(round(n * (1 - limits[1]), 9)))
    if n_low + n_high >= n:
        return series
    return series.clip(observed[n_low], observed[n - 1 - n_high])


def winsorize_rank(series: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    """Cross-sectional rank scaled to [-1, 1]; missing values become 0 (neutral).

    Ranking already caps the influence of outliers, so the winsorization only
    matters in that clipped tail values tie with each other.
    """
    return winsorize(series, limits).rank(pct=True).mul(2).sub(1).fillna(0.0)


def winsorize_zscore(series: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    """Clip at the given quantiles, then standardize; missing values become 0."""
    clipped = winsorize(series, limits)
    std = clipped.std(ddof=0)
    if not std or np.isnan(std):
        return pd.Series(0.0, index=series.index)
    return ((clipped - clipped.mean()) / std).fillna(0.0)


# Grouped versions: the same results as applying the functions above to each
# group (each month), but computed in a few vectorized passes over the whole
# column instead of one Python call per group.

def grouped_winsorize(values: pd.Series, groups: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    by_group = values.groupby(groups)
    n = by_group.transform("count")
    n_low = np.floor((n * limits[0]).round(9))
    n_high = np.floor((n * (1 - limits[1])).round(9))
    position = by_group.rank(method="first")                   # 1..n, NaN stays NaN
    low = values.where(position == n_low + 1).groupby(groups).transform("max")
    high = values.where(position == n - n_high).groupby(groups).transform("max")
    clip = (n_low + n_high) < n
    return values.clip(lower=low.where(clip), upper=high.where(clip))


def grouped_rank(values: pd.Series, groups: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    """Winsorized rank in [-1, 1] per group; missing stays missing."""
    clipped = grouped_winsorize(values, groups, limits)
    return clipped.groupby(groups).rank(pct=True).mul(2).sub(1)


def grouped_zscore(values: pd.Series, groups: pd.Series, limits=(0.01, 0.99)) -> pd.Series:
    """Winsorized z-score per group; missing values and zero-spread groups score 0."""
    clipped = grouped_winsorize(values, groups, limits)
    by_group = clipped.groupby(groups)
    std = by_group.transform("std", ddof=0)
    z = (clipped - by_group.transform("mean")) / std.where(std > 0)
    return z.fillna(0.0)


def empirical_bayes_shrink(estimates: np.ndarray, sampling_variance: np.ndarray) -> np.ndarray:
    """Shrink noisy per-stock estimates toward zero by their estimated signal share.

    The cross-sectional variance of the estimates is signal variance plus average
    sampling variance. The shrinkage factor is signal / (signal + noise), floored
    at zero, so pure noise is shrunk all the way to zero.
    """
    estimates = np.asarray(estimates, dtype=float)
    total_variance = float(np.mean(estimates ** 2))
    noise_variance = float(np.mean(sampling_variance))
    if total_variance <= 0:
        return np.zeros_like(estimates)
    signal_share = max(total_variance - noise_variance, 0.0) / total_variance
    return estimates * signal_share
