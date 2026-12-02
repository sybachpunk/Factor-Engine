"""The original factor: a quality composite of profitability, earnings quality and stability.

score = average of the available component ranks, each in [-1, 1]:
  + gross profitability   (Novy-Marx 2013: gross profits / assets)
  - accruals              (Sloan 1996: earnings not backed by cash flow)
  + earnings stability    (minus the volatility of return on assets)
A stock needs at least ``min_components`` of the three to get a score.
"""
import numpy as np
import pandas as pd

from .transforms import grouped_rank

QUALITY_COMPONENTS = {
    "gross_profitability": 1.0,
    "accruals": -1.0,
    "earnings_stability": 1.0,
}


def quality_score(frame: pd.DataFrame, min_components: int = 2) -> pd.Series:
    ranks = [sign * grouped_rank(frame[column], frame["date"])
             for column, sign in QUALITY_COMPONENTS.items() if column in frame]
    if not ranks:
        return pd.Series(np.nan, index=frame.index)
    stacked = pd.concat(ranks, axis=1)
    return stacked.mean(axis=1).where(stacked.notna().sum(axis=1) >= min_components)
