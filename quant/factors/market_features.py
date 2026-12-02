"""Macro market state features for Regime Detection clustering.

Owner: Member A (量化数据与因子)
"""

import pandas as pd


def compute_macro_features(
    index_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build daily macro features for clustering:
    - rolling_vol_20d: annualized index realized volatility
    - trend_slope_20d: rolling OLS slope of log index close
    - amount_pct_60d: rolling percentile rank of market turnover amount
    - market_breadth: daily ratio of advancing stocks across the universe
    """
    raise NotImplementedError("TODO (Member A): Implement macro regime features.")
