"""Cross-sectional preprocessing: MAD winsorization -> Z-Score -> Industry/Size neutralization.

Owner: Member A (量化数据与因子)
"""

import numpy as np
import pandas as pd


def winsorize_mad(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """Cross-sectional Median Absolute Deviation (MAD) winsorization."""
    median = series.median()
    mad = (series - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return series
    scaled_mad = 1.4826 * mad
    lower = median - n_mad * scaled_mad
    upper = median + n_mad * scaled_mad
    return series.clip(lower=lower, upper=upper)


def zscore_standardize(series: pd.Series) -> pd.Series:
    """Cross-sectional Z-Score standardization."""
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def neutralize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    industry_col: str = "industry",
    log_cap_col: str = "log_market_cap",
) -> pd.DataFrame:
    """Run daily cross-sectional MAD -> Z-Score -> OLS residual neutralization.

    TODO (Member A): Regress each standardized factor on industry dummies + log market cap
    per trade date and return residuals.
    """
    raise NotImplementedError("TODO (Member A): Implement daily industry/size OLS neutralization.")
