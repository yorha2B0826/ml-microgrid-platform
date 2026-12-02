"""Macro market state features for Regime Detection clustering.

Owner: Member 1 (数据底座 + 聚类)
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def _rolling_ols_slope(series: pd.Series, window: int) -> pd.Series:
    """Fast vectorized rolling OLS slope of `series` against time index 0..window-1."""
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered**2))

    def _slope(arr: np.ndarray) -> float:
        if np.isnan(arr).any():
            return np.nan
        return float(np.dot(x_centered, arr) / denom)

    return series.rolling(window=window, min_periods=window).apply(_slope, raw=True)


def compute_macro_features(
    index_df: pd.DataFrame,
    panel_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build daily macro features for Market Regime Detection clustering.

    Features produced (strictly causal up to day T close):
    - `rolling_vol_20d`: annualized 20-day realized index volatility
    - `rolling_vol_60d`: annualized 60-day realized index volatility
    - `trend_slope_20d`: annualized 20-day log-price OLS trend slope
    - `trend_slope_60d`: annualized 60-day log-price OLS trend slope
    - `amount_pct_60d`: 60-day rolling percentile rank of index turnover amount
    - `market_breadth`: daily fraction of constituent stocks with positive return
    - `market_breadth_5d`: 5-day smoothed market breadth
    - `drawdown_60d`: index drawdown from 60-day rolling high
    - `index_ret_20d`: 20-day cumulative index return
    """
    idx = index_df.copy()
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col in idx.columns:
            idx[col] = pd.to_numeric(idx[col], errors="coerce")

    idx["daily_ret"] = idx["close"].pct_change()
    log_close = np.log(idx["close"])

    idx["rolling_vol_20d"] = idx["daily_ret"].rolling(20, min_periods=20).std() * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    idx["rolling_vol_60d"] = idx["daily_ret"].rolling(60, min_periods=60).std() * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    idx["trend_slope_20d"] = _rolling_ols_slope(log_close, 20) * TRADING_DAYS_PER_YEAR
    idx["trend_slope_60d"] = _rolling_ols_slope(log_close, 60) * TRADING_DAYS_PER_YEAR

    idx["amount_pct_60d"] = (
        idx["amount"]
        .rolling(60, min_periods=20)
        .apply(lambda arr: float(np.mean(arr <= arr[-1])), raw=True)
    )
    rolling_high_60 = idx["close"].rolling(60, min_periods=20).max()
    idx["drawdown_60d"] = idx["close"] / rolling_high_60 - 1.0
    idx["index_ret_20d"] = idx["close"].pct_change(20)

    # Market breadth from constituent stock panel
    panel = panel_df[["date", "daily_ret", "volume"]].copy()
    panel["date"] = pd.to_datetime(panel["date"])
    active = panel[panel["volume"] > 0]
    breadth = (
        active.groupby("date")["daily_ret"]
        .apply(lambda s: float((s > 0).mean()))
        .rename("market_breadth")
        .reset_index()
    )

    out = idx.merge(breadth, on="date", how="left")
    out["market_breadth_5d"] = out["market_breadth"].rolling(5, min_periods=3).mean()

    cols = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "daily_ret",
        "rolling_vol_20d",
        "rolling_vol_60d",
        "trend_slope_20d",
        "trend_slope_60d",
        "amount_pct_60d",
        "market_breadth",
        "market_breadth_5d",
        "drawdown_60d",
        "index_ret_20d",
    ]
    return out[cols].sort_values("date").reset_index(drop=True)
