"""Cross-sectional price-volume alpha factors (22 interpretable factors).

Owner: Member 2 (因子工程 + 回归)

All factors are strictly causal (computed solely from information available at day T close).
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

ALPHA_FACTOR_COLS: list[str] = [
    # Momentum & Reversal (6)
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "mom_20_5",
    "dist_high_20d",
    # Volatility & Idiosyncratic Risk (5)
    "realized_vol_20d",
    "realized_vol_60d",
    "vol_ratio_5_20",
    "idiosyncratic_vol_20d",
    "parkinson_vol_20d",
    # Liquidity & Turnover (5)
    "amihud_illiquidity_20d",
    "turnover_mean_20d",
    "turnover_std_20d",
    "turnover_ratio_5_20",
    "amount_ratio_5_20",
    # Volume-Price Microstructure & Intraday Structure (6)
    "vwap_deviation",
    "vwap_dev_mean_5d",
    "corr_price_vol_20d",
    "corr_ret_turn_20d",
    "intraday_ret_mean_5d",
    "overnight_ret_mean_5d",
]


def _compute_symbol_factors(g: pd.DataFrame) -> pd.DataFrame:
    """Compute all 22 price-volume factors for a single symbol sorted by date."""
    close = g["close"]
    open_ = g["open"]
    high = g["high"]
    low = g["low"]
    pre_close = g["pre_close"]
    volume = g["volume"].replace(0, np.nan)
    amount = g["amount"].replace(0, np.nan)
    turnover = g["turnover"].replace(0, np.nan)
    vwap = g["vwap"]
    ret = g["daily_ret"]
    mkt_ret = g["mkt_ret"]

    out = pd.DataFrame(index=g.index)

    # 1. Momentum & Reversal
    out["ret_5d"] = close.pct_change(5)
    out["ret_10d"] = close.pct_change(10)
    out["ret_20d"] = close.pct_change(20)
    out["ret_60d"] = close.pct_change(60)
    out["mom_20_5"] = close.shift(5) / close.shift(20) - 1.0
    roll_high_20 = high.rolling(20, min_periods=10).max()
    out["dist_high_20d"] = close / roll_high_20 - 1.0

    # 2. Volatility & Idiosyncratic Risk
    vol_5 = ret.rolling(5, min_periods=5).std()
    vol_20 = ret.rolling(20, min_periods=15).std()
    vol_60 = ret.rolling(60, min_periods=30).std()
    out["realized_vol_20d"] = vol_20 * np.sqrt(TRADING_DAYS_PER_YEAR)
    out["realized_vol_60d"] = vol_60 * np.sqrt(TRADING_DAYS_PER_YEAR)
    out["vol_ratio_5_20"] = vol_5 / vol_20.replace(0, np.nan)

    # Idiosyncratic volatility: rolling residual std relative to CSI 300 market return
    cov_rm = ret.rolling(20, min_periods=15).cov(mkt_ret)
    var_m = mkt_ret.rolling(20, min_periods=15).var().replace(0, np.nan)
    beta_20 = (cov_rm / var_m).clip(-3.0, 5.0)
    resid = ret - beta_20 * mkt_ret
    out["idiosyncratic_vol_20d"] = resid.rolling(20, min_periods=15).std() * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )

    # Parkinson high-low range volatility
    hl_log_sq = np.log(high / low) ** 2
    out["parkinson_vol_20d"] = np.sqrt(
        hl_log_sq.rolling(20, min_periods=15).mean() / (4.0 * np.log(2.0))
    ) * np.sqrt(TRADING_DAYS_PER_YEAR)

    # 3. Liquidity & Turnover
    amihud_daily = ret.abs() / (amount / 1e8)  # per 100M RMB
    out["amihud_illiquidity_20d"] = np.log1p(
        amihud_daily.rolling(20, min_periods=15).mean().clip(lower=0)
    )
    turn_5 = turnover.rolling(5, min_periods=4).mean()
    turn_20 = turnover.rolling(20, min_periods=15).mean()
    out["turnover_mean_20d"] = np.log1p(turn_20.clip(lower=0))
    out["turnover_std_20d"] = np.log1p(turnover.rolling(20, min_periods=15).std().clip(lower=0))
    out["turnover_ratio_5_20"] = turn_5 / turn_20.replace(0, np.nan)

    amt_5 = amount.rolling(5, min_periods=4).mean()
    amt_20 = amount.rolling(20, min_periods=15).mean()
    out["amount_ratio_5_20"] = amt_5 / amt_20.replace(0, np.nan)

    # 4. Volume-Price Microstructure & Intraday Structure
    vwap_dev = close / vwap - 1.0
    out["vwap_deviation"] = vwap_dev
    out["vwap_dev_mean_5d"] = vwap_dev.rolling(5, min_periods=4).mean()
    out["corr_price_vol_20d"] = close.rolling(20, min_periods=15).corr(np.log1p(volume))
    out["corr_ret_turn_20d"] = ret.rolling(20, min_periods=15).corr(turnover.pct_change())

    intraday_ret = close / open_ - 1.0
    overnight_ret = open_ / pre_close - 1.0
    out["intraday_ret_mean_5d"] = intraday_ret.rolling(5, min_periods=4).mean()
    out["overnight_ret_mean_5d"] = overnight_ret.rolling(5, min_periods=4).mean()

    return out


def compute_alpha_factors(
    panel_df: pd.DataFrame,
    index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 22 interpretable cross-sectional price-volume alpha factors.

    Preserves identifier, metadata, tradability, and forward-return label columns alongside
    the 22 raw factor columns.
    """
    panel = panel_df.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

    idx = index_df[["date", "close"]].copy()
    idx["date"] = pd.to_datetime(idx["date"])
    idx = idx.drop_duplicates(subset=["date"]).sort_values("date")
    idx["mkt_ret"] = pd.to_numeric(idx["close"], errors="coerce").pct_change()

    panel = panel.merge(idx[["date", "mkt_ret"]], on="date", how="left")

    factor_frames = []
    for _, grp in panel.groupby("symbol", sort=False):
        factor_frames.append(_compute_symbol_factors(grp))
    factors_df = pd.concat(factor_frames, axis=0).reindex(panel.index)

    # Replace infinities produced by zero denominators
    factors_df = factors_df.replace([np.inf, -np.inf], np.nan)

    meta_cols = [
        c
        for c in (
            "date",
            "symbol",
            "name",
            "industry",
            "close",
            "next_open",
            "log_market_cap",
            "is_tradable",
            "daily_ret",
            "fwd_ret_1d",
            "fwd_ret_5d",
            "fwd_excess_ret_5d",
            "fwd_rank_5d",
            "fwd_ret_10d",
        )
        if c in panel.columns
    ]

    result = pd.concat([panel[meta_cols], factors_df[ALPHA_FACTOR_COLS]], axis=1)
    # Keep raw 20d volatility separately for Triple-Barrier dynamic thresholds
    result["raw_vol_20d"] = result["realized_vol_20d"]
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)
