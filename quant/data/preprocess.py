"""Trading calendar alignment, tradability filtering, and T+1 execution price alignment.

Owner: Member 1 (数据底座 + 聚类)
"""

import numpy as np
import pandas as pd


def _detect_limit_ratio(symbol: str, is_st: bool = False) -> float:
    """Determine A-share daily price limit ratio by board prefix and ST status."""
    if is_st:
        return 0.05
    code = symbol.split(".")[-1]
    if code.startswith(("300", "301", "688", "689")):
        return 0.20
    if code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def clean_market_panel(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw daily OHLCV panel and enforce strict T+1 execution alignment.

    Expected input columns:
        date, symbol, name, industry, open, high, low, close, pre_close,
        volume, amount, turnover, tradestatus, is_st, adj_factor (optional),
        raw_close (optional)

    Output guarantees:
    - Sorted by (symbol, date) with deduplicated keys
    - Forward-adjusted / back-adjusted consistent OHLC + scale-consistent VWAP
    - Estimated circulating market cap (`market_cap = amount / (turnover / 100)`)
      and `log_market_cap`
    - Strict T+1 execution prices (`next_open`, `next_vwap`) and realizable forward returns:
        * `fwd_ret_1d`: next_open_{t+1} -> next_open_{t+2}
        * `fwd_ret_5d`: next_open_{t+1} -> next_open_{t+6}
        * `fwd_ret_10d`: next_open_{t+1} -> next_open_{t+11}
    - `is_tradable`: True iff stock is not suspended on T and can be entered at T+1 open
      (not suspended on T+1 and not opening at limit-up/limit-down)
    """
    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"])
    df = df.reset_index(drop=True)

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "turnover",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "industry" not in df.columns:
        df["industry"] = "Unknown"
    df["industry"] = df["industry"].fillna("Unknown").replace("", "Unknown")

    if "name" not in df.columns:
        df["name"] = df["symbol"]
    df["name"] = df["name"].fillna(df["symbol"])

    if "tradestatus" not in df.columns:
        df["tradestatus"] = 1
    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(1).astype(int)

    if "is_st" not in df.columns:
        df["is_st"] = 0
    df["is_st"] = pd.to_numeric(df["is_st"], errors="coerce").fillna(0).astype(int)

    # Filter out invalid non-positive prices
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)].copy()

    # Compute scale-consistent VWAP:
    # If raw_close is present (when OHLC are adjusted while amount/volume are unadjusted),
    # scale raw VWAP = amount / volume by (close / raw_close).
    raw_vwap = np.where(df["volume"] > 0, df["amount"] / df["volume"], np.nan)
    if "raw_close" in df.columns:
        raw_close = pd.to_numeric(df["raw_close"], errors="coerce")
        scale = np.where((raw_close > 0) & np.isfinite(raw_close), df["close"] / raw_close, np.nan)
        df["vwap"] = raw_vwap * scale
    else:
        df["vwap"] = raw_vwap

    # Fallback VWAP to typical price (H+L+C)/3 if volume==0 or anomalous ratio
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    bad_vwap = (
        df["vwap"].isna()
        | ~np.isfinite(df["vwap"])
        | (df["vwap"] < df["low"] * 0.90)
        | (df["vwap"] > df["high"] * 1.10)
    )
    df.loc[bad_vwap, "vwap"] = typical_price.loc[bad_vwap]

    # Estimate circulating market cap from amount and turnover rate (%)
    if "market_cap" not in df.columns or df["market_cap"].isna().all():
        valid_turn = (df["turnover"] > 0) & (df["amount"] > 0)
        df["market_cap"] = np.where(valid_turn, df["amount"] / (df["turnover"] / 100.0), np.nan)
    df["market_cap"] = (
        df.groupby("symbol")["market_cap"].transform(lambda s: s.ffill().bfill())
    )
    df["log_market_cap"] = np.where(df["market_cap"] > 0, np.log(df["market_cap"]), np.nan)

    # Daily return using adjusted close / previous close
    grp = df.groupby("symbol", sort=False)
    prev_close_adj = grp["close"].shift(1)
    df["pre_close"] = np.where(prev_close_adj > 0, prev_close_adj, df["pre_close"])
    df["daily_ret"] = np.where(df["pre_close"] > 0, df["close"] / df["pre_close"] - 1.0, np.nan)

    # T+1 execution prices & separated close-eligibility vs open-execution checks
    df["next_open"] = grp["open"].shift(-1)
    df["next_vwap"] = grp["vwap"].shift(-1)
    next_volume = grp["volume"].shift(-1)
    next_tradestatus = grp["tradestatus"].shift(-1)

    limit_ratio = np.array(
        [
            _detect_limit_ratio(sym, bool(st))
            for sym, st in zip(df["symbol"], df["is_st"], strict=True)
        ]
    )
    # Check if next day opens at limit-up (cannot buy) or limit-down (cannot sell)
    next_open_ret = np.where(df["close"] > 0, df["next_open"] / df["close"] - 1.0, 0.0)
    next_hit_limit_up = next_open_ret >= (limit_ratio - 0.003)
    next_hit_limit_down = next_open_ret <= -(limit_ratio - 0.003)

    # Strictly observable at T close (for candidate ranking)
    df["close_eligible"] = (df["tradestatus"] == 1) & (df["volume"] > 0)
    # Strictly observable at T+1 opening auction (NO next-day full-day volume peek)
    df["can_buy_next_open"] = (
        (next_tradestatus == 1) & df["next_open"].gt(0) & (~next_hit_limit_up)
    )
    df["can_sell_next_open"] = (
        (next_tradestatus == 1) & df["next_open"].gt(0) & (~next_hit_limit_down)
    )
    # Causal daily return decomposition (T close knows open_t -> close_t and close_{t-1} -> open_t)
    df["intraday_ret"] = np.where(df["open"] > 0, df["close"] / df["open"] - 1.0, 0.0)
    df["overnight_ret"] = np.where(df["pre_close"] > 0, df["open"] / df["pre_close"] - 1.0, 0.0)

    # Legacy combined flag retained for backward compatibility with upstream modules
    df["is_tradable"] = (
        df["close_eligible"]
        & df["can_buy_next_open"]
        & df["can_sell_next_open"]
        & (next_volume > 0)
    )

    # Realizable T+1 open-to-open forward returns (strictly label columns, NEVER features)
    df["fwd_ret_1d"] = grp["open"].shift(-2) / df["next_open"] - 1.0
    df["fwd_ret_5d"] = grp["open"].shift(-6) / df["next_open"] - 1.0
    df["fwd_ret_10d"] = grp["open"].shift(-11) / df["next_open"] - 1.0

    # Cross-sectional excess forward return and percentile rank (computed per trade date)
    daily_mean_5d = df.groupby("date")["fwd_ret_5d"].transform("mean")
    df["fwd_excess_ret_5d"] = df["fwd_ret_5d"] - daily_mean_5d
    df["fwd_rank_5d"] = df.groupby("date")["fwd_ret_5d"].rank(pct=True)

    return df.sort_values(["date", "symbol"]).reset_index(drop=True)
