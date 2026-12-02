"""Market data fetchers (AkShare / Baostock / yfinance) with local Parquet caching.

Owner: Member A (量化数据与因子)
"""

from pathlib import Path

import pandas as pd

from quant.config import RAW_DATA_DIR


def fetch_hs300_constituents(output_path: Path | None = None) -> pd.DataFrame:
    """Fetch CSI 300 constituent symbols and industry classifications.

    TODO (Member A): Implement via akshare (`index_stock_cons_weight_csindex`) or baostock.
    """
    raise NotImplementedError("TODO (Member A): Implement HS300 constituent fetcher.")


def fetch_daily_bars(
    symbols: list[str],
    start_date: str,
    end_date: str,
    source: str = "akshare",
    output_dir: Path = RAW_DATA_DIR,
) -> Path:
    """Download daily OHLCV bars and persist as Parquet under `data/raw/`.

    Expected columns:
        date, symbol, open, high, low, close, volume, amount, turnover, market_cap, industry
    """
    raise NotImplementedError("TODO (Member A): Implement daily bar fetcher with Parquet cache.")
