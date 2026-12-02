"""Trading calendar alignment, tradability filtering, and T+1 execution price alignment.

Owner: Member A (量化数据与因子)
"""

import pandas as pd


def clean_market_panel(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw OHLCV panel, compute VWAP, mark suspended/limit-up/down bars, and align T+1 open.

    Rules to prevent look-ahead bias:
    - Signals generated at close of day T are executed at open/VWAP of day T+1.
    - Mark `is_tradable = False` when volume == 0 or stock hits limit-up/down at open.
    """
    raise NotImplementedError("TODO (Member A): Implement market panel cleaning and T+1 alignment.")
