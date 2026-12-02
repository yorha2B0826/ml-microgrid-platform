"""Cross-sectional price-volume alpha factors (15~25 interpretable factors).

Owner: Member A (量化数据与因子)

Suggested factor groups:
- Momentum & Reversal: ret_5d, ret_10d, ret_20d, ret_60d, reversal_5d
- Volatility: realized_vol_20d, idiosyncratic_vol_20d, high_low_range_10d
- Liquidity & Turnover: amihud_illiquidity_20d, turnover_mean_20d, turnover_ratio_5_20
- Volume-Price Microstructure: vwap_deviation, corr_price_vol_20d, volume_spike_5d
"""

import pandas as pd


def compute_alpha_factors(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional price-volume factors from cleaned market panel."""
    raise NotImplementedError("TODO (Member A): Implement 15-25 price-volume alpha factors.")
