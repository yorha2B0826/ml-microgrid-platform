"""Unit tests for market panel cleaning, 22 alpha factors, macro features, and neutralization."""

import numpy as np
import pandas as pd

from quant.data.preprocess import clean_market_panel
from quant.factors.alpha_factors import ALPHA_FACTOR_COLS, compute_alpha_factors
from quant.factors.market_features import compute_macro_features
from quant.factors.neutralize import neutralize_cross_section


def _make_synthetic_panel(
    n_days: int = 90, n_stocks: int = 24
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    industries = ["银行", "电子", "医药生物", "食品饮料"]

    idx_ret = rng.normal(0.0003, 0.012, size=n_days)
    idx_close = 3500.0 * np.cumprod(1.0 + idx_ret)
    index_df = pd.DataFrame(
        {
            "date": dates,
            "open": idx_close * (1 + rng.normal(0, 0.002, n_days)),
            "high": idx_close * (1 + np.abs(rng.normal(0.005, 0.003, n_days))),
            "low": idx_close * (1 - np.abs(rng.normal(0.005, 0.003, n_days))),
            "close": idx_close,
            "volume": rng.uniform(1e9, 2e9, n_days),
            "amount": rng.uniform(2e11, 5e11, n_days),
        }
    )

    rows = []
    for i in range(n_stocks):
        sym = f"sh.600{i:03d}"
        ind = industries[i % len(industries)]
        base_cap = 1e10 * (1.5 ** (i % 6))
        ret = 0.8 * idx_ret + rng.normal(0.0, 0.018, size=n_days)
        close = (10.0 + i) * np.cumprod(1.0 + ret)
        open_ = close * (1 + rng.normal(0, 0.004, n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.008, 0.004, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.008, 0.004, n_days)))
        turn = rng.uniform(0.5, 4.0, size=n_days)
        amount = base_cap * (turn / 100.0)
        volume = amount / close
        for t in range(n_days):
            rows.append(
                {
                    "date": dates[t],
                    "symbol": sym,
                    "name": f"股票{i}",
                    "industry": ind,
                    "open": open_[t],
                    "high": high[t],
                    "low": low[t],
                    "close": close[t],
                    "pre_close": close[t - 1] if t > 0 else close[t],
                    "volume": volume[t],
                    "amount": amount[t],
                    "turnover": turn[t],
                    "tradestatus": 1,
                    "is_st": 0,
                }
            )
    return pd.DataFrame(rows), index_df


def test_factor_pipeline_and_neutralization_orthogonality() -> None:
    raw_df, index_df = _make_synthetic_panel()
    panel = clean_market_panel(raw_df)
    assert len(panel) == len(raw_df)
    assert {"vwap", "market_cap", "log_market_cap", "next_open", "fwd_excess_ret_5d"}.issubset(
        panel.columns
    )

    macro = compute_macro_features(index_df, panel)
    assert len(macro) == len(index_df)
    assert macro["rolling_vol_20d"].notna().sum() >= 60
    assert macro["market_breadth"].between(0.0, 1.0).all()

    raw_factors = compute_alpha_factors(panel, index_df)
    assert all(c in raw_factors.columns for c in ALPHA_FACTOR_COLS)

    neutral = neutralize_cross_section(raw_factors, ALPHA_FACTOR_COLS)

    # Check on a mature date (day 70) that neutralized factors have ~0 mean, ~1 std,
    # and ~0 correlation with log_market_cap and industry means.
    sample_date = sorted(neutral["date"].unique())[70]
    day_slice = neutral[neutral["date"] == sample_date]
    for col in ("ret_20d", "realized_vol_20d", "amihud_illiquidity_20d", "vwap_deviation"):
        s = day_slice[col].dropna()
        assert abs(s.mean()) < 1e-6
        assert abs(s.std(ddof=0) - 1.0) < 1e-6
        corr_cap = s.corr(day_slice.loc[s.index, "log_market_cap"])
        assert abs(corr_cap) < 1e-6
        ind_means = day_slice.groupby("industry")[col].mean().abs().max()
        assert ind_means < 1e-6
