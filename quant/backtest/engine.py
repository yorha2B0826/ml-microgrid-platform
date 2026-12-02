"""High-speed vectorized backtest engine with realistic A-share/ETF trading friction.

Owner: Member 3 (分类 + 回测与 SHAP)
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestParams:
    """User-configurable parameters exposed to the FastAPI real-time backtest endpoint."""

    top_pct: float = 0.10
    take_profit_k: float = 2.0
    stop_loss_k: float = 1.5
    max_holding_days: int = 10
    prob_threshold: float = 0.55
    cost_bps: float = 15.0
    enable_regime_control: bool = True
    enable_meta_labeling: bool = True
    panic_position_cap: float = 0.40


def run_vectorized_backtest(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    params: BacktestParams,
) -> dict:
    """Run vectorized portfolio simulation (< 1.5s target) enforcing:
    - T-day close signal generation -> T+1 open/VWAP execution
    - Explicit bilateral commission + stamp duty + slippage (`cost_bps`)
    - Regime-aware gross exposure cap & probability-weighted Meta-Labeling sizing
    """
    raise NotImplementedError("TODO (Member B): Implement vectorized backtest engine.")
