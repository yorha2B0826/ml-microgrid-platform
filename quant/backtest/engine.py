"""High-speed vectorized backtest engine supporting RL / Rule / Full-Invest ablation modes.

Owner: Member 3 (强化学习 + 回测引擎)
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

RLPolicyType = Literal["q_learning", "sarsa", "rule", "full_invest"]


@dataclass(frozen=True)
class BacktestParams:
    """User-configurable parameters exposed to the FastAPI real-time backtest endpoint."""

    rl_policy: RLPolicyType = "q_learning"
    top_pct: float = 0.10
    prob_threshold: float = 0.50
    cost_bps: float = 15.0
    drawdown_penalty: float = 2.0
    enable_meta_labeling: bool = True
    panic_position_cap: float = 0.40


def run_vectorized_backtest(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    params: BacktestParams,
) -> dict:
    """Run vectorized portfolio simulation (< 1.5s target) enforcing:
    - T-day close signal generation -> T+1 open execution
    - Explicit bilateral commission + stamp duty + slippage (`cost_bps`)
    - Policy ablation: `q_learning` vs `sarsa` vs `rule` (hard regime cap) vs `full_invest`
    """
    raise NotImplementedError("TODO (Member 3): Implement vectorized backtest engine.")
