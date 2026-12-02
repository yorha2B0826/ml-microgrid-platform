"""Global configuration for data paths, trading costs, and 3-paradigm ML hyperparameters."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DATA_DIR = DATA_DIR / "features"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"


@dataclass(frozen=True)
class QuantConfig:
    """Default research, RL MDP, and backtest parameters."""

    universe: str = "hs300"
    start_date: str = "2021-12-01"
    end_date: str = "2026-12-02"
    # Supervised alpha prediction horizon (trading days)
    forward_horizon: int = 5
    # Triple-barrier defaults (for Meta-Labeling classification)
    take_profit_k: float = 2.0
    stop_loss_k: float = 1.5
    max_holding_days: int = 10
    # Trading friction (single-side bps: commission + stamp duty + slippage)
    single_side_cost_bps: float = 15.0
    # Unsupervised hard-rule fallback cap
    panic_position_cap: float = 0.40
    # Purged walk-forward defaults
    train_window_days: int = 504
    test_window_days: int = 63
    embargo_days: int = 10
    # Reinforcement Learning (27-state drawdown risk-control MDP) defaults
    rl_actions: tuple[float, ...] = (0.0, 0.3, 0.7, 1.0)
    rl_drawdown_bins: tuple[float, float] = (0.03, 0.08)
    rl_drawdown_penalty: float = 2.0
    rl_learning_rate: float = 0.1
    rl_discount_gamma: float = 0.95
    rl_episodes: int = 150


DEFAULT_CONFIG = QuantConfig()
