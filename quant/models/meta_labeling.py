"""Stage 2B (Supervised Classification): Triple-Barrier Labeling & Meta-Labeling Confidence.

Owner: Member 2 (因子工程 + 监督学习)

Evaluates candidate signals with course Chapter 2 metrics:
- ROC-AUC & PR-AUC
- Brier Score & Probability Calibration Curve
- Cost-sensitive Decision Threshold
"""

from typing import Literal

import numpy as np
import pandas as pd

MetaModelType = Literal["lr", "rf", "svm"]


def apply_triple_barrier(
    prices: pd.DataFrame,
    volatility: pd.Series,
    take_profit_k: float = 2.0,
    stop_loss_k: float = 1.5,
    max_holding_days: int = 10,
) -> pd.DataFrame:
    """Label candidate trades using dynamic volatility-scaled Triple-Barrier thresholds:

        U_t = P_t * (1 + k_u * sigma_t)
        L_t = P_t * (1 - k_d * sigma_t)

    Returns DataFrame with columns: `meta_label` (1 if upper barrier hit first else 0),
    `barrier_hit_date` (for Purging/Embargo), and `realized_return`.
    """
    raise NotImplementedError("TODO (Member 2): Implement Triple-Barrier labeling.")


class MetaLabelingClassifier:
    """Predict probability p in [0, 1] that a candidate signal hits take-profit before stop-loss."""

    def __init__(self, model_type: MetaModelType = "rf", random_state: int = 42) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MetaLabelingClassifier":
        """Fit calibrated classifier (LogisticRegression / RandomForest / SVC)."""
        raise NotImplementedError("TODO (Member 2): Fit Meta-Labeling classifier.")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return positive-class win probability p in [0, 1]."""
        raise NotImplementedError("TODO (Member 2): Predict take-profit probability.")

    @staticmethod
    def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
        """Compute PR-AUC, ROC-AUC, Brier Score, and calibration curve bins."""
        raise NotImplementedError("TODO (Member 2): Compute PR-AUC, ROC-AUC, and Brier Score.")
