"""Stage 2 (Regression): Cross-sectional Multi-Factor Alpha Model (Ridge / ElasticNet / LightGBM).

Owner: Member 2 (因子工程 + 回归)
"""

from typing import Literal

import numpy as np
import pandas as pd

AlphaModelType = Literal["ridge", "elasticnet", "lightgbm"]


class AlphaPredictor:
    """Predict future T-day cross-sectional excess return (or cross-sectional rank)."""

    def __init__(self, model_type: AlphaModelType = "lightgbm", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AlphaPredictor":
        """Fit linear baseline (Ridge/ElasticNet) or nonlinear LightGBM Regressor."""
        raise NotImplementedError("TODO (Member B): Fit Ridge / ElasticNet / LightGBM regressor.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score stocks cross-sectionally."""
        raise NotImplementedError("TODO (Member B): Generate cross-sectional alpha scores.")

    @staticmethod
    def evaluate_ic(df_preds: pd.DataFrame) -> dict[str, float]:
        """Compute daily IC, RankIC (Spearman), ICIR, and quantile portfolio monotonicity."""
        raise NotImplementedError("TODO (Member B): Compute IC / RankIC / ICIR metrics.")
