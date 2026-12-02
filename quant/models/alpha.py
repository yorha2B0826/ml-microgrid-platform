"""Stage 2A (Supervised Regression): Cross-sectional Multi-Factor Alpha Model.

Owner: Member 2 (因子工程 + 监督学习)

Models aligned with course Chapters 3.1 ~ 3.3:
- Ridge / ElasticNet (L2 / L1+L2 regularized linear baselines)
- GBDT (`sklearn.ensemble.GradientBoostingRegressor`, course ensemble baseline)
- LightGBM Regressor (histogram-accelerated GBDT)
"""

from typing import Literal

import numpy as np
import pandas as pd

AlphaModelType = Literal["ridge", "elasticnet", "gbdt", "lightgbm"]


class AlphaPredictor:
    """Predict future T-day cross-sectional excess return (or cross-sectional rank)."""

    def __init__(self, model_type: AlphaModelType = "lightgbm", random_state: int = 42) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AlphaPredictor":
        """Fit linear baseline (Ridge/ElasticNet) or tree ensemble (GBDT/LightGBM)."""
        raise NotImplementedError("TODO (Member 2): Fit Ridge / ElasticNet / GBDT / LightGBM.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score stocks cross-sectionally."""
        raise NotImplementedError("TODO (Member 2): Generate cross-sectional alpha scores.")

    @staticmethod
    def evaluate_ic(df_preds: pd.DataFrame) -> dict[str, float]:
        """Compute daily IC, RankIC (Spearman), ICIR, and 5-quantile portfolio monotonicity."""
        raise NotImplementedError("TODO (Member 2): Compute IC / RankIC / ICIR metrics.")
