"""Stage 1 (Unsupervised): PCA + Market Regime Clustering (K-Means / Hierarchical / DBSCAN / GMM).

Owner: Member 1 (数据底座 + 无监督学习)
"""

from typing import Literal

import numpy as np
import pandas as pd

RegimeMethod = Literal["kmeans", "hierarchical", "dbscan", "gmm"]


class MarketRegimeDetector:
    """Unsupervised market regime detector combining PCA projection (Chapter 4.2) with
    K-Means / Hierarchical / DBSCAN / GMM clustering (Chapter 4.1).
    """

    def __init__(
        self,
        method: RegimeMethod = "kmeans",
        n_regimes: int = 3,
        random_state: int = 42,
    ) -> None:
        self.method = method
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.scaler = None
        self.pca = None
        self.model = None

    def fit(self, macro_features: pd.DataFrame) -> "MarketRegimeDetector":
        """Fit StandardScaler + PCA + clustering model strictly on in-sample macro features."""
        raise NotImplementedError(
            "TODO (Member 1): Fit PCA + KMeans / Hierarchical / DBSCAN / GMM."
        )

    def predict(self, macro_features: pd.DataFrame) -> np.ndarray:
        """Predict discrete regime IDs (0=Low-Vol Bull, 1=High-Vol Choppy, 2=Panic Bear)."""
        raise NotImplementedError("TODO (Member 1): Predict market regimes.")

    def transform_pca_2d(self, macro_features: pd.DataFrame) -> np.ndarray:
        """Project macro features into 2D PCA coordinates for frontend scatter visualization."""
        raise NotImplementedError("TODO (Member 1): Return (N, 2) PCA coordinates.")

    def compute_elbow_curve(
        self, macro_features: pd.DataFrame, k_range: range = range(2, 8)
    ) -> list[dict[str, float]]:
        """Compute SSE elbow curve and Silhouette scores across candidate K values."""
        raise NotImplementedError("TODO (Member 1): Compute SSE elbow + Silhouette curve.")

    def evaluate(
        self, macro_features: pd.DataFrame, index_returns: pd.Series
    ) -> dict[str, float]:
        """Compute Silhouette Score, average Regime Persistence (days), and per-regime variance."""
        raise NotImplementedError("TODO (Member 1): Implement clustering evaluation metrics.")
