"""Stage 1 (Clustering): Market Regime Detection (K-Means / GMM / Hierarchical).

Owner: Member 1 (数据底座 + 聚类)
"""

from typing import Literal

import numpy as np
import pandas as pd

RegimeMethod = Literal["gmm", "kmeans", "hierarchical"]


class MarketRegimeDetector:
    """Cluster macro market features into interpretable regimes (e.g. Low-Vol Bull,
    High-Vol Choppy, Panic Bear) to dynamically cap portfolio gross exposure.
    """

    def __init__(self, method: RegimeMethod = "gmm", n_regimes: int = 3, random_state: int = 42):
        self.method = method
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.model = None

    def fit(self, macro_features: pd.DataFrame) -> "MarketRegimeDetector":
        """Fit clustering model strictly on in-sample macro features."""
        raise NotImplementedError("TODO (Member B): Fit KMeans / GaussianMixture / Agglomerative.")

    def predict(self, macro_features: pd.DataFrame) -> np.ndarray:
        """Predict regime IDs on out-of-sample dates."""
        raise NotImplementedError("TODO (Member B): Predict market regimes.")

    def evaluate(self, macro_features: pd.DataFrame, index_returns: pd.Series) -> dict[str, float]:
        """Compute Silhouette Score, average Regime Persistence (days), and per-regime variance."""
        raise NotImplementedError("TODO (Member B): Implement clustering evaluation metrics.")
