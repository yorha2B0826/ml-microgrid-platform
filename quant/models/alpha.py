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
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline

AlphaModelType = Literal["ridge", "elasticnet", "gbdt", "lightgbm"]


class AlphaPredictor:
    """Predict future T-day cross-sectional excess return (or cross-sectional rank)."""

    def __init__(self, model_type: AlphaModelType = "lightgbm", random_state: int = 42) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.feature_cols: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "AlphaPredictor":
        """Fit linear baseline (Ridge/ElasticNet) or regularized tree ensemble (GBDT/LightGBM)."""
        estimators = {
            "ridge": Ridge(alpha=100.0),
            "elasticnet": ElasticNet(alpha=0.0005, l1_ratio=0.25),
            "gbdt": GradientBoostingRegressor(
                n_estimators=80,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=150,
                subsample=0.8,
                random_state=self.random_state,
            ),
            "lightgbm": LGBMRegressor(
                n_estimators=80,
                learning_rate=0.03,
                num_leaves=7,
                max_depth=3,
                min_child_samples=200,
                colsample_bytree=0.7,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=self.random_state,
                n_jobs=4,
                verbosity=-1,
            ),
        }
        self.feature_cols = list(X.columns)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.model = make_pipeline(
            imputer.set_output(transform="pandas"), estimators[self.model_type]
        )
        fit_kwargs = {}
        if sample_weight is not None:
            est_step_name = self.model.steps[-1][0]
            fit_kwargs[f"{est_step_name}__sample_weight"] = sample_weight
        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score stocks cross-sectionally."""
        if self.model is None:
            raise RuntimeError("Fit the alpha model before prediction.")
        return self.model.predict(X[self.feature_cols])

    @staticmethod
    def evaluate_ic(df_preds: pd.DataFrame) -> dict[str, float]:
        """Summarize daily Pearson IC and Spearman RankIC from date, score and target."""
        per_date = daily_ic(df_preds)
        averages = per_date[["ic", "rank_ic"]].mean()
        deviations = per_date[["ic", "rank_ic"]].std(ddof=1)
        ratios = averages.div(deviations.where(deviations > 0))
        return {
            "mean_ic": float(averages["ic"]),
            "mean_rank_ic": float(averages["rank_ic"]),
            "icir": float(ratios["ic"]),
            "rank_icir": float(ratios["rank_ic"]),
        }


def daily_ic(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, day in predictions.groupby("date", sort=True):
        pairs = day[["score", "target"]].dropna()
        if len(pairs) < 3 or pairs["score"].nunique() < 2 or pairs["target"].nunique() < 2:
            continue
        rows.append(
            (
                date,
                pairs["score"].corr(pairs["target"]),
                pairs["score"].rank().corr(pairs["target"].rank()),
            )
        )
    return pd.DataFrame(rows, columns=["date", "ic", "rank_ic"])
