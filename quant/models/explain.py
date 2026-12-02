"""Model Explainability: Permutation Feature Importance (Chapter 2) & Single-Stock SHAP.

Owner: Member 2 (因子工程 + 监督学习)
"""

from typing import Any

import pandas as pd


def compute_permutation_importance(
    model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> list[dict[str, float | str]]:
    """Compute out-of-sample Permutation Feature Importance (course Chapter 2 Section 7)."""
    raise NotImplementedError("TODO (Member 2): Implement permutation_importance wrapper.")


def explain_single_stock(
    model: Any,
    feature_row: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute SHAP waterfall values for a single (symbol, trade_date) prediction."""
    raise NotImplementedError("TODO (Member 2): Implement SHAP single-sample attribution.")
