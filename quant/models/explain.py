"""SHAP Explainability for single-stock decision attribution and global factor importance.

Owner: Member B (模型与回测核心)
"""

from typing import Any

import pandas as pd


def explain_single_stock(
    model: Any,
    feature_row: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute SHAP waterfall values for a single (symbol, trade_date) prediction."""
    raise NotImplementedError("TODO (Member B): Implement SHAP single-sample attribution.")
