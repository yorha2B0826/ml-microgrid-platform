"""SHAP Explainability for single-stock decision attribution and global factor importance.

Owner: Member 3 (分类 + 回测与 SHAP)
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
