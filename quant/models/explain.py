"""Out-of-sample feature importance and local explanations of the Alpha score."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from quant.models.alpha import AlphaPredictor


def compute_permutation_importance(
    model: AlphaPredictor,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> list[dict[str, float | str]]:
    """Shuffle each factor within validation dates and measure the drop in daily RankIC."""
    dates = X_val.index.get_level_values("date")
    groups = pd.Series(np.arange(len(X_val))).groupby(dates).indices
    actual = np.asarray(y_val)
    targets = []
    for positions in groups.values():
        positions = positions[np.isfinite(actual[positions])]
        if len(positions) < 3 or np.ptp(actual[positions]) == 0:
            continue
        ranked = rankdata(actual[positions])
        centered = ranked - ranked.mean()
        targets.append((positions, centered / np.linalg.norm(centered)))
    if not targets:
        return []

    def score(values: np.ndarray) -> float:
        daily = []
        for positions, ranked_target in targets:
            ranks = rankdata(values[positions])
            ranks -= ranks.mean()
            norm = np.linalg.norm(ranks)
            daily.append(float(ranks @ ranked_target / norm) if norm > 0 else 0.0)
        return float(np.mean(daily))

    baseline = score(model.predict(X_val))
    rng = np.random.default_rng(random_state)
    results = []
    permuted = X_val.copy()
    for factor in model.feature_cols:
        original = X_val[factor].to_numpy()
        drops = []
        for _ in range(n_repeats):
            shuffled = original.copy()
            for positions in groups.values():
                shuffled[positions] = rng.permutation(original[positions])
            permuted[factor] = shuffled
            drops.append(baseline - score(model.predict(permuted)))
        permuted[factor] = original
        results.append(
            {"factor": factor, "mean_drop": float(np.mean(drops)), "std_drop": float(np.std(drops))}
        )
    return sorted(results, key=lambda item: item["mean_drop"], reverse=True)


def explain_single_stock(
    model: AlphaPredictor,
    feature_row: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Explain a single Alpha prediction. Keep omitted contributions in one waterfall bar."""
    if model.model is None or len(feature_row) != 1 or top_k < 1:
        raise ValueError("Provide a fitted alpha model, one feature row and a positive top_k.")

    imputer, estimator = model.model.steps
    imputed = imputer[1].transform(feature_row[model.feature_cols])
    if hasattr(estimator[1], "coef_"):
        base = float(estimator[1].intercept_)
        values = imputed.iloc[0].to_numpy() * estimator[1].coef_
    else:
        import shap

        explanation = shap.TreeExplainer(estimator[1])(imputed)
        base = float(explanation.base_values[0])
        values = explanation.values[0]
    order = np.argsort(-np.abs(values), kind="stable")
    features = [
        {
            "name": model.feature_cols[i],
            "value": float(imputed.iat[0, i]),
            "shap_value": float(values[i]),
        }
        for i in order[:top_k]
    ]
    if len(order) > top_k:
        features.append(
            {
                "name": "other_factors",
                "value": 0.0,
                "shap_value": float(values[order[top_k:]].sum()),
            }
        )
    return {"base_value": base, "features": features}
