from typing import Literal

from fastapi import APIRouter

from backend.schemas import DiagnoseResponse, ShapFeatureItem

router = APIRouter(prefix="/diagnose")


@router.get("/{symbol}", response_model=DiagnoseResponse)
def diagnose_stock(
    symbol: str,
    trade_date: str = "2026-12-02",
    rl_policy: Literal["q_learning", "sarsa"] = "q_learning",
) -> DiagnoseResponse:
    """Real-time Unsupervised + Supervised + RL 3-model inference + SHAP waterfall (Week 1 mock)."""
    # TODO (Member 4): Wire preloaded PCA/Clustering + Alpha/Meta + RL Q-Table & SHAP.
    return DiagnoseResponse(
        symbol=symbol,
        name="贵州茅台" if symbol.lower() == "sh.600519" else "演示标的",
        trade_date=trade_date,
        regime={"regime_id": 0, "regime_label": "低波慢牛", "pca_x": -1.12, "pca_y": 0.45},
        alpha={"score": 1.42, "rank_pct": 0.94, "selected": True},
        meta={"win_prob": 0.68, "passed_filter": True},
        rl_decision={
            "policy": rl_policy,
            "state_label": "低波慢牛 | 强信号 | 安全(<3%)",
            "target_gross_position": 1.0 if rl_policy == "q_learning" else 0.7,
            "suggested_stock_weight": 0.033 if rl_policy == "q_learning" else 0.023,
            "q_values": [0.01, 0.04, 0.09, 0.14],
        },
        shap_waterfall={
            "base_value": 0.50,
            "features": [
                ShapFeatureItem(name="idiosyncratic_vol_20d", value=-1.15, shap_value=0.09),
                ShapFeatureItem(name="turnover_std_20d", value=-0.88, shap_value=0.06),
                ShapFeatureItem(name="vwap_deviation", value=0.65, shap_value=0.04),
                ShapFeatureItem(name="ret_20d", value=1.10, shap_value=-0.03),
            ],
        },
    )
