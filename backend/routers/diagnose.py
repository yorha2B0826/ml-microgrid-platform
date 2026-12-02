from fastapi import APIRouter

from backend.schemas import DiagnoseResponse, ShapFeatureItem

router = APIRouter(prefix="/diagnose")


@router.get("/{symbol}", response_model=DiagnoseResponse)
def diagnose_stock(symbol: str, trade_date: str = "2025-12-01") -> DiagnoseResponse:
    """Real-time 3-model inference + SHAP waterfall explanation for one stock (Week 1 mock)."""
    # TODO (Member C): Call preloaded Regime + Alpha + Meta models & quant.models.explain.
    return DiagnoseResponse(
        symbol=symbol,
        name="示例成分股",
        trade_date=trade_date,
        regime={"regime_id": 0, "regime_label": "低波慢牛", "position_cap": 1.0},
        alpha={"score": 1.42, "rank_pct": 0.94, "selected": True},
        meta={"win_prob": 0.68, "passed_filter": True, "suggested_weight": 0.045},
        shap_waterfall={
            "base_value": 0.50,
            "features": [
                ShapFeatureItem(name="alpha_score", value=1.42, shap_value=0.11),
                ShapFeatureItem(name="regime_low_vol_bull", value=1.0, shap_value=0.06),
                ShapFeatureItem(name="vwap_deviation", value=-0.85, shap_value=0.04),
                ShapFeatureItem(name="idiosyncratic_vol_20d", value=1.20, shap_value=-0.03),
            ],
        },
    )
