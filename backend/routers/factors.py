from typing import Literal

from fastapi import APIRouter

from backend.schemas import FactorAnalysisResponse

router = APIRouter(prefix="/factors")


@router.get("/analysis", response_model=FactorAnalysisResponse)
def get_factor_analysis(
    model: Literal["lightgbm", "ridge", "elasticnet"] = "lightgbm",
    horizon: int = 5,
) -> FactorAnalysisResponse:
    """Return IC time series, 5-quantile NAV curves, and feature importance (Week 1 mock)."""
    # TODO (Member C): Load real OOS evaluation reports from Member B.
    return FactorAnalysisResponse(
        model=model,
        horizon=horizon,
        summary={
            "mean_ic": 0.041,
            "mean_rank_ic": 0.048,
            "icir": 0.62,
            "rank_icir": 0.74,
        },
        ic_series=[
            {"date": "2025-11-24", "ic": 0.052, "rank_ic": 0.061},
            {"date": "2025-12-01", "ic": 0.031, "rank_ic": 0.039},
        ],
        quantile_nav={
            "dates": ["2025-11-24", "2025-12-01"],
            "q1": [1.0, 0.992],
            "q2": [1.0, 0.998],
            "q3": [1.0, 1.003],
            "q4": [1.0, 1.011],
            "q5": [1.0, 1.021],
            "long_short": [1.0, 1.029],
        },
        feature_importance=[
            {"factor": "ret_20d_neutral", "importance": 0.18},
            {"factor": "idiosyncratic_vol_20d", "importance": 0.15},
            {"factor": "amihud_illiquidity_20d", "importance": 0.13},
            {"factor": "vwap_deviation", "importance": 0.11},
        ],
    )
