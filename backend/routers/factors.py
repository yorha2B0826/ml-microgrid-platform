from typing import Literal

from fastapi import APIRouter

from backend.schemas import (
    CalibrationPoint,
    FactorAnalysisResponse,
    PermutationImportanceItem,
)

router = APIRouter(prefix="/factors")


@router.get("/analysis", response_model=FactorAnalysisResponse)
def get_factor_analysis(
    model: Literal["lightgbm", "gbdt", "ridge", "elasticnet"] = "lightgbm",
    meta_model: Literal["rf", "lr", "svm"] = "rf",
    horizon: int = 5,
) -> FactorAnalysisResponse:
    """Return supervised regression & classification evaluation payload (Week 1 mock)."""
    # TODO (Member 4): Load real OOS evaluation reports from Member 2's supervised_eval.json.
    return FactorAnalysisResponse(
        model=model,
        meta_model=meta_model,
        horizon=horizon,
        summary={
            "mean_ic": 0.041,
            "mean_rank_ic": 0.048,
            "icir": 0.62,
            "rank_icir": 0.74,
            "pr_auc": 0.642,
            "roc_auc": 0.618,
            "brier_score": 0.189,
        },
        ic_series=[
            {"date": "2026-11-25", "ic": 0.052, "rank_ic": 0.061},
            {"date": "2026-12-02", "ic": 0.031, "rank_ic": 0.039},
        ],
        quantile_nav={
            "dates": ["2026-11-25", "2026-12-02"],
            "q1": [1.0, 0.992],
            "q2": [1.0, 0.998],
            "q3": [1.0, 1.003],
            "q4": [1.0, 1.011],
            "q5": [1.0, 1.021],
            "long_short": [1.0, 1.029],
        },
        feature_importance=[
            {"factor": "idiosyncratic_vol_20d", "importance": 0.19},
            {"factor": "turnover_std_20d", "importance": 0.16},
            {"factor": "parkinson_vol_20d", "importance": 0.14},
            {"factor": "amihud_illiquidity_20d", "importance": 0.11},
        ],
        permutation_importance=[
            PermutationImportanceItem(
                factor="idiosyncratic_vol_20d", mean_drop=0.014, std_drop=0.002
            ),
            PermutationImportanceItem(factor="turnover_std_20d", mean_drop=0.011, std_drop=0.002),
            PermutationImportanceItem(factor="corr_ret_turn_20d", mean_drop=0.008, std_drop=0.001),
        ],
        calibration_curve=[
            CalibrationPoint(prob_pred=0.25, prob_true=0.27, count=420),
            CalibrationPoint(prob_pred=0.45, prob_true=0.44, count=890),
            CalibrationPoint(prob_pred=0.65, prob_true=0.63, count=760),
            CalibrationPoint(prob_pred=0.82, prob_true=0.79, count=310),
        ],
    )
