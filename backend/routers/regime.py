from typing import Literal

from fastapi import APIRouter

from backend.schemas import RegimeOverviewResponse, RegimePoint, RegimeScatterPoint

router = APIRouter(prefix="/regime")


@router.get("/overview", response_model=RegimeOverviewResponse)
def get_regime_overview(
    method: Literal["gmm", "kmeans", "hierarchical"] = "gmm",
    start_date: str | None = None,
    end_date: str | None = None,
) -> RegimeOverviewResponse:
    """Return market regime timeline & 2D PCA/t-SNE scatter (mock placeholder for Week 1)."""
    # TODO (Member C): Replace mock payload with real precomputed artifacts from Member B.
    _ = (start_date, end_date)
    return RegimeOverviewResponse(
        method=method,
        metrics={
            "silhouette_score": 0.48,
            "avg_persistence_days": 24.5,
            "panic_state_return_var": 0.00042,
        },
        timeline=[
            RegimePoint(
                date="2025-11-28",
                open=3910.0,
                high=3955.0,
                low=3895.0,
                close=3942.0,
                volume=1.25e8,
                regime_id=0,
                regime_label="低波慢牛",
                position_cap=1.0,
            ),
            RegimePoint(
                date="2025-12-01",
                open=3940.0,
                high=3960.0,
                low=3860.0,
                close=3878.0,
                volume=1.68e8,
                regime_id=1,
                regime_label="高波震荡",
                position_cap=0.7,
            ),
        ],
        scatter_2d=[
            RegimeScatterPoint(
                date="2025-11-28", x=-1.12, y=0.45, regime_id=0, regime_label="低波慢牛"
            ),
            RegimeScatterPoint(
                date="2025-12-01", x=0.84, y=-0.31, regime_id=1, regime_label="高波震荡"
            ),
        ],
    )
