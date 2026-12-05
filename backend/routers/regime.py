from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException

from backend.schemas import ElbowPoint, RegimeOverviewResponse, RegimePoint, RegimeScatterPoint

router = APIRouter(prefix="/regime")


@router.get("/overview", response_model=RegimeOverviewResponse)
def get_regime_overview(
    method: Literal["kmeans", "hierarchical", "dbscan", "gmm"] = "kmeans",
    start_date: date | None = None,
    end_date: date | None = None,
) -> RegimeOverviewResponse:
    """Return market regime timeline, PCA 2D scatter & SSE elbow curve (Week 1 mock)."""
    # TODO (Member 4): Load Member 1's regime_daily.parquet & regime_metrics.json.
    if start_date and end_date and start_date > end_date:
        raise HTTPException(422, detail="start_date must not be later than end_date")

    result = RegimeOverviewResponse(
        method=method,
        metrics={
            "silhouette_score": 0.48,
            "avg_persistence_days": 24.5,
            "noise_ratio": 0.04 if method == "dbscan" else 0.0,
            "panic_state_return_var": 0.00042,
        },
        elbow_curve=[
            ElbowPoint(k=2, sse=3120.5, silhouette=0.44),
            ElbowPoint(k=3, sse=2180.2, silhouette=0.48),
            ElbowPoint(k=4, sse=1790.8, silhouette=0.41),
            ElbowPoint(k=5, sse=1540.3, silhouette=0.37),
        ],
        timeline=[
            RegimePoint(
                date="2026-12-01",
                open=4075.4,
                high=4096.2,
                low=4066.6,
                close=4082.3,
                volume=2.10e10,
                regime_id=0,
                regime_label="低波慢牛",
                position_cap=1.0,
            ),
            RegimePoint(
                date="2026-12-02",
                open=4080.9,
                high=4093.6,
                low=4053.9,
                close=4076.1,
                volume=1.83e10,
                regime_id=1,
                regime_label="高波震荡",
                position_cap=0.7,
            ),
        ],
        scatter_2d=[
            RegimeScatterPoint(
                date="2026-12-01", x=-1.12, y=0.45, regime_id=0, regime_label="低波慢牛"
            ),
            RegimeScatterPoint(
                date="2026-12-02", x=0.84, y=-0.31, regime_id=1, regime_label="高波震荡"
            ),
        ],
    )

    def in_range(trading_day: str) -> bool:
        day = date.fromisoformat(trading_day)
        return (start_date is None or start_date <= day) and (end_date is None or day <= end_date)

    result.timeline = [point for point in result.timeline if in_range(point.date)]
    result.scatter_2d = [point for point in result.scatter_2d if in_range(point.date)]
    return result
