"""健康检查与数据集元信息路由。"""

from fastapi import APIRouter, Request

from microgrid.config import DATASET_REGION

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    svc = request.app.state.microgrid
    return {
        "status": "ok",
        "dataset_region": DATASET_REGION,
        # 沿用报告就绪口径，不将它解释为可执行实时仿真。
        "models_ready": {
            name: isinstance(report, dict) and not report["is_mock"] for name, report in svc.reports.items()
        },
    }


@router.get("/dataset")
def dataset(request: Request) -> dict:
    return request.app.state.microgrid.dataset_summary()
