"""健康检查与数据集元信息路由。"""

from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    svc = request.app.state.microgrid
    return {
        "status": "ok",
        "dataset_region": svc.dataset["region"],
        "models_ready": {
            "profiles": not svc.profiles.get("is_mock", False),
            "prediction": not svc.prediction.get("is_mock", False),
            "dispatch": not svc.dispatch.get("is_mock", False),
        },
    }


@router.get("/dataset")
def dataset(request: Request) -> dict:
    return request.app.state.microgrid.dataset
