from fastapi import APIRouter, Request

from backend.schemas import Health

router = APIRouter(tags=["平台"])


@router.get("/health", response_model=Health)
def health(request: Request):
    service = request.app.state.charging
    return {
        "status": "ready",
        "test_windows": len(service.replay_windows),
        "model_stages": ["profiles", "prediction", "dispatch"],
    }


@router.get("/dataset")
def dataset(request: Request):
    return request.app.state.charging.dataset
