from fastapi import APIRouter, Request

from backend.schemas import ArrivalPrediction, ArrivalRequest

router = APIRouter(prefix="/prediction", tags=["监督学习"])


@router.get("/report")
def report(request: Request):
    return request.app.state.charging.supervised_report


@router.post("/session", response_model=ArrivalPrediction)
def predict(payload: ArrivalRequest, request: Request):
    return request.app.state.charging.predict(payload)
