from fastapi import APIRouter, Request

router = APIRouter(prefix="/profiles", tags=["无监督学习"])


@router.get("/report")
def report(request: Request):
    return request.app.state.charging.profiles
