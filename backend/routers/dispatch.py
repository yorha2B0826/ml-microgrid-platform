"""成员 3 强化学习（储能套利回测与实时决策仿真）路由。"""

from fastapi import APIRouter, HTTPException, Request

from backend.schemas import DispatchSimRequest

router = APIRouter(tags=["dispatch"])


@router.get("/dispatch")
def get_dispatch(request: Request) -> dict:
    return request.app.state.microgrid.dispatch


@router.post("/dispatch/simulate")
def simulate_dispatch(req: DispatchSimRequest, request: Request) -> dict:
    try:
        return request.app.state.microgrid.simulate_dispatch(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
