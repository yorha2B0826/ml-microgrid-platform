"""成员 3 强化学习（储能套利回测与实时决策仿真）路由。"""

from fastapi import APIRouter, Request

from backend.schemas import DispatchSimRequest

router = APIRouter(tags=["dispatch"])


@router.get("/dispatch")
def get_dispatch(request: Request) -> dict:
    return request.app.state.microgrid.report("dispatch")


@router.post("/dispatch/simulate")
def simulate_dispatch(req: DispatchSimRequest, request: Request) -> dict:
    return request.app.state.microgrid.simulate_dispatch(req)
