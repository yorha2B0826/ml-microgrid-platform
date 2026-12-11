from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/dispatch", tags=["强化学习"])


@router.get("/report")
def report(request: Request):
    return request.app.state.charging.dispatch_report


@router.get("/replay/{window}")
def replay(window: str, request: Request, strategy: str = "Q-learning"):
    service = request.app.state.charging
    if window not in service.replay_windows:
        raise HTTPException(404, "找不到该测试窗口")
    if strategy not in service.strategies:
        raise HTTPException(422, "未知调度策略")
    return service.replay(window, strategy)
