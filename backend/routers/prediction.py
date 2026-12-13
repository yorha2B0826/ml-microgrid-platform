"""成员 2 监督学习（高电价预警与次小时电价/净负荷预测）路由。"""

from fastapi import APIRouter, Request

router = APIRouter(tags=["prediction"])


@router.get("/prediction")
def get_prediction(request: Request) -> dict:
    return request.app.state.microgrid.report("prediction")
