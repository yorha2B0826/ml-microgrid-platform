"""成员 1 无监督学习（电网日负荷运行态聚类）路由。"""

from fastapi import APIRouter, Request

router = APIRouter(tags=["profiles"])


@router.get("/profiles")
def get_profiles(request: Request) -> dict:
    return request.app.state.microgrid.report("profiles")
