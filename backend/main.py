"""FastAPI 应用入口（成员 4 负责维护与前端静态托管）。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from backend.routers import dispatch, health, prediction, profiles
from backend.service import MicrogridService
from microgrid.config import ROOT


def create_app(serve_frontend: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with threadpool_limits(limits=1):
            app.state.microgrid = MicrogridService()
            yield

    app = FastAPI(
        title="智能微电网风光功率预测与储能套利调度平台",
        version="1.0.0",
        lifespan=lifespan,
    )
    for module in (health, profiles, prediction, dispatch):
        app.include_router(module.router, prefix="/api")

    dist = ROOT / "frontend" / "dist"
    if serve_frontend and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
