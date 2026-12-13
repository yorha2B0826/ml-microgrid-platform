"""FastAPI 应用入口（成员 4 负责维护与前端静态托管）。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from backend.routers import dispatch, health, prediction, profiles
from backend.service import DataUnavailable, MicrogridService, UnknownAlgorithm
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

    @app.exception_handler(DataUnavailable)
    async def unavailable(_request: Request, exc: DataUnavailable):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(UnknownAlgorithm)
    async def unknown_algorithm(_request: Request, exc: UnknownAlgorithm):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # 不回显非法输入本身，例如无法编码成 JSON 的 NaN / Infinity。
        detail = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    for module in (health, profiles, prediction, dispatch):
        app.include_router(module.router, prefix="/api")

    dist = ROOT / "frontend" / "dist"
    if serve_frontend and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
