from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from threadpoolctl import threadpool_limits

from backend.routers import dispatch, health, prediction, profiles
from backend.service import ChargingService
from charging.config import ROOT


def create_app(serve_frontend=True):
    @asynccontextmanager
    async def lifespan(app):
        with threadpool_limits(limits=1):
            app.state.charging = ChargingService()
            yield

    app = FastAPI(title="园区充电调度实验台", version="1.0.0", lifespan=lifespan)
    for module in (health, profiles, prediction, dispatch):
        app.include_router(module.router, prefix="/api")
    dist = ROOT / "frontend" / "dist"
    if serve_frontend and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
