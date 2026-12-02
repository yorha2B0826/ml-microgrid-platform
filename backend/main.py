"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.db import init_db
from backend.routers import backtest, diagnose, factors, health, regime


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    # TODO (Member C): Preload .joblib models & Parquet feature caches into memory here.
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=settings.api_prefix, tags=["Health"])
app.include_router(regime.router, prefix=settings.api_prefix, tags=["Regime"])
app.include_router(factors.router, prefix=settings.api_prefix, tags=["Factors"])
app.include_router(backtest.router, prefix=settings.api_prefix, tags=["Backtest"])
app.include_router(diagnose.router, prefix=settings.api_prefix, tags=["Diagnose"])
