"""Pydantic schemas aligned with docs/API_SPEC.md."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    mode: Literal["mock", "live"] = "mock"
    loaded_models: list[str] = Field(default_factory=list)


class RegimePoint(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    regime_id: int
    regime_label: str
    position_cap: float


class RegimeScatterPoint(BaseModel):
    date: str
    x: float
    y: float
    regime_id: int
    regime_label: str


class RegimeOverviewResponse(BaseModel):
    method: str
    metrics: dict[str, float]
    timeline: list[RegimePoint]
    scatter_2d: list[RegimeScatterPoint]


class FactorAnalysisResponse(BaseModel):
    model: str
    horizon: int
    summary: dict[str, float]
    ic_series: list[dict[str, float | str]]
    quantile_nav: dict[str, list[float | str]]
    feature_importance: list[dict[str, float | str]]


class BacktestRequest(BaseModel):
    alpha_model: Literal["lightgbm", "ridge", "elasticnet"] = "lightgbm"
    regime_model: Literal["gmm", "kmeans", "hierarchical"] = "gmm"
    meta_model: Literal["rf", "lr", "svm"] = "rf"
    top_pct: float = Field(default=0.10, ge=0.02, le=0.50)
    take_profit_k: float = Field(default=2.0, ge=0.5, le=5.0)
    stop_loss_k: float = Field(default=1.5, ge=0.5, le=5.0)
    max_holding_days: int = Field(default=10, ge=1, le=60)
    prob_threshold: float = Field(default=0.55, ge=0.0, le=0.95)
    cost_bps: float = Field(default=15.0, ge=0.0, le=100.0)
    enable_regime_control: bool = True
    enable_meta_labeling: bool = True
    panic_position_cap: float = Field(default=0.40, ge=0.0, le=1.0)


class BacktestResponse(BaseModel):
    run_id: int | None = None
    elapsed_ms: float
    metrics: dict[str, float]
    curves: dict[str, list[float | str]]


class ShapFeatureItem(BaseModel):
    name: str
    value: float
    shap_value: float


class DiagnoseResponse(BaseModel):
    symbol: str
    name: str
    trade_date: str
    regime: dict[str, float | int | str]
    alpha: dict[str, float | bool]
    meta: dict[str, float | bool]
    shap_waterfall: dict[str, float | list[ShapFeatureItem]]
