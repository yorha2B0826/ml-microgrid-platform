"""Pydantic schemas aligned with docs/API_SPEC.md (Unsupervised + Supervised + RL)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    mode: Literal["mock", "live"] = "mock"
    loaded_models: list[str] = Field(default_factory=list)


class ElbowPoint(BaseModel):
    k: int
    sse: float
    silhouette: float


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
    elbow_curve: list[ElbowPoint]
    timeline: list[RegimePoint]
    scatter_2d: list[RegimeScatterPoint]


class PermutationImportanceItem(BaseModel):
    factor: str
    mean_drop: float
    std_drop: float


class CalibrationPoint(BaseModel):
    prob_pred: float
    prob_true: float
    count: int


class FactorAnalysisResponse(BaseModel):
    model: str
    meta_model: str
    horizon: int
    summary: dict[str, float]
    ic_series: list[dict[str, float | str]]
    quantile_nav: dict[str, list[float | str]]
    feature_importance: list[dict[str, float | str]]
    permutation_importance: list[PermutationImportanceItem]
    calibration_curve: list[CalibrationPoint]


class BacktestRequest(BaseModel):
    alpha_model: Literal["lightgbm", "gbdt", "ridge", "elasticnet"] = "lightgbm"
    regime_model: Literal["kmeans", "hierarchical", "dbscan", "gmm"] = "kmeans"
    meta_model: Literal["rf", "lr", "svm"] = "rf"
    rl_policy: Literal["q_learning", "sarsa", "rule", "full_invest"] = "q_learning"
    top_pct: float = Field(default=0.10, ge=0.02, le=0.50)
    prob_threshold: float = Field(default=0.50, ge=0.0, le=0.95)
    cost_bps: float = Field(default=15.0, ge=0.0, le=100.0)
    drawdown_penalty: float = Field(default=2.0, ge=0.0, le=10.0)
    enable_meta_labeling: bool = True
    panic_position_cap: float = Field(default=0.40, ge=0.0, le=1.0)


class QTableRow(BaseModel):
    state_id: int
    state_label: str
    regime_id: int
    signal_bin: int
    dd_bin: int
    best_action: float
    q_values: list[float]


class EpisodeRewardPoint(BaseModel):
    episode: int
    reward: float


class BacktestResponse(BaseModel):
    run_id: int
    elapsed_ms: float
    rl_policy: str
    mode: Literal["mock", "live"]
    created_at: datetime
    params: BacktestRequest
    metrics: dict[str, float]
    curves: dict[str, list[float | str]]
    q_table_heatmap: list[QTableRow] = Field(default_factory=list)
    episode_rewards: list[EpisodeRewardPoint] = Field(default_factory=list)


class BacktestHistoryItem(BaseModel):
    run_id: int
    created_at: datetime
    elapsed_ms: float
    params: BacktestRequest
    metrics: dict[str, float]
    has_snapshot: bool
    mode: Literal["mock", "live"] | None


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
    rl_decision: dict[str, float | str | list[float]]
    shap_waterfall: dict[str, float | list[ShapFeatureItem]]
