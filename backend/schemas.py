"""FastAPI 请求与响应数据模型定义（严格对齐 docs/API_SPEC.md）。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class DispatchSimRequest(BaseModel):
    """单小时储能套利实时决策仿真请求。"""

    soc_mwh: float = Field(
        1.0, ge=0.0, le=2.0, strict=True, allow_inf_nan=False, description="当前电池荷电状态 (0~2 MWh)"
    )
    hour: int = Field(3, ge=0, le=23, strict=True, description="当前小时 (0~23)")
    price_now_eur_mwh: float = Field(
        12.0, strict=True, allow_inf_nan=False, description="当前小时日前电价 (EUR/MWh)"
    )
    roll_mean_24h_eur_mwh: float = Field(
        28.0, strict=True, allow_inf_nan=False, description="过去 24h 滚动均价 (EUR/MWh)"
    )
    pred_mean_6h_eur_mwh: float = Field(
        24.0, strict=True, allow_inf_nan=False, description="预测未来 6h 均价 (EUR/MWh)"
    )
    pred_mean_24h_eur_mwh: float = Field(
        30.0, strict=True, allow_inf_nan=False, description="预测未来 24h 均价 (EUR/MWh)"
    )
    algorithm: str | None = Field(None, description="指定 RL 算法名称，留空则采用推荐策略")
