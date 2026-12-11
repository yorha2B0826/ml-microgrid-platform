"""成员 3 TODO：强化学习 —— 微电网储能电站跨时段套利控制 MDP。

负责人：成员 3（强化学习与回测工程师）
输入：
- `ds`: `microgrid.data.opsd_loader.GridDataset`
- `pred_mean_6h`, `pred_mean_24h`: 来自成员 2 的严格因果多步电价预测
产出工件：
- `artifacts/reports/dispatch.json`（严格符合 docs/API_SPEC.md）
- `artifacts/models/dispatch.joblib`（包含 VI / SARSA / Q-learning 策略表与推荐算法）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microgrid.data.opsd_loader import GridDataset

N_SOC = 4
N_HOUR_BLOCK = 4
N_PRICE_POS = 5
N_TREND = 2
N_STATES = N_SOC * N_HOUR_BLOCK * N_PRICE_POS * N_TREND
TERMINAL_STATE = N_STATES


@dataclass
class RLResult:
    """成员 3 模块标准输出契约。"""

    policies: dict[str, np.ndarray]
    recommended_algorithm: str
    report: dict


def encode_rl_state(
    soc_mwh: float,
    hour: int,
    price_now: float,
    roll_mean_24h: float,
    pred_mean_6h: float,
    pred_mean_24h: float,
) -> int:
    """将当前 SOC、时段块、当前电价相对未来 24h 预测均价的盈亏价差与短期趋势编码为离散状态 ID。

    TODO (成员 3):
    实现 160 维紧凑离散状态编码（`0 <= state_id < N_STATES`），供训练阶段与后端实时推理共用。
    """
    raise NotImplementedError("TODO (成员 3): 请实现强化学习储能套利 MDP 离散状态编码。")


def train_rl_arbitrage(
    ds: GridDataset,
    pred_mean_6h: np.ndarray,
    pred_mean_24h: np.ndarray,
) -> RLResult:
    """训练经验价值迭代（VI）、Expected SARSA 与 Q-learning，并与规则基线及 LP Oracle 对比。

    TODO (成员 3):
    1. 使用 `microgrid.backtest.bess_env.make_weekly_episodes` 划分 2016-2018 训练周 / 2019 验证周 / 2020 测试周；
    2. 在训练阶段结合 Ng-Harada-Russell 势能塑形奖励解决跨 12h 套利信用分配延迟；
    3. 分别实现并训练：经验价值迭代（Value Iteration）、Expected SARSA、Q-learning（验证集早停选优）；
    4. 使用统一口径真实净现金流（`BatteryArbitrageEnv.profit_eur`）对比：
       无储能静置、均值阈值规则、固定定时充放、VI、SARSA、Q-learning 与 LP Oracle 理论上限；
    5. 导出测试集典型高价差周的 168 小时充放电轨迹供前端 ECharts 可视化展示。
    """
    raise NotImplementedError("TODO (成员 3): 请实现 Value Iteration / SARSA / Q-learning 储能套利控制模块。")
