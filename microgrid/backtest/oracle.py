"""成员 3 TODO：线性规划全知理论上限（LP Oracle）求解模块。"""

from __future__ import annotations

import numpy as np

from microgrid.data.opsd_loader import GridDataset


def solve_lp_oracle(ds: GridDataset, episodes: list[np.ndarray]) -> float:
    """求解储能套利的事后全知线性规划上限（EUR）。

    TODO (成员 3):
    1. 使用 `scipy.optimize.linprog(..., method="highs")` 建模每周 168h 的充放电功率决策变量 `c_t, d_t in [0, 0.5]`；
    2. 目标函数：最大化 `sum(d_t * (p_t - DEG) - c_t * (p_t + DEG))`；
    3. 约束条件：任意时刻 `0 <= SOC_0 + sum_{j<=t}(ETA * c_j - d_j / ETA) <= CAP`，且期末 `SOC_T == SOC_0`；
    4. 返回所有回合理论最优净收益之和（用于衡量规则与 RL 策略的上限捕获率）。
    """
    raise NotImplementedError("TODO (成员 3): 请使用 scipy.optimize.linprog 实现 LP Oracle 理论上限求解。")
