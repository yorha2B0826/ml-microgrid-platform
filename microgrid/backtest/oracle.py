"""成员 3：线性规划全知理论上限（LP Oracle）求解模块。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from microgrid.config import (
    BESS_CAPACITY_MWH,
    BESS_DEGRADATION_EUR_MWH,
    BESS_INIT_SOC_MWH,
    BESS_MAX_POWER_MW,
    BESS_ONE_WAY_EFF,
)
from microgrid.data.opsd_loader import GridDataset


def solve_lp_oracle(ds: GridDataset, episodes: list[np.ndarray]) -> float:
    """求解储能套利的事后全知线性规划理论上限（EUR）。

    在每个周度回合内求解精确线性规划：
    - 决策变量：`c_t, d_t in [0, PMAX]`（充电/放电电网侧功率 MW）
    - 目标函数：最大化 `sum(d_t * (p_t - DEG) - c_t * (p_t + DEG))`
    - 约束条件：任意时刻 `0 <= SOC_0 + sum_{j<=t}(ETA * c_j - d_j / ETA) <= CAP`，
      且期末 `SOC_T == SOC_0`（杜绝期末倒空电池的套利作弊）。
    """
    total = 0.0
    for sl in episodes:
        t_len = len(sl)
        p = ds.price_eur_mwh[sl]
        c_obj = np.r_[p + BESS_DEGRADATION_EUR_MWH, -(p - BESS_DEGRADATION_EUR_MWH)]

        a_ub = lil_matrix((2 * t_len, 2 * t_len))
        b_ub = np.zeros(2 * t_len)
        for t in range(t_len):
            for j in range(t + 1):
                a_ub[t, j] = BESS_ONE_WAY_EFF
                a_ub[t, t_len + j] = -1.0 / BESS_ONE_WAY_EFF
                a_ub[t_len + t, j] = -BESS_ONE_WAY_EFF
                a_ub[t_len + t, t_len + j] = 1.0 / BESS_ONE_WAY_EFF
            b_ub[t] = BESS_CAPACITY_MWH - BESS_INIT_SOC_MWH
            b_ub[t_len + t] = BESS_INIT_SOC_MWH

        a_eq = np.zeros((1, 2 * t_len))
        a_eq[0, :t_len] = BESS_ONE_WAY_EFF
        a_eq[0, t_len:] = -1.0 / BESS_ONE_WAY_EFF

        res = linprog(
            c_obj,
            A_ub=a_ub.tocsr(),
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=np.array([0.0]),
            bounds=(0.0, BESS_MAX_POWER_MW),
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"LP Oracle 求解失败: {res.message}")
        total += float(-res.fun)
    return total
