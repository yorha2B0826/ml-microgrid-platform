"""Optimistic full-information linear-programming upper bound for replay energy.

Owner: 成员 3（强化学习 + 调度回测引擎）
"""


def energy_upper_bound(episode):
    """Compute the maximum deliverable kWh under full future knowledge via scipy.optimize.linprog.

    TODO (成员 3):
    - 构造单车上限（s.energy）与单时隙全站功率上限（SITE_KW * STEP）约束矩阵；
    - 使用 `scipy.optimize.linprog(..., method="highs")` 求解理想能量上界（仅作理论参照）。
    """
    raise NotImplementedError("TODO (成员 3): 实现线性规划能量理论上界 energy_upper_bound。")
