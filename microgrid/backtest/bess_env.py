"""微电网 2 MWh / 0.5 MW 储能电站物理仿真环境与规则基线（公共仿真引擎，已就绪）。

说明：
- 成员 3 可直接调用 `BatteryArbitrageEnv`、`make_weekly_episodes` 与 `evaluate_policy`
  对规则基线和自研强化学习策略进行统一口径回测；
- 所有策略评估均以真实净现金流 + 周末剩余电量按周均价结算（`env.profit_eur`）为唯一口径。
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from microgrid.config import (
    BESS_CAPACITY_MWH,
    BESS_DEGRADATION_EUR_MWH,
    BESS_INIT_SOC_MWH,
    BESS_MAX_POWER_MW,
    BESS_ONE_WAY_EFF,
    EPISODE_HOURS,
)
from microgrid.data.opsd_loader import GridDataset

ACTION_MW = (BESS_MAX_POWER_MW, 0.0, -BESS_MAX_POWER_MW)
ACTION_NAMES = ("充电 (+0.5 MW)", "静置 (0 MW)", "放电 (-0.5 MW)")


def make_weekly_episodes(ds: GridDataset, year_lo: int, year_hi: int) -> list[np.ndarray]:
    """按年份构造互不重叠的 168 小时（1 周）完整仿真回合。"""
    idxs = np.where((ds.years >= year_lo) & (ds.years <= year_hi))[0]
    idxs = idxs[(idxs >= 168) & (idxs < ds.n_hours - 25)]
    return [idxs[k : k + EPISODE_HOURS] for k in range(0, len(idxs) - EPISODE_HOURS + 1, EPISODE_HOURS)]


def rolling_price_stats(price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """严格因果 24 小时滚动均价与标准差。"""
    n = len(price)
    roll_mean = np.array([float(np.mean(price[max(0, i - 23) : i + 1])) for i in range(n)])
    roll_std = np.array([max(float(np.std(price[max(0, i - 23) : i + 1])), 2.0) for i in range(n)])
    return roll_mean, roll_std


class BatteryArbitrageEnv:
    """2 MWh / 0.5 MW 储能电站周度（168h）充放电物理仿真环境。"""

    def __init__(self, ds: GridDataset, indices: np.ndarray) -> None:
        self.ds = ds
        self.indices = indices
        self.step_idx = 0
        self.soc = BESS_INIT_SOC_MWH
        self.profit_eur = 0.0
        self.charge_cost_eur = 0.0
        self.discharge_rev_eur = 0.0
        self.degradation_eur = 0.0
        self.throughput_mwh = 0.0

    @property
    def done(self) -> bool:
        return self.step_idx >= len(self.indices)

    @property
    def current_data_idx(self) -> int:
        return int(self.indices[self.step_idx])

    def step(self, action: int) -> tuple[bool, float]:
        """执行动作 (0=充电, 1=静置, 2=放电)，返回 (是否回合结束, 当步真实净现金流)。"""
        i = int(self.indices[self.step_idx])
        p = float(self.ds.price_eur_mwh[i])
        mw = ACTION_MW[action]

        if mw > 0.0:
            max_grid = (BESS_CAPACITY_MWH - self.soc) / BESS_ONE_WAY_EFF
            grid_mwh = min(mw, max_grid)
            self.soc += grid_mwh * BESS_ONE_WAY_EFF
            deg = BESS_DEGRADATION_EUR_MWH * grid_mwh
            cash = -grid_mwh * p - deg
            self.charge_cost_eur += grid_mwh * p
            self.degradation_eur += deg
            self.throughput_mwh += grid_mwh * BESS_ONE_WAY_EFF
        elif mw < 0.0:
            max_grid = self.soc * BESS_ONE_WAY_EFF
            grid_mwh = min(-mw, max_grid)
            self.soc -= grid_mwh / BESS_ONE_WAY_EFF
            deg = BESS_DEGRADATION_EUR_MWH * grid_mwh
            cash = grid_mwh * p - deg
            self.discharge_rev_eur += grid_mwh * p
            self.degradation_eur += deg
            self.throughput_mwh += grid_mwh / BESS_ONE_WAY_EFF
        else:
            cash = 0.0

        self.profit_eur += cash
        self.step_idx += 1

        if self.step_idx == len(self.indices):
            # 回合末剩余电量按本周均价结算，杜绝期末倒空电池的套利作弊
            settle = (self.soc - BESS_INIT_SOC_MWH) * float(np.mean(self.ds.price_eur_mwh[self.indices]))
            self.profit_eur += settle
            cash += settle

        return self.done, cash


def rule_idle(_env: BatteryArbitrageEnv, _i: int) -> int:
    """基线 1：无储能静置（全时段不动作）。"""
    return 1


def rule_fixed_tou(env: BatteryArbitrageEnv, i: int) -> int:
    """基线 2：固定定时充放（凌晨 1-5 时充电，傍晚 17-21 时放电）。"""
    h = int(env.ds.hours[i])
    if 1 <= h <= 5:
        return 0
    if 17 <= h <= 21:
        return 2
    return 1


def make_rolling_threshold_rule(roll_mean: np.ndarray, roll_std: np.ndarray):
    """基线 3：基于过去 24h 滚动均价 z-score 的阈值套利规则。"""

    def _rule(env: BatteryArbitrageEnv, i: int) -> int:
        z = (float(env.ds.price_eur_mwh[i]) - float(roll_mean[i])) / float(roll_std[i])
        if z < -0.6:
            return 0
        if z > 0.6:
            return 2
        return 1

    return _rule


def evaluate_rule_policy(ds: GridDataset, episodes: list[np.ndarray], policy_fn) -> dict:
    """在给定周度回合集合上评估任意规则策略。"""
    total_profit = 0.0
    total_rev = 0.0
    total_chg = 0.0
    total_deg = 0.0
    total_throughput = 0.0
    counts: Counter = Counter()

    for sl in episodes:
        env = BatteryArbitrageEnv(ds, sl)
        while not env.done:
            idx = env.current_data_idx
            action = int(policy_fn(env, idx))
            counts[action] += 1
            env.step(action)
        total_profit += env.profit_eur
        total_rev += env.discharge_rev_eur
        total_chg += env.charge_cost_eur
        total_deg += env.degradation_eur
        total_throughput += env.throughput_mwh

    efc = total_throughput / (2.0 * BESS_CAPACITY_MWH)
    return {
        "net_profit_eur": round(total_profit, 2),
        "discharge_revenue_eur": round(total_rev, 2),
        "charge_cost_eur": round(total_chg, 2),
        "degradation_cost_eur": round(total_deg, 2),
        "equivalent_cycles": round(efc, 1),
        "profit_per_cycle_eur": round(total_profit / efc if efc > 1e-6 else 0.0, 2),
        "action_counts": {"charge": counts[0], "idle": counts[1], "discharge": counts[2]},
    }
