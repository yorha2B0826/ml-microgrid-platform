"""成员 3：强化学习 —— 微电网 2 MWh / 0.5 MW 储能电站跨时段套利控制 MDP。

核心设计：
1. 经典表格型 RL（450 维紧凑离散状态，便于教学对比与状态查表）：
   - 物理对齐 5 档 SOC（0.0 / 0.5 / 1.0 / 1.5 / 2.0 MWh，匹配 0.5 MW 充放电步长）
   - 6 段日内双峰双谷时段 + 5 档盈亏价差 + 3 档 6h 价格趋势
   - 对比：经验价值迭代（VI）、Expected SARSA、Q-learning
2. 进阶连续状态价值逼近 RL（零未来信息泄漏，突破表格维数灾难）：
   - 利用储能电站“价格接受者”物理结构，在后决策状态（Post-Decision State）上直接学习
     各 SOC 档位的边际储能价值 lambda_k(x_t) = dW(soc, x_t) / d(soc)，决策时解析计入
     精确实时电价、95% 单程效率、2 EUR/MWh 循环退化成本与 [0, 2] MWh 容量边界；
   - 严格因果特征仅使用 <= t 实测电网/市场观测（电价滞后与滚动分位、风光出力、净负荷、
     日历周期）+ 成员 2 因果多步均价预测（不使用无发布时间戳的 load_forecast_mw）；
   - 实现并对比：
     * 拟合值迭代 (FVI)：纯 Bellman 后决策值迭代（Ridge + HistGBDT 融合）
     * Dual-DP 价值近似：仅在 2015–2018 训练集上求解后验 DP 边际价值并由因果特征拟合
3. 统一评估：所有策略（3 基线 + 3 表格 RL + 2 连续状态 RL）严格使用
   `BatteryArbitrageEnv.profit_eur` 真实净现金流 + 期末余额结算，并与 LP Oracle 上限对比。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from microgrid.backtest.bess_env import (
    ACTION_NAMES,
    BatteryArbitrageEnv,
    evaluate_rule_policy,
    make_rolling_threshold_rule,
    make_weekly_episodes,
    rolling_price_stats,
    rule_fixed_tou,
    rule_idle,
)
from microgrid.backtest.oracle import solve_lp_oracle
from microgrid.config import (
    BESS_CAPACITY_MWH,
    BESS_DEGRADATION_EUR_MWH,
    BESS_INIT_SOC_MWH,
    BESS_MAX_POWER_MW,
    BESS_ONE_WAY_EFF,
    EPISODE_HOURS,
    RL_GAMMA,
    SEED,
    TEST_YEAR,
    TRAIN_END_YEAR,
    VAL_YEAR,
)
from microgrid.data.opsd_loader import GridDataset

# 表格型 MDP 离散状态空间：SOC(5) x 时段块(6) x 盈亏价差档位(5) x 6h 趋势(3) = 450 状态
N_SOC = 5
N_HOUR_BLOCK = 6
N_PRICE_POS = 5
N_TREND = 3
N_STATES = N_SOC * N_HOUR_BLOCK * N_PRICE_POS * N_TREND
TERMINAL_STATE = N_STATES

REF_FORECAST_WEIGHT = 0.70
BREAKEVEN_LO_MULT = 0.65
BREAKEVEN_HI_MULT = 1.70
SHORT_TREND_THRESHOLD_EUR = 2.0

# 连续状态后决策价值函数 SOC 网格（0.0 / 0.5 / 1.0 / 1.5 / 2.0 MWh，4 个边际区间）
CONTINUOUS_N_GRID = 5
FVI_GAMMA = 0.998
FVI_RIDGE_WEIGHT = 0.45
DUAL_DP_RIDGE_WEIGHT = 0.40
TIE_TOL = 1e-9


def _integrate_marginal_values(dW: np.ndarray, dsoc: float) -> np.ndarray:
    """将各 SOC 区间边际价值 dW (..., K-1) 积分为后决策价值 W (..., K)，且 W[..., 0] = 0。"""
    shape = (*dW.shape[:-1], dW.shape[-1] + 1)
    W = np.zeros(shape, dtype=float)
    W[..., 1:] = np.cumsum(dW * dsoc, axis=-1)
    return W


def _interp_batch_W(W: np.ndarray, target_socs: np.ndarray, dsoc: float) -> np.ndarray:
    """沿 SOC 轴对批量价值矩阵 W (N, K) 做分段线性插值。"""
    n_grid = W.shape[1]
    pos = np.clip(target_socs / dsoc, 0.0, n_grid - 1 - 1e-9)
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    return W[:, lo] * (1.0 - frac) + W[:, lo + 1] * frac


def act_from_marginal_values(
    soc_mwh: float,
    price_now: float,
    dW_row: np.ndarray,
    socs: np.ndarray,
    gamma: float = 1.0,
) -> int:
    """给定当前连续 SOC、电价与后决策边际储能价值，解析执行一步物理 Bellman 贪心决策。"""
    n_grid = len(socs)
    dsoc = float(socs[1] - socs[0])
    W_row = _integrate_marginal_values(np.asarray(dW_row, dtype=float), dsoc)

    def _eval_W(c: float) -> float:
        pos = min(max(c / dsoc, 0.0), n_grid - 1 - 1e-9)
        lo = int(pos)
        frac = pos - lo
        return float(W_row[lo] * (1.0 - frac) + W_row[lo + 1] * frac)

    max_grid_c = (BESS_CAPACITY_MWH - soc_mwh) / BESS_ONE_WAY_EFF
    grid_c = min(BESS_MAX_POWER_MW, max(0.0, max_grid_c))
    v_charge = (
        -grid_c * price_now
        - BESS_DEGRADATION_EUR_MWH * grid_c
        + gamma * _eval_W(soc_mwh + grid_c * BESS_ONE_WAY_EFF)
    )

    v_idle = gamma * _eval_W(soc_mwh)

    max_grid_d = soc_mwh * BESS_ONE_WAY_EFF
    grid_d = min(BESS_MAX_POWER_MW, max(0.0, max_grid_d))
    v_discharge = (
        grid_d * price_now
        - BESS_DEGRADATION_EUR_MWH * grid_d
        + gamma * _eval_W(soc_mwh - grid_d / BESS_ONE_WAY_EFF)
    )

    # 边界无吞吐（如满电时充电、空电时放电）与静置收益相同时，优先静置避免无效指令
    if grid_c <= TIE_TOL:
        v_charge = -float("inf")
    if grid_d <= TIE_TOL:
        v_discharge = -float("inf")

    best_v = max(v_charge, v_idle, v_discharge)
    if v_idle >= best_v - TIE_TOL:
        return 1
    return 0 if v_charge >= v_discharge else 2


def encode_six_input_features(
    hour: int,
    price_now: float,
    roll_mean_24h: float,
    pred_mean_6h: float,
    pred_mean_24h: float,
) -> np.ndarray:
    """将单小时在线仿真接口的 6 个标量输入（除去 soc）编码为 32 维连续特征向量。"""
    h_oh = [1.0 if hour == k else 0.0 for k in range(24)]
    return np.asarray(
        h_oh
        + [
            float(price_now),
            float(roll_mean_24h),
            float(pred_mean_6h),
            float(pred_mean_24h),
            float(price_now - roll_mean_24h),
            float(price_now - pred_mean_24h),
            float(pred_mean_6h - price_now),
            float(pred_mean_6h - pred_mean_24h),
        ],
        dtype=float,
    )


@dataclass
class ContinuousValuePolicy:
    """连续状态后决策边际价值策略工件（支持在线 6 输入实时推理与持久化）。"""

    name: str
    socs: np.ndarray
    gamma: float
    w_ridge: float
    sim_ridge: object
    sim_hgb: list[object]

    def predict_six_input_marginal_values(
        self,
        hour: int,
        price_now: float,
        roll_mean_24h: float,
        pred_mean_6h: float,
        pred_mean_24h: float,
    ) -> np.ndarray:
        x_row = encode_six_input_features(
            hour=hour,
            price_now=price_now,
            roll_mean_24h=roll_mean_24h,
            pred_mean_6h=pred_mean_6h,
            pred_mean_24h=pred_mean_24h,
        ).reshape(1, -1)
        dW_r = np.asarray(self.sim_ridge.predict(x_row), dtype=float)[0]
        dW_h = np.asarray([float(m.predict(x_row)[0]) for m in self.sim_hgb], dtype=float)
        return self.w_ridge * dW_r + (1.0 - self.w_ridge) * dW_h

    def act_from_six_inputs(
        self,
        soc_mwh: float,
        hour: int,
        price_now: float,
        roll_mean_24h: float,
        pred_mean_6h: float,
        pred_mean_24h: float,
    ) -> int:
        dW_row = self.predict_six_input_marginal_values(
            hour=hour,
            price_now=price_now,
            roll_mean_24h=roll_mean_24h,
            pred_mean_6h=pred_mean_6h,
            pred_mean_24h=pred_mean_24h,
        )
        return act_from_marginal_values(
            soc_mwh=soc_mwh,
            price_now=price_now,
            dW_row=dW_row,
            socs=self.socs,
            gamma=self.gamma,
        )


@dataclass
class RLResult:
    """成员 3 模块标准输出契约。"""

    policies: dict[str, np.ndarray]
    recommended_algorithm: str
    report: dict
    continuous_policies: dict[str, ContinuousValuePolicy] = field(default_factory=dict)


def _hour_block(hour: int) -> int:
    if hour < 5:
        return 0
    if hour < 8:
        return 1
    if hour < 12:
        return 2
    if hour < 16:
        return 3
    if hour < 21:
        return 4
    return 5


def _reference_price(roll_mean_24h: float, pred_mean_24h: float) -> float:
    return REF_FORECAST_WEIGHT * pred_mean_24h + (1.0 - REF_FORECAST_WEIGHT) * roll_mean_24h


def encode_rl_state(
    soc_mwh: float,
    hour: int,
    price_now: float,
    roll_mean_24h: float,
    pred_mean_6h: float,
    pred_mean_24h: float,
) -> int:
    """将当前 SOC、时段块、当前电价相对未来 24h 预测均价的盈亏价差与短期趋势编码为离散状态 ID。"""
    step_mwh = BESS_CAPACITY_MWH / (N_SOC - 1)
    sb = min(N_SOC - 1, max(0, round(soc_mwh / step_mwh)))
    hb = _hour_block(hour)

    ref = _reference_price(roll_mean_24h, pred_mean_24h)
    breakeven = 0.055 * max(ref, 0.0) + BESS_DEGRADATION_EUR_MWH
    diff = price_now - ref

    if price_now <= 2.0 or diff <= -breakeven * BREAKEVEN_HI_MULT:
        pb = 0  # 负电价 / 深度谷价
    elif diff <= -breakeven * BREAKEVEN_LO_MULT:
        pb = 1  # 可盈利低价买入区
    elif diff < breakeven * BREAKEVEN_LO_MULT:
        pb = 2  # 死区（价差不足以覆盖效率与循环退化）
    elif diff < breakeven * BREAKEVEN_HI_MULT:
        pb = 3  # 可盈利高价卖出区
    else:
        pb = 4  # 尖峰电价

    delta_6h = pred_mean_6h - price_now
    if delta_6h < -SHORT_TREND_THRESHOLD_EUR:
        tr = 0  # 短期看跌
    elif delta_6h > SHORT_TREND_THRESHOLD_EUR:
        tr = 2  # 短期看涨
    else:
        tr = 1  # 短期平稳

    return (((sb * N_HOUR_BLOCK + hb) * N_PRICE_POS + pb) * N_TREND) + tr


def _step_with_potential_shaping(
    env: BatteryArbitrageEnv,
    action: int,
    roll_mean: np.ndarray,
    pred_m6: np.ndarray,
    pred_m24: np.ndarray,
) -> tuple[int, float]:
    """执行一步物理仿真并返回 (下一状态 ID, Ng-Harada-Russell 势能塑形训练奖励)。"""
    i = env.current_data_idx
    old_soc = env.soc
    ref_now = _reference_price(float(roll_mean[i]), float(pred_m24[i]))
    done, cash = env.step(action)
    if done:
        shaped = cash + RL_GAMMA * (BESS_INIT_SOC_MWH * ref_now) - (old_soc * ref_now)
        return TERMINAL_STATE, shaped
    j = env.current_data_idx
    ref_next = _reference_price(float(roll_mean[j]), float(pred_m24[j]))
    shaped = cash + RL_GAMMA * (env.soc * ref_next) - (old_soc * ref_now)
    next_state = encode_rl_state(
        soc_mwh=env.soc,
        hour=int(env.ds.hours[j]),
        price_now=float(env.ds.price_eur_mwh[j]),
        roll_mean_24h=float(roll_mean[j]),
        pred_mean_6h=float(pred_m6[j]),
        pred_mean_24h=float(pred_m24[j]),
    )
    return next_state, shaped


def _evaluate_tabular_policy(
    ds: GridDataset,
    episodes: list[np.ndarray],
    policy: np.ndarray,
    roll_mean: np.ndarray,
    pred_m6: np.ndarray,
    pred_m24: np.ndarray,
) -> dict:
    """使用严格一致的真实净现金流口径评估表格型 RL 策略。"""

    def _pol_fn(env: BatteryArbitrageEnv, idx: int) -> int:
        s = encode_rl_state(
            soc_mwh=env.soc,
            hour=int(ds.hours[idx]),
            price_now=float(ds.price_eur_mwh[idx]),
            roll_mean_24h=float(roll_mean[idx]),
            pred_mean_6h=float(pred_m6[idx]),
            pred_mean_24h=float(pred_m24[idx]),
        )
        return int(policy[s])

    return evaluate_rule_policy(ds, episodes, _pol_fn)


def _evaluate_marginal_value_policy(
    ds: GridDataset,
    episodes: list[np.ndarray],
    dW_all: np.ndarray,
    socs: np.ndarray,
    gamma: float,
) -> dict:
    """使用严格一致的真实净现金流口径评估连续状态后决策边际价值策略。"""

    def _pol_fn(env: BatteryArbitrageEnv, idx: int) -> int:
        return act_from_marginal_values(
            soc_mwh=env.soc,
            price_now=float(ds.price_eur_mwh[idx]),
            dW_row=dW_all[idx],
            socs=socs,
            gamma=gamma,
        )

    return evaluate_rule_policy(ds, episodes, _pol_fn)


def _extract_sample_trajectory(
    ds: GridDataset,
    sl: np.ndarray,
    policy_fn,
    pred_m24: np.ndarray,
) -> list[dict]:
    env = BatteryArbitrageEnv(ds, sl)
    traj = []
    while not env.done:
        i = env.current_data_idx
        soc_before = env.soc
        action = int(policy_fn(env, i))
        _, cash = env.step(action)
        traj.append(
            {
                "timestamp": ds.local_timestamps[i],
                "price_eur_mwh": round(float(ds.price_eur_mwh[i]), 2),
                "pred_mean_24h_eur_mwh": round(float(pred_m24[i]), 2),
                "action": ACTION_NAMES[action],
                "action_id": action,
                "soc_before_mwh": round(soc_before, 3),
                "soc_after_mwh": round(env.soc, 3),
                "step_cashflow_eur": round(cash, 2),
                "cum_profit_eur": round(env.profit_eur, 2),
            }
        )
    return traj


def _pick_eps_greedy(rgen: np.random.Generator, q: np.ndarray, state: int, eps: float) -> int:
    if rgen.random() < eps:
        return int(rgen.integers(3))
    best_a = np.flatnonzero(q[state] == q[state].max())
    return int(rgen.choice(best_a))


def _build_causal_market_features(
    ds: GridDataset,
    roll_mean: np.ndarray,
    roll_std: np.ndarray,
    pred_m6: np.ndarray,
    pred_m24: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """构造严格因果的连续市场状态特征（不含 load_forecast_mw）及 6 输入在线特征矩阵。"""
    n = ds.n_hours
    p = ds.price_eur_mwh
    p_min24 = np.array([float(np.min(p[max(0, i - 23) : i + 1])) for i in range(n)])
    p_max24 = np.array([float(np.max(p[max(0, i - 23) : i + 1])) for i in range(n)])
    p_q25_168 = np.array([float(np.percentile(p[max(0, i - 167) : i + 1], 25)) for i in range(n)])
    p_q75_168 = np.array([float(np.percentile(p[max(0, i - 167) : i + 1], 75)) for i in range(n)])
    p_mean168 = np.array([float(np.mean(p[max(0, i - 167) : i + 1])) for i in range(n)])

    rich_rows = []
    six_rows = []
    for i in range(n):
        h = int(ds.hours[i])
        wd = int(ds.weekdays[i])
        mo = int(ds.months[i])
        mph = mo * np.pi / 6.0
        h_oh = [1.0 if h == k else 0.0 for k in range(24)]
        wd_oh = [1.0 if wd == k else 0.0 for k in range(7)]
        lags = [float(p[max(0, i - k)]) for k in (1, 2, 3, 6, 12, 18, 22, 23, 24, 25, 48, 72, 167, 168)]
        pi = float(p[i])
        rm = float(roll_mean[i])
        pm6 = float(pred_m6[i])
        pm24 = float(pred_m24[i])
        w = float(ds.wind_mw[i])
        w1 = float(ds.wind_mw[max(0, i - 1)])
        w24 = float(ds.wind_mw[max(0, i - 24)])
        sol = float(ds.solar_mw[i])
        sol24 = float(ds.solar_mw[max(0, i - 24)])
        ld = float(ds.load_mw[i])
        ld1 = float(ds.load_mw[max(0, i - 1)])
        ld24 = float(ds.load_mw[max(0, i - 24)])
        spread24 = p_max24[i] - p_min24[i]

        six_rows.append(
            h_oh + [pi, rm, pm6, pm24, pi - rm, pi - pm24, pm6 - pi, pm6 - pm24]
        )
        rich_rows.append(
            h_oh
            + wd_oh
            + [
                float(np.sin(mph)),
                float(np.cos(mph)),
                pi,
                *lags,
                pi - lags[0],
                pi - lags[8],
                pi - lags[13],
                rm,
                float(roll_std[i]),
                p_min24[i],
                p_max24[i],
                spread24,
                (pi - p_min24[i]) / max(spread24, 1.0),
                p_mean168[i],
                p_q25_168[i],
                p_q75_168[i],
                pi - rm,
                pi - p_mean168[i],
                pm6,
                pm24,
                pi - pm24,
                pm6 - pi,
                pm6 - pm24,
                w,
                w - w1,
                w - w24,
                sol,
                sol - sol24,
                ld,
                ld - ld1,
                ld - ld24,
                float(ds.net_load_mw[i]),
                float(ds.renewable_ratio[i]),
            ]
        )
    return np.asarray(rich_rows, dtype=float), np.asarray(six_rows, dtype=float)


def _fit_marginal_blend(
    X_train: np.ndarray,
    dV_target: np.ndarray,
    ridge_alpha: float,
    hgb_max_iter: int,
    hgb_lr: float,
    hgb_min_leaf: int,
) -> tuple[object, list[object]]:
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))
    ridge.fit(X_train, dV_target)
    hgbs: list[object] = []
    for k in range(dV_target.shape[1]):
        m = HistGradientBoostingRegressor(
            max_iter=hgb_max_iter,
            learning_rate=hgb_lr,
            max_leaf_nodes=23,
            min_samples_leaf=hgb_min_leaf,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=SEED + k,
        )
        m.fit(X_train, dV_target[:, k])
        hgbs.append(m)
    return ridge, hgbs


def _predict_marginal_blend(
    X: np.ndarray,
    ridge: object,
    hgbs: list[object],
    w_ridge: float,
) -> np.ndarray:
    dW_r = np.asarray(ridge.predict(X), dtype=float)
    dW_h = np.column_stack([m.predict(X) for m in hgbs])
    return w_ridge * dW_r + (1.0 - w_ridge) * dW_h


def _train_post_decision_fvi(
    ds: GridDataset,
    X_rich: np.ndarray,
    X_six: np.ndarray,
    pred_m24: np.ndarray,
    tr_eps_full: list[np.ndarray],
    tr_eps_six: list[np.ndarray],
    va_eps: list[np.ndarray],
    n_grid: int = CONTINUOUS_N_GRID,
    n_iters: int = 10,
    gamma: float = FVI_GAMMA,
    w_ridge: float = FVI_RIDGE_WEIGHT,
) -> tuple[np.ndarray, ContinuousValuePolicy, list[dict]]:
    """训练后决策拟合值迭代（Post-Decision FVI）：纯 Bellman 迭代，验证集早停选代。"""
    socs = np.linspace(0.0, BESS_CAPACITY_MWH, n_grid)
    dsoc = float(socs[1] - socs[0])
    p = ds.price_eur_mwh

    gc = np.minimum(BESS_MAX_POWER_MW, (BESS_CAPACITY_MWH - socs) / BESS_ONE_WAY_EFF)
    soc_c = socs + gc * BESS_ONE_WAY_EFF
    gd = np.minimum(BESS_MAX_POWER_MW, socs * BESS_ONE_WAY_EFF)
    soc_d = socs - gd / BESS_ONE_WAY_EFF

    t_idx = np.concatenate([sl[:-1] for sl in tr_eps_full])
    tp1_idx = np.concatenate([sl[1:] for sl in tr_eps_full])
    X_t, X_tp1, p_tp1 = X_rich[t_idx], X_rich[tp1_idx], p[tp1_idx]
    dW_tp1 = np.tile(pred_m24[tp1_idx][:, None], (1, n_grid - 1))

    best_val = -float("inf")
    best_dW_all: np.ndarray | None = None
    best_iter = n_iters
    trace: list[dict] = []

    for it in range(1, n_iters + 1):
        W_tp1 = _integrate_marginal_values(dW_tp1, dsoc)
        vc = (-p_tp1[:, None] - BESS_DEGRADATION_EUR_MWH) * gc[None, :] + gamma * _interp_batch_W(
            W_tp1, soc_c, dsoc
        )
        vi = gamma * W_tp1
        vd = (p_tp1[:, None] - BESS_DEGRADATION_EUR_MWH) * gd[None, :] + gamma * _interp_batch_W(
            W_tp1, soc_d, dsoc
        )
        V_tp1 = np.maximum(np.maximum(vc, vi), vd)
        dV_target = (V_tp1[:, 1:] - V_tp1[:, :-1]) / dsoc

        ridge, hgbs = _fit_marginal_blend(
            X_t, dV_target, ridge_alpha=500.0, hgb_max_iter=80, hgb_lr=0.06, hgb_min_leaf=50
        )
        dW_new_tp1 = _predict_marginal_blend(X_tp1, ridge, hgbs, w_ridge)
        dW_tp1 = 0.7 * dW_new_tp1 + 0.3 * dW_tp1

        if it in (4, 6, 8, n_iters):
            dW_all = _predict_marginal_blend(X_rich, ridge, hgbs, w_ridge)
            vp = _evaluate_marginal_value_policy(ds, va_eps, dW_all, socs, gamma)["net_profit_eur"]
            trace.append({"iteration": it, "val_net_profit_eur": vp})
            if vp > best_val:
                best_val = vp
                best_dW_all = dW_all.copy()
                best_iter = it

    assert best_dW_all is not None

    # 同步训练 6 输入在线仿真版 FVI（保证 POST /api/dispatch/simulate 6 表单字段实时决策）
    t6_idx = np.concatenate([sl[:-1] for sl in tr_eps_six])
    tp1_6_idx = np.concatenate([sl[1:] for sl in tr_eps_six])
    X6_t, X6_tp1, p6_tp1 = X_six[t6_idx], X_six[tp1_6_idx], p[tp1_6_idx]
    dW6_tp1 = np.tile(pred_m24[tp1_6_idx][:, None], (1, n_grid - 1))
    sim_ridge: object = None
    sim_hgbs: list[object] = []
    for _ in range(best_iter):
        W6_tp1 = _integrate_marginal_values(dW6_tp1, dsoc)
        vc = (-p6_tp1[:, None] - BESS_DEGRADATION_EUR_MWH) * gc[None, :] + gamma * _interp_batch_W(
            W6_tp1, soc_c, dsoc
        )
        vi = gamma * W6_tp1
        vd = (p6_tp1[:, None] - BESS_DEGRADATION_EUR_MWH) * gd[None, :] + gamma * _interp_batch_W(
            W6_tp1, soc_d, dsoc
        )
        V6_tp1 = np.maximum(np.maximum(vc, vi), vd)
        dV6_target = (V6_tp1[:, 1:] - V6_tp1[:, :-1]) / dsoc
        sim_ridge, sim_hgbs = _fit_marginal_blend(
            X6_t, dV6_target, ridge_alpha=300.0, hgb_max_iter=80, hgb_lr=0.06, hgb_min_leaf=50
        )
        dW6_tp1 = 0.7 * _predict_marginal_blend(X6_tp1, sim_ridge, sim_hgbs, w_ridge) + 0.3 * dW6_tp1

    policy_artifact = ContinuousValuePolicy(
        name="拟合值迭代 (FVI)",
        socs=socs,
        gamma=gamma,
        w_ridge=w_ridge,
        sim_ridge=sim_ridge,
        sim_hgb=sim_hgbs,
    )
    return best_dW_all, policy_artifact, trace


def _compute_training_dp_marginal_targets(
    ds: GridDataset,
    episodes: list[np.ndarray],
    socs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """仅在历史训练周内求解精确逆向 DP，提取各时刻各 SOC 区间的后决策边际价值标签。"""
    dsoc = float(socs[1] - socs[0])
    gc = np.minimum(BESS_MAX_POWER_MW, (BESS_CAPACITY_MWH - socs) / BESS_ONE_WAY_EFF)
    soc_c = socs + gc * BESS_ONE_WAY_EFF
    gd = np.minimum(BESS_MAX_POWER_MW, socs * BESS_ONE_WAY_EFF)
    soc_d = socs - gd / BESS_ONE_WAY_EFF

    idx_list: list[np.ndarray] = []
    dV_list: list[np.ndarray] = []
    for sl in episodes:
        t_len = len(sl)
        prices = ds.price_eur_mwh[sl]
        V = (socs - BESS_INIT_SOC_MWH) * float(np.mean(prices))
        dV_ep = np.zeros((t_len, len(socs) - 1), dtype=float)
        for t in range(t_len - 1, -1, -1):
            dV_ep[t] = (V[1:] - V[:-1]) / dsoc
            pt = float(prices[t])
            vc = -gc * pt - BESS_DEGRADATION_EUR_MWH * gc + np.interp(soc_c, socs, V)
            vd = gd * pt - BESS_DEGRADATION_EUR_MWH * gd + np.interp(soc_d, socs, V)
            V = np.maximum(np.maximum(vc, V), vd)
        idx_list.append(sl)
        dV_list.append(dV_ep)
    return np.concatenate(idx_list), np.vstack(dV_list)


def _train_dual_dp_value_approx(
    ds: GridDataset,
    X_rich: np.ndarray,
    X_six: np.ndarray,
    tr_eps_full: list[np.ndarray],
    tr_eps_six: list[np.ndarray],
    n_grid: int = CONTINUOUS_N_GRID,
    w_ridge: float = DUAL_DP_RIDGE_WEIGHT,
) -> tuple[np.ndarray, ContinuousValuePolicy]:
    """训练 Dual-DP 边际价值近似：仅用 2015–2018 历史训练周构造边际价值，零验证/测试泄漏。"""
    socs = np.linspace(0.0, BESS_CAPACITY_MWH, n_grid)
    idx_tr, dV_tr = _compute_training_dp_marginal_targets(ds, tr_eps_full, socs)
    ridge, hgbs = _fit_marginal_blend(
        X_rich[idx_tr], dV_tr, ridge_alpha=500.0, hgb_max_iter=150, hgb_lr=0.05, hgb_min_leaf=40
    )
    dW_all = _predict_marginal_blend(X_rich, ridge, hgbs, w_ridge)

    # 同步训练 6 输入在线仿真版 Dual-DP（保证在线 6 表单字段实时决策）
    idx_tr6, dV_tr6 = _compute_training_dp_marginal_targets(ds, tr_eps_six, socs)
    sim_ridge, sim_hgbs = _fit_marginal_blend(
        X_six[idx_tr6], dV_tr6, ridge_alpha=300.0, hgb_max_iter=150, hgb_lr=0.05, hgb_min_leaf=40
    )
    policy_artifact = ContinuousValuePolicy(
        name="Dual-DP 价值近似",
        socs=socs,
        gamma=1.0,
        w_ridge=w_ridge,
        sim_ridge=sim_ridge,
        sim_hgb=sim_hgbs,
    )
    return dW_all, policy_artifact


def train_rl_arbitrage(
    ds: GridDataset,
    pred_mean_6h: np.ndarray,
    pred_mean_24h: np.ndarray,
) -> RLResult:
    """训练表格型 RL（VI / SARSA / Q-learning）与连续状态 RL（FVI / Dual-DP），并与基线及 LP Oracle 对比。"""
    roll_mean, roll_std = rolling_price_stats(ds.price_eur_mwh)
    tr_eps_all = make_weekly_episodes(ds, int(ds.years.min()), TRAIN_END_YEAR)
    tr_eps = make_weekly_episodes(ds, 2016, TRAIN_END_YEAR)
    va_eps = make_weekly_episodes(ds, VAL_YEAR, VAL_YEAR)
    te_eps = make_weekly_episodes(ds, TEST_YEAR, TEST_YEAR)

    # 1. 经验价值迭代（Empirical Value Iteration，4 轮退火探索采样 + Bellman 最优性迭代）
    rng = np.random.default_rng(SEED)
    trans: dict[tuple[int, int], Counter] = defaultdict(Counter)
    rews: dict[tuple[int, int], float] = defaultdict(float)
    cnts: Counter = Counter()
    vi_pol: np.ndarray | None = None

    for _rnd, (er, passes) in enumerate(((1.0, 25), (0.30, 15), (0.15, 15), (0.06, 15))):
        for _ in range(passes):
            for sl in tr_eps:
                env = BatteryArbitrageEnv(ds, sl)
                i0 = env.current_data_idx
                s = encode_rl_state(
                    env.soc,
                    int(ds.hours[i0]),
                    float(ds.price_eur_mwh[i0]),
                    float(roll_mean[i0]),
                    float(pred_mean_6h[i0]),
                    float(pred_mean_24h[i0]),
                )
                while s != TERMINAL_STATE:
                    a = int(rng.integers(3)) if (vi_pol is None or rng.random() < er) else int(vi_pol[s])
                    ns, r = _step_with_potential_shaping(env, a, roll_mean, pred_mean_6h, pred_mean_24h)
                    trans[(s, a)][ns] += 1
                    rews[(s, a)] += r
                    cnts[(s, a)] += 1
                    s = ns
        r_mat = np.full((N_STATES + 1, 3), -np.inf)
        probs = np.zeros((N_STATES + 1, 3, N_STATES + 1))
        r_mat[:, 1] = 0.0
        for (s, a), c in cnts.items():
            if c < 5:
                continue
            r_mat[s, a] = rews[(s, a)] / c
            for ns, amt in trans[(s, a)].items():
                probs[s, a, ns] = amt / c
        v = np.zeros(N_STATES + 1)
        for _ in range(800):
            nv = (r_mat + RL_GAMMA * (probs @ v)).max(axis=1)
            if float(np.max(np.abs(nv - v))) < 1e-5:
                v = nv
                break
            v = nv
        vi_pol = (r_mat + RL_GAMMA * (probs @ v)).argmax(axis=1)

    assert vi_pol is not None

    # 2. Expected SARSA & 3. Q-learning（仅在 2019 验证集早停选优，2020 测试集全程不可见）
    def _train_td(algo: str, runs: int = 7000) -> tuple[np.ndarray, list[dict]]:
        best: tuple[float, np.ndarray] | None = None
        best_trace: list[dict] = []
        for seed_off in range(3):
            rgen = np.random.default_rng(SEED + 101 * seed_off)
            q = np.zeros((N_STATES + 1, 3))
            vis = np.zeros_like(q)
            trace: list[dict] = []
            for run in range(1, runs + 1):
                sl = tr_eps[int(rgen.integers(len(tr_eps)))]
                env = BatteryArbitrageEnv(ds, sl)
                eps = max(0.02, 0.45 * (0.04 ** (run / runs)))
                i0 = env.current_data_idx
                s = encode_rl_state(
                    env.soc,
                    int(ds.hours[i0]),
                    float(ds.price_eur_mwh[i0]),
                    float(roll_mean[i0]),
                    float(pred_mean_6h[i0]),
                    float(pred_mean_24h[i0]),
                )
                a = _pick_eps_greedy(rgen, q, s, eps)
                while s != TERMINAL_STATE:
                    ns, r = _step_with_potential_shaping(env, a, roll_mean, pred_mean_6h, pred_mean_24h)
                    vis[s, a] += 1.0
                    alpha = 0.25 / (1.0 + vis[s, a] / 150.0) ** 0.55
                    if ns == TERMINAL_STATE:
                        na, fut = 0, 0.0
                    else:
                        na = _pick_eps_greedy(rgen, q, ns, eps)
                        if algo == "SARSA":
                            pr = np.full(3, eps / 3.0)
                            ba = np.flatnonzero(q[ns] == q[ns].max())
                            pr[ba] += (1.0 - eps) / len(ba)
                            fut = float(np.dot(pr, q[ns]))
                        else:
                            fut = float(q[ns].max())
                    q[s, a] += alpha * (r + RL_GAMMA * fut - q[s, a])
                    s, a = ns, na

                if run % 350 == 0 or run == runs:
                    cand = q.argmax(axis=1)
                    vp = _evaluate_tabular_policy(ds, va_eps, cand, roll_mean, pred_mean_6h, pred_mean_24h)[
                        "net_profit_eur"
                    ]
                    trace.append({"episodes": run, "val_net_profit_eur": vp})
                    if best is None or vp > best[0]:
                        best = (vp, cand.copy())
                        best_trace = trace.copy()
        assert best is not None
        return best[1], best_trace

    sarsa_pol, sarsa_trace = _train_td("SARSA", runs=7000)
    q_pol, q_trace = _train_td("Q-learning", runs=7000)

    # 4. 连续状态价值逼近 RL（Post-Decision FVI + Dual-DP 边际价值近似）
    X_rich, X_six = _build_causal_market_features(ds, roll_mean, roll_std, pred_mean_6h, pred_mean_24h)
    with threadpool_limits(limits=2):
        fvi_dW, fvi_policy, fvi_trace = _train_post_decision_fvi(
            ds, X_rich, X_six, pred_mean_24h, tr_eps_all, tr_eps, va_eps
        )
        dual_dp_dW, dual_dp_policy = _train_dual_dp_value_approx(
            ds, X_rich, X_six, tr_eps_all, tr_eps
        )

    # 求解 LP Oracle 事后全知理论上限
    val_oracle = solve_lp_oracle(ds, va_eps)
    test_oracle = solve_lp_oracle(ds, te_eps)

    rule_thresh = make_rolling_threshold_rule(roll_mean, roll_std)
    named_baselines = [
        ("无储能静置", rule_idle),
        ("均值阈值规则", rule_thresh),
        ("固定定时充放", rule_fixed_tou),
    ]
    tabular_pol_map = {
        "价值迭代 (VI)": vi_pol,
        "SARSA": sarsa_pol,
        "Q-learning": q_pol,
    }
    continuous_eval_map = {
        "拟合值迭代 (FVI)": (fvi_dW, fvi_policy),
        "Dual-DP 价值近似": (dual_dp_dW, dual_dp_policy),
    }

    strategies = []
    for name, fn in named_baselines:
        vm = evaluate_rule_policy(ds, va_eps, fn)
        tm = evaluate_rule_policy(ds, te_eps, fn)
        vm["oracle_capture_ratio"] = round(vm["net_profit_eur"] / max(val_oracle, 1e-6), 4)
        tm["oracle_capture_ratio"] = round(tm["net_profit_eur"] / max(test_oracle, 1e-6), 4)
        strategies.append({"strategy": name, "category": "baseline", "val": vm, "test": tm})

    best_rl_name = ""
    best_rl_val = -float("inf")
    policy_fns = {}

    for name, pol in tabular_pol_map.items():
        vm = _evaluate_tabular_policy(ds, va_eps, pol, roll_mean, pred_mean_6h, pred_mean_24h)
        tm = _evaluate_tabular_policy(ds, te_eps, pol, roll_mean, pred_mean_6h, pred_mean_24h)
        vm["oracle_capture_ratio"] = round(vm["net_profit_eur"] / max(val_oracle, 1e-6), 4)
        tm["oracle_capture_ratio"] = round(tm["net_profit_eur"] / max(test_oracle, 1e-6), 4)
        strategies.append({"strategy": name, "category": "rl", "val": vm, "test": tm})
        policy_fns[name] = lambda env, idx, _pol=pol: int(
            _pol[
                encode_rl_state(
                    soc_mwh=env.soc,
                    hour=int(ds.hours[idx]),
                    price_now=float(ds.price_eur_mwh[idx]),
                    roll_mean_24h=float(roll_mean[idx]),
                    pred_mean_6h=float(pred_mean_6h[idx]),
                    pred_mean_24h=float(pred_mean_24h[idx]),
                )
            ]
        )
        if vm["net_profit_eur"] > best_rl_val:
            best_rl_val = vm["net_profit_eur"]
            best_rl_name = name

    continuous_pol_map: dict[str, ContinuousValuePolicy] = {}
    for name, (dW_all, artifact) in continuous_eval_map.items():
        vm = _evaluate_marginal_value_policy(ds, va_eps, dW_all, artifact.socs, artifact.gamma)
        tm = _evaluate_marginal_value_policy(ds, te_eps, dW_all, artifact.socs, artifact.gamma)
        vm["oracle_capture_ratio"] = round(vm["net_profit_eur"] / max(val_oracle, 1e-6), 4)
        tm["oracle_capture_ratio"] = round(tm["net_profit_eur"] / max(test_oracle, 1e-6), 4)
        strategies.append({"strategy": name, "category": "rl", "val": vm, "test": tm})
        continuous_pol_map[name] = artifact
        policy_fns[name] = lambda env, idx, _dW=dW_all, _art=artifact: act_from_marginal_values(
            soc_mwh=env.soc,
            price_now=float(ds.price_eur_mwh[idx]),
            dW_row=_dW[idx],
            socs=_art.socs,
            gamma=_art.gamma,
        )
        if vm["net_profit_eur"] > best_rl_val:
            best_rl_val = vm["net_profit_eur"]
            best_rl_name = name

    tou_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == "固定定时充放")
    th_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == "均值阈值规则")
    rec_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == best_rl_name)

    # 抽取测试集价差最具代表性的一周用于前端 168h 电价-SOC 联动轨迹展示
    best_week_idx = int(np.argmax([float(np.ptp(ds.price_eur_mwh[sl])) for sl in te_eps]))
    sample_traj = _extract_sample_trajectory(
        ds, te_eps[best_week_idx], policy_fns[best_rl_name], pred_mean_24h
    )

    report = {
        "is_mock": False,
        "bess_specs": {
            "capacity_mwh": BESS_CAPACITY_MWH,
            "max_power_mw": BESS_MAX_POWER_MW,
            "one_way_efficiency": BESS_ONE_WAY_EFF,
            "round_trip_efficiency": round(BESS_ONE_WAY_EFF**2, 4),
            "degradation_eur_mwh": BESS_DEGRADATION_EUR_MWH,
            "episode_hours": EPISODE_HOURS,
            "n_states": N_STATES,
            "continuous_feature_dim": int(X_rich.shape[1]),
            "continuous_soc_grid_points": CONTINUOUS_N_GRID,
            "actions": list(ACTION_NAMES),
        },
        "episode_counts": {
            "train_2015_2018_weeks": len(tr_eps_all),
            "train_2016_2018_weeks": len(tr_eps),
            "val_2019_weeks": len(va_eps),
            "test_2020_weeks": len(te_eps),
        },
        "lp_oracle_upper_bound": {
            "val_net_profit_eur": round(val_oracle, 2),
            "test_net_profit_eur": round(test_oracle, 2),
        },
        "recommended_algorithm": best_rl_name,
        "recommended_gain_vs_fixed_tou_pct": round((rec_test - tou_test) / max(tou_test, 1e-6) * 100.0, 2),
        "recommended_gain_vs_threshold_pct": round((rec_test - th_test) / max(th_test, 1e-6) * 100.0, 2),
        "strategies": strategies,
        "td_learning_curves": {
            "SARSA": sarsa_trace,
            "Q-learning": q_trace,
        },
        "fvi_learning_curve": fvi_trace,
        "sample_week_trajectory": sample_traj,
    }

    return RLResult(
        policies=tabular_pol_map,
        recommended_algorithm=best_rl_name,
        report=report,
        continuous_policies=continuous_pol_map,
    )
