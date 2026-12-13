"""成员 3：强化学习 —— 微电网 2 MWh / 0.5 MW 储能电站跨时段套利控制 MDP。

核心设计：
1. 状态空间（450 维紧凑离散状态）：
   - 物理对齐 5 档 SOC（0.0 / 0.5 / 1.0 / 1.5 / 2.0 MWh，匹配 0.5 MW 充放电步长）
   - 6 段日内双峰双谷时段（深夜 0-4、早爬坡 5-7、早高峰 8-11、午间光伏谷 12-15、晚高峰 16-20、晚低谷 21-23）
   - 5 档电价相对未来 24h 预测均价盈亏价差（自动计入 90.25% 往返效率与循环退化成本）
   - 3 档短期 6h 价格趋势（下跌 / 平稳 / 上涨，来自成员 2 严格因果多步预测）
2. 训练阶段采用 Ng-Harada-Russell 势能塑形奖励消除跨 12h 套利信用分配延迟；
   回测评估严格使用 `BatteryArbitrageEnv.profit_eur` 真实净现金流 + 期末余额结算。
3. 完整实现并对比：经验价值迭代（VI）、Expected SARSA、Q-learning、三大规则基线与 LP Oracle 理论上限。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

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
    VAL_YEAR,
)
from microgrid.data.opsd_loader import GridDataset

# MDP 离散状态空间：SOC(5) x 时段块(6) x 盈亏价差档位(5) x 6h 趋势(3) = 450 状态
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


@dataclass
class RLResult:
    """成员 3 模块标准输出契约。"""

    policies: dict[str, np.ndarray]
    recommended_algorithm: str
    report: dict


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


def _extract_sample_trajectory(
    ds: GridDataset,
    sl: np.ndarray,
    policy: np.ndarray,
    roll_mean: np.ndarray,
    pred_m6: np.ndarray,
    pred_m24: np.ndarray,
) -> list[dict]:
    env = BatteryArbitrageEnv(ds, sl)
    traj = []
    while not env.done:
        i = env.current_data_idx
        soc_before = env.soc
        s = encode_rl_state(
            soc_mwh=soc_before,
            hour=int(ds.hours[i]),
            price_now=float(ds.price_eur_mwh[i]),
            roll_mean_24h=float(roll_mean[i]),
            pred_mean_6h=float(pred_m6[i]),
            pred_mean_24h=float(pred_m24[i]),
        )
        action = int(policy[s])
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


def train_rl_arbitrage(
    ds: GridDataset,
    pred_mean_6h: np.ndarray,
    pred_mean_24h: np.ndarray,
) -> RLResult:
    """训练经验价值迭代（VI）、Expected SARSA 与 Q-learning，并与规则基线及 LP Oracle 对比。"""
    roll_mean, roll_std = rolling_price_stats(ds.price_eur_mwh)
    tr_eps = make_weekly_episodes(ds, 2016, 2018)
    va_eps = make_weekly_episodes(ds, VAL_YEAR, VAL_YEAR)
    te_eps = make_weekly_episodes(ds, TEST_YEAR, TEST_YEAR)

    # 1. 经验价值迭代（Empirical Value Iteration，4 轮退火探索采样 + Bellman 最优性迭代）
    rng = np.random.default_rng(SEED)
    trans: dict[tuple[int, int], Counter] = defaultdict(Counter)
    rews: dict[tuple[int, int], float] = defaultdict(float)
    cnts: Counter = Counter()
    vi_pol: np.ndarray | None = None

    for rnd, (er, passes) in enumerate(((1.0, 25), (0.30, 15), (0.15, 15), (0.06, 15))):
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

    # 求解 LP Oracle 事后全知理论上限
    val_oracle = solve_lp_oracle(ds, va_eps)
    test_oracle = solve_lp_oracle(ds, te_eps)

    rule_thresh = make_rolling_threshold_rule(roll_mean, roll_std)
    named_baselines = [
        ("无储能静置", rule_idle),
        ("均值阈值规则", rule_thresh),
        ("固定定时充放", rule_fixed_tou),
    ]
    rl_pol_map = {
        "价值迭代 (VI)": vi_pol,
        "SARSA": sarsa_pol,
        "Q-learning": q_pol,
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
    for name, pol in rl_pol_map.items():
        vm = _evaluate_tabular_policy(ds, va_eps, pol, roll_mean, pred_mean_6h, pred_mean_24h)
        tm = _evaluate_tabular_policy(ds, te_eps, pol, roll_mean, pred_mean_6h, pred_mean_24h)
        vm["oracle_capture_ratio"] = round(vm["net_profit_eur"] / max(val_oracle, 1e-6), 4)
        tm["oracle_capture_ratio"] = round(tm["net_profit_eur"] / max(test_oracle, 1e-6), 4)
        strategies.append({"strategy": name, "category": "rl", "val": vm, "test": tm})
        if vm["net_profit_eur"] > best_rl_val:
            best_rl_val = vm["net_profit_eur"]
            best_rl_name = name

    tou_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == "固定定时充放")
    th_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == "均值阈值规则")
    rec_test = next(r["test"]["net_profit_eur"] for r in strategies if r["strategy"] == best_rl_name)

    # 抽取测试集价差最具代表性的一周用于前端 168h 电价-SOC 联动轨迹展示
    best_week_idx = int(np.argmax([float(np.ptp(ds.price_eur_mwh[sl])) for sl in te_eps]))
    sample_traj = _extract_sample_trajectory(
        ds, te_eps[best_week_idx], rl_pol_map[best_rl_name], roll_mean, pred_mean_6h, pred_mean_24h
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
            "actions": list(ACTION_NAMES),
        },
        "episode_counts": {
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
        "sample_week_trajectory": sample_traj,
    }

    return RLResult(
        policies=rl_pol_map,
        recommended_algorithm=best_rl_name,
        report=report,
    )
