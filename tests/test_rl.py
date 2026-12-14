"""成员 3 强化学习与 LP Oracle 单元测试（含状态编码边界、物理上限与端到端收益验收）。"""

from __future__ import annotations

import numpy as np

from microgrid.backtest.bess_env import (
    evaluate_rule_policy,
    make_weekly_episodes,
    rule_fixed_tou,
)
from microgrid.backtest.oracle import solve_lp_oracle
from microgrid.config import REPORTS, TEST_YEAR
from microgrid.data.opsd_loader import load_opsd_dk1
from microgrid.models.rl_arbitrage import (
    N_STATES,
    act_from_marginal_values,
    encode_rl_state,
)


def test_encode_rl_state_in_valid_range_and_distinguishes_regimes() -> None:
    seen = set()
    for soc in (0.0, 0.5, 1.0, 1.5, 2.0):
        for hour in (2, 6, 10, 14, 19, 22):
            for price in (-10.0, 24.0, 28.0, 32.0, 70.0):
                for delta in (-5.0, 0.0, 5.0):
                    sid = encode_rl_state(
                        soc_mwh=soc,
                        hour=hour,
                        price_now=price,
                        roll_mean_24h=28.0,
                        pred_mean_6h=price + delta,
                        pred_mean_24h=28.0,
                    )
                    assert 0 <= sid < N_STATES
                    seen.add(sid)
    assert len(seen) == N_STATES


def test_lp_oracle_zero_on_flat_price_and_positive_on_spread() -> None:
    ds = load_opsd_dk1()
    sample_ep = make_weekly_episodes(ds, TEST_YEAR, TEST_YEAR)[:2]
    oracle_real = solve_lp_oracle(ds, sample_ep)
    tou_real = evaluate_rule_policy(ds, sample_ep, rule_fixed_tou)["net_profit_eur"]
    assert oracle_real >= tou_real > 0.0

    # 恒定电价下考虑退化成本，LP Oracle 理论最优净收益必须为 0
    flat_ds = ds
    orig_price = flat_ds.price_eur_mwh.copy()
    try:
        flat_ds.price_eur_mwh = np.full_like(orig_price, 30.0)
        assert abs(solve_lp_oracle(flat_ds, sample_ep[:1])) < 1e-6
    finally:
        flat_ds.price_eur_mwh = orig_price


def test_marginal_value_decision_respects_physics_and_boundaries() -> None:
    socs = np.linspace(0.0, 2.0, 5)
    dW = np.full(4, 30.0)
    # 负电价远低于边际储能价值 -> 充电
    assert act_from_marginal_values(1.0, -5.0, dW, socs, gamma=1.0) == 0
    # 尖峰电价远高于边际储能价值 -> 放电
    assert act_from_marginal_values(1.0, 60.0, dW, socs, gamma=1.0) == 2
    # 死区平价（无法覆盖 90.25% 效率与退化）-> 静置
    assert act_from_marginal_values(1.0, 30.0, dW, socs, gamma=1.0) == 1
    # 满电时即使负电价也不再输出无效充电；空电时即使尖峰电价也不输出无效放电
    assert act_from_marginal_values(2.0, -5.0, dW, socs, gamma=1.0) == 1
    assert act_from_marginal_values(0.0, 60.0, dW, socs, gamma=1.0) == 1


def test_dispatch_report_if_generated_beats_all_baselines() -> None:
    import json

    report_path = REPORTS / "dispatch.json"
    if not report_path.exists():
        return
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["is_mock"] is False
    by_name = {row["strategy"]: row for row in rep["strategies"]}
    tou_test = by_name["固定定时充放"]["test"]["net_profit_eur"]
    th_test = by_name["均值阈值规则"]["test"]["net_profit_eur"]
    oracle_test = rep["lp_oracle_upper_bound"]["test_net_profit_eur"]

    tabular_algos = ("价值迭代 (VI)", "SARSA", "Q-learning")
    continuous_algos = ("拟合值迭代 (FVI)", "Dual-DP 价值近似")

    for algo in (*tabular_algos, *continuous_algos):
        prof = by_name[algo]["test"]["net_profit_eur"]
        assert prof > tou_test * 1.35, f"{algo} 未大幅超越固定定时充放"
        assert prof > th_test * 1.65, f"{algo} 未大幅超越均值阈值规则"
        assert prof < oracle_test

    best_tabular = max(by_name[a]["test"]["net_profit_eur"] for a in tabular_algos)
    for algo in continuous_algos:
        assert by_name[algo]["test"]["net_profit_eur"] > best_tabular
        assert by_name[algo]["test"]["oracle_capture_ratio"] >= 0.65
