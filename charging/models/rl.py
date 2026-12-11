"""Stage 3 (Reinforcement Learning): Tabular Value Iteration, SARSA, and Q-learning.

Owner: 成员 3（强化学习 + 调度回测引擎）

目标产物契约：
- 模型文件：artifacts/models/dispatch.joblib
    {"FIFO": 0, "EDF": 1, "LLF": 2, "价值迭代": ndarray, "SARSA": ndarray, "Q-learning": ndarray}
- 报告文件：artifacts/reports/dispatch.json
    包含 strategies（各策略 total + 37 周 episodes）、validation、recommended、td（验证曲线）、
    vi_residuals、vi_state_actions、oracle_kwh、counts 等字段。
"""

GAMMA = 0.99


def empirical_value_iteration(train, seed, rounds=3, sweeps=20):
    """Estimate empirical transition probabilities & rewards on 2019 episodes and run Value Iteration.

    TODO (成员 3):
    - 仅在 2019 训练窗口采样转移概率与期望步回报，执行 Bellman 最优备份至收敛；
    - 返回 `(policy_array, residual_history, visited_state_actions)`。
    """
    raise NotImplementedError("TODO (成员 3): 实现经验价值迭代 empirical_value_iteration。")


def train_td(train, validation, algorithm, seed, runs):
    """Train tabular SARSA or Q-learning across 3 random seeds, selecting best policy on 2020 validation.

    TODO (成员 3):
    - 支持 `algorithm in ("SARSA", "Q-learning")`；
    - 每个种子运行 `runs` 回合，每 25 回合在 2020 验证集评估一次回报曲线；
    - 返回 `(best_policy_array, {"traces": ..., "selected_seed": ..., "selected_episode": ..., "runs": ...})`。
    """
    raise NotImplementedError("TODO (成员 3): 实现时序差分训练 train_td (SARSA / Q-learning)。")
