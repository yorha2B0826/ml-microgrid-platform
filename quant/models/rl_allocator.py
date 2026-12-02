"""Stage 3 (Reinforcement Learning): 27-State Drawdown Risk-Control MDP + Q-Learning / SARSA.

Owner: Member 3 (强化学习 + 回测引擎)

Translates the classic CliffWalking RL problem (course Chapter 5.3 / Assignment 8) into
quantitative portfolio risk management ("Drawdown Cliff"):
- State s_t = (regime_t in {0,1,2}, signal_bin_t in {0,1,2}, drawdown_bin_t in {0,1,2}) -> 27 states
- Action a_t in {0.0, 0.3, 0.7, 1.0} (target portfolio gross exposure executed at T+1)
- Reward r_t = w_t * R_{t+1}^{port} - c * |w_t - w_{t-1}| - lambda * max(0, DD_{t+1} - DD_t)
- Compares Off-Policy Q-Learning (return-seeking) vs. On-Policy SARSA (drawdown-averse).
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

RLAlgorithm = Literal["q_learning", "sarsa"]

REGIME_NAMES = ("低波慢牛", "高波震荡", "恐慌下跌")
SIGNAL_NAMES = ("弱信号", "中信号", "强信号")
DD_NAMES = ("安全(<3%)", "警戒(3~8%)", "危险(>8%)")


def encode_state(regime_id: int, signal_bin: int, dd_bin: int) -> int:
    """Map (regime, signal_bin, dd_bin) in {0,1,2}^3 to integer state ID in [0, 26]."""
    r = int(np.clip(regime_id, 0, 2))
    s = int(np.clip(signal_bin, 0, 2))
    d = int(np.clip(dd_bin, 0, 2))
    return r * 9 + s * 3 + d


def decode_state(state_id: int) -> tuple[int, int, int]:
    """Invert `encode_state` back to (regime_id, signal_bin, dd_bin)."""
    r = state_id // 9
    rem = state_id % 9
    s = rem // 3
    d = rem % 3
    return r, s, d


def state_label(state_id: int) -> str:
    """Human-readable label for Q-Table heatmap visualization."""
    r, s, d = decode_state(state_id)
    return f"{REGIME_NAMES[r]} | {SIGNAL_NAMES[s]} | {DD_NAMES[d]}"


def discretize_drawdown(drawdown: float, thresholds: tuple[float, float] = (0.03, 0.08)) -> int:
    """Discretize positive drawdown magnitude (e.g., 0.05 = 5% DD) into {0, 1, 2}."""
    if drawdown < thresholds[0]:
        return 0
    if drawdown < thresholds[1]:
        return 1
    return 2


@dataclass
class PortfolioRiskEnv:
    """Finite-horizon MDP environment over a sequence of daily supervised portfolio returns."""

    portfolio_returns: np.ndarray
    regime_ids: np.ndarray
    signal_bins: np.ndarray
    actions: tuple[float, ...] = (0.0, 0.3, 0.7, 1.0)
    cost_bps: float = 15.0
    drawdown_penalty: float = 2.0
    dd_thresholds: tuple[float, float] = (0.03, 0.08)

    def __post_init__(self) -> None:
        self.n_steps = len(self.portfolio_returns)
        if not (len(self.regime_ids) == len(self.signal_bins) == self.n_steps):
            raise ValueError("portfolio_returns, regime_ids, and signal_bins must match in length.")
        self.t = 0
        self.nav = 1.0
        self.peak_nav = 1.0
        self.prev_dd = 0.0
        self.prev_weight = 0.0

    def reset(self) -> int:
        self.t = 0
        self.nav = 1.0
        self.peak_nav = 1.0
        self.prev_dd = 0.0
        self.prev_weight = 0.0
        return self._current_state()

    def _current_state(self) -> int:
        idx = min(self.t, self.n_steps - 1)
        dd_bin = discretize_drawdown(self.prev_dd, self.dd_thresholds)
        return encode_state(int(self.regime_ids[idx]), int(self.signal_bins[idx]), dd_bin)

    def step(self, action_idx: int) -> tuple[int, float, bool, dict[str, float]]:
        """Execute target gross exposure `w_t` on day t and observe T+1 net return & drawdown."""
        weight = float(self.actions[action_idx])
        turnover = abs(weight - self.prev_weight)
        cost = turnover * (self.cost_bps / 10000.0)

        port_ret = float(self.portfolio_returns[self.t])
        net_ret = weight * port_ret - cost

        self.nav *= max(1e-6, 1.0 + net_ret)
        self.peak_nav = max(self.peak_nav, self.nav)
        curr_dd = max(0.0, 1.0 - self.nav / self.peak_nav)
        delta_dd = max(0.0, curr_dd - self.prev_dd)

        reward = net_ret - self.drawdown_penalty * delta_dd

        self.prev_weight = weight
        self.prev_dd = curr_dd
        self.t += 1
        done = self.t >= self.n_steps
        next_state = self._current_state()
        return next_state, float(reward), done, {
            "net_ret": net_ret,
            "nav": self.nav,
            "drawdown": curr_dd,
            "weight": weight,
            "turnover": turnover,
        }


class TabularRLAllocator:
    """Tabular Q-Learning (Off-Policy) and SARSA (On-Policy) dynamic exposure controller."""

    def __init__(
        self,
        algorithm: RLAlgorithm = "q_learning",
        actions: tuple[float, ...] = (0.0, 0.3, 0.7, 1.0),
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 0.30,
        epsilon_end: float = 0.02,
        episodes: int = 150,
        random_state: int = 42,
    ) -> None:
        self.algorithm = algorithm
        self.actions = actions
        self.n_states = 27
        self.n_actions = len(actions)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.episodes = episodes
        self.random_state = random_state
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.episode_rewards: list[float] = []

    def _select_action(self, state: int, epsilon: float, rng: np.random.Generator) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(0, self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def fit(self, env: PortfolioRiskEnv) -> "TabularRLAllocator":
        """Train Q-Table strictly on in-sample training environment."""
        rng = np.random.default_rng(self.random_state)
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.episode_rewards = []

        for ep in range(self.episodes):
            frac = ep / max(1, self.episodes - 1)
            epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

            state = env.reset()
            action = self._select_action(state, epsilon, rng)
            total_reward = 0.0
            done = False

            while not done:
                next_state, reward, done, _ = env.step(action)
                total_reward += reward

                if self.algorithm == "q_learning":
                    target = reward if done else reward + self.gamma * float(
                        np.max(self.q_table[next_state])
                    )
                    self.q_table[state, action] += self.alpha * (
                        target - self.q_table[state, action]
                    )
                    state = next_state
                    if not done:
                        action = self._select_action(state, epsilon, rng)
                else:  # SARSA (On-Policy)
                    next_action = (
                        self._select_action(next_state, epsilon, rng) if not done else 0
                    )
                    target = (
                        reward
                        if done
                        else reward + self.gamma * float(self.q_table[next_state, next_action])
                    )
                    self.q_table[state, action] += self.alpha * (
                        target - self.q_table[state, action]
                    )
                    state = next_state
                    action = next_action

            self.episode_rewards.append(round(total_reward, 6))
        return self

    def predict_action(self, state: int) -> tuple[int, float]:
        """Greedy inference (epsilon=0) returning (action_idx, target_gross_weight)."""
        action_idx = int(np.argmax(self.q_table[state]))
        return action_idx, float(self.actions[action_idx])

    def rollout_greedy(self, env: PortfolioRiskEnv) -> dict[str, np.ndarray]:
        """Evaluate frozen Q-Table strictly out-of-sample with epsilon=0."""
        state = env.reset()
        net_rets, navs, dds, weights, turnovers = [], [], [], [], []
        done = False
        while not done:
            action_idx, _ = self.predict_action(state)
            state, _, done, info = env.step(action_idx)
            net_rets.append(info["net_ret"])
            navs.append(info["nav"])
            dds.append(info["drawdown"])
            weights.append(info["weight"])
            turnovers.append(info["turnover"])
        return {
            "net_returns": np.asarray(net_rets, dtype=float),
            "nav": np.asarray(navs, dtype=float),
            "drawdown": np.asarray(dds, dtype=float),
            "weights": np.asarray(weights, dtype=float),
            "turnover": np.asarray(turnovers, dtype=float),
        }

    def export_q_table_heatmap(self) -> list[dict]:
        """Export 27x4 Q-Table in frontend-ready ECharts heatmap format."""
        rows = []
        for s_id in range(self.n_states):
            r, s, d = decode_state(s_id)
            q_vals = [round(float(v), 5) for v in self.q_table[s_id]]
            best_idx = int(np.argmax(self.q_table[s_id]))
            rows.append(
                {
                    "state_id": s_id,
                    "state_label": state_label(s_id),
                    "regime_id": r,
                    "signal_bin": s,
                    "dd_bin": d,
                    "best_action": float(self.actions[best_idx]),
                    "q_values": q_vals,
                }
            )
        return rows
