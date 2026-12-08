"""Stage 3 (Reinforcement Learning): 27-State Drawdown Risk-Control MDP + Q-Learning / SARSA.

Owner: Member 3 (强化学习 + 回测引擎)

Translates the classic CliffWalking RL problem (course Chapter 5.3 / Assignment 8) into
quantitative portfolio risk management ("Drawdown Cliff"):
- State s_t = (regime_t in {0,1,2}, signal_bin_t in {0,1,2}, drawdown_bin_t in {0,1,2}) -> 27 states
- Action a_t in {0.0, 0.3, 0.7, 1.0} (target portfolio gross exposure executed at T+1)
- Reward r_t = w_t * R_{t+1}^{port} - c * turnover_t - lambda * max(0, DD_{t+1} - DD_t)
- Compares Off-Policy Q-Learning (return-seeking) vs. On-Policy SARSA (drawdown-averse).
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import joblib
import numpy as np

RLAlgorithm = Literal["q_learning", "sarsa"]
RLRepresentation = Literal["tabular", "factored"]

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


class SignalConfidenceBinner:
    """Leak-free discretizer mapping daily portfolio signal confidence into {0, 1, 2}.

    Thresholds are strictly fit on the in-sample RL training period (tertiles by default)
    and frozen before transforming out-of-sample dates.
    """

    def __init__(
        self,
        quantiles: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0),
        thresholds: tuple[float, float] | None = None,
    ) -> None:
        self.quantiles = quantiles
        self.thresholds: tuple[float, float] | None = thresholds

    def fit(self, values: np.ndarray) -> "SignalConfidenceBinner":
        arr = np.asarray(values, dtype=float)
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            self.thresholds = (0.45, 0.55)
            return self
        q_low, q_high = np.quantile(valid, self.quantiles)
        if np.isclose(q_low, q_high):
            med = float(np.median(valid))
            eps = max(1e-6, abs(med) * 1e-3)
            self.thresholds = (med - eps, med + eps)
        else:
            self.thresholds = (float(q_low), float(q_high))
        return self

    def transform_one(self, value: float) -> int:
        if self.thresholds is None:
            raise RuntimeError("SignalConfidenceBinner must be fit before calling transform.")
        if not np.isfinite(value):
            return 0
        low, high = self.thresholds
        if value < low:
            return 0
        if value < high:
            return 1
        return 2

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.thresholds is None:
            raise RuntimeError("SignalConfidenceBinner must be fit before calling transform.")
        arr = np.asarray(values, dtype=float)
        low, high = self.thresholds
        bins = np.where(arr < low, 0, np.where(arr < high, 1, 2))
        bins = np.where(np.isfinite(arr), bins, 0)
        return bins.astype(int)


class CausalRollingSignalBinner:
    """Strictly causal rolling percentile binner mapping daily signal confidence to {0, 1, 2}.

    Uses only historical observations up to day `t` (`[t - window + 1 .. t]`), eliminating
    both future lookahead and cross-fold level drift in Walk-Forward meta probabilities.
    """

    def __init__(self, window: int = 60, min_periods: int = 10) -> None:
        self.window = max(3, int(window))
        self.min_periods = max(1, min(int(min_periods), self.window))
        self.thresholds: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)
        self._tail_history: list[float] = []

    def transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        n = len(arr)
        bins = np.ones(n, dtype=int)
        for t in range(n):
            start = max(0, t - self.window + 1)
            win = arr[start : t + 1]
            valid = win[np.isfinite(win)]
            if len(valid) < self.min_periods or not np.isfinite(arr[t]):
                bins[t] = 1
                continue
            pct = float(np.mean(valid <= arr[t]))
            if pct < self.thresholds[0]:
                bins[t] = 0
            elif pct < self.thresholds[1]:
                bins[t] = 1
            else:
                bins[t] = 2
        finite_tail = arr[np.isfinite(arr)][-self.window :]
        self._tail_history = [float(v) for v in finite_tail]
        return bins

    def transform_one(self, value: float, history: np.ndarray | None = None) -> int:
        if not np.isfinite(value):
            return 1
        ref = (
            np.asarray(history, dtype=float)
            if history is not None
            else np.asarray(self._tail_history, dtype=float)
        )
        valid = ref[np.isfinite(ref)]
        if len(valid) == 0:
            return 1
        pct = float(np.mean(valid <= value))
        if pct < self.thresholds[0]:
            return 0
        if pct < self.thresholds[1]:
            return 1
        return 2


def settle_causal_day(
    nav: float,
    peak_nav: float,
    prev_dd: float,
    held_weight: float,
    target_weight: float,
    overnight_ret: float,
    intraday_ret: float,
    stock_turnover: float,
    cost_rate: float,
    drawdown_penalty: float,
    cliff_threshold: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Advance one trading day from T close -> T+1 open execution -> T+1 close settlement.

    Strict causal order:
    1. Existing `held_weight` earns overnight gap `close_T -> open_{T+1}`.
    2. At `open_{T+1}`, rebalance `held_weight -> target_weight` (plus stock basket turnover)
       and pay single-side friction `cost_rate`.
    3. Newly active `target_weight` earns intraday return `open_{T+1} -> close_{T+1}`.
    4. Mark-to-market drawdown `curr_dd` is updated at `close_{T+1}` (zero future lookahead).

    Returns:
        (new_nav, new_peak_nav, curr_dd, net_ret, turnover, reward, new_held_weight)
    """
    nav_before = nav
    nav_open = nav_before * max(1e-6, 1.0 + held_weight * overnight_ret)

    exp_turn = abs(target_weight - held_weight)
    min_w = target_weight if target_weight < held_weight else held_weight
    turnover = exp_turn + 2.0 * min_w * stock_turnover
    cost = turnover * cost_rate
    nav_exec = nav_open * max(1e-6, 1.0 - cost)

    new_nav = nav_exec * max(1e-6, 1.0 + target_weight * intraday_ret)
    net_ret = new_nav / nav_before - 1.0 if nav_before > 0.0 else 0.0

    new_peak = new_nav if new_nav > peak_nav else peak_nav
    curr_dd = 1.0 - new_nav / new_peak if new_peak > 0.0 else 0.0
    if curr_dd < 0.0:
        curr_dd = 0.0

    prev_ex = prev_dd - cliff_threshold
    if prev_ex < 0.0:
        prev_ex = 0.0
    curr_ex = curr_dd - cliff_threshold
    if curr_ex < 0.0:
        curr_ex = 0.0
    delta_dd = curr_ex - prev_ex
    if delta_dd < 0.0:
        delta_dd = 0.0

    reward = net_ret - drawdown_penalty * delta_dd
    return new_nav, new_peak, curr_dd, net_ret, turnover, reward, target_weight


@dataclass
class PortfolioRiskEnv:
    """Finite-horizon MDP environment with unified daily settlement and configurable step cadence.

    Two modes:
    - Causal split mode (when `overnight_returns` and `intraday_returns` are provided):
      Decision at day `t` close sets `target_weight` executed at `open_{t+1}`, advancing
      `decision_step` trading days (`t+1 .. t+decision_step`) via `settle_causal_day`.
    - Simple synthetic mode (legacy compatibility when only `portfolio_returns` is passed):
      Decision at day `t` applies directly to `portfolio_returns[t]`.
    """

    portfolio_returns: np.ndarray
    regime_ids: np.ndarray
    signal_bins: np.ndarray
    actions: tuple[float, ...] = (0.0, 0.3, 0.7, 1.0)
    cost_bps: float = 15.0
    drawdown_penalty: float = 2.0
    dd_thresholds: tuple[float, float] = (0.03, 0.08)
    underlying_turnover: np.ndarray | None = None
    cliff_threshold: float = 0.0
    overnight_returns: np.ndarray | None = None
    intraday_returns: np.ndarray | None = None
    decision_step: int = 1

    def __post_init__(self) -> None:
        self.n_steps = len(self.portfolio_returns)
        if not (len(self.regime_ids) == len(self.signal_bins) == self.n_steps):
            raise ValueError("portfolio_returns, regime_ids, and signal_bins must match in length.")
        if self.underlying_turnover is not None and len(self.underlying_turnover) != self.n_steps:
            raise ValueError("underlying_turnover must match portfolio_returns length.")
        self.causal_mode = (
            self.overnight_returns is not None and self.intraday_returns is not None
        )
        if self.causal_mode:
            if (
                len(self.overnight_returns) != self.n_steps
                or len(self.intraday_returns) != self.n_steps
            ):
                raise ValueError("overnight_returns and intraday_returns must match length.")
        self.decision_step = max(1, int(self.decision_step))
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
        """Execute target gross exposure `w_t` and advance `decision_step` daily settlements."""
        target_weight = float(self.actions[action_idx])
        cost_rate = float(self.cost_bps) / 10000.0

        if not self.causal_mode:
            exposure_turnover = abs(target_weight - self.prev_weight)
            if self.underlying_turnover is not None:
                stock_turn = float(self.underlying_turnover[self.t])
                turnover = (
                    exposure_turnover + 2.0 * min(target_weight, self.prev_weight) * stock_turn
                )
            else:
                turnover = exposure_turnover
            cost = turnover * cost_rate

            port_ret = float(self.portfolio_returns[self.t])
            net_ret = target_weight * port_ret - cost

            self.nav *= max(1e-6, 1.0 + net_ret)
            self.peak_nav = max(self.peak_nav, self.nav)
            curr_dd = max(0.0, 1.0 - self.nav / self.peak_nav)
            prev_excess_dd = max(0.0, self.prev_dd - self.cliff_threshold)
            curr_excess_dd = max(0.0, curr_dd - self.cliff_threshold)
            delta_dd = max(0.0, curr_excess_dd - prev_excess_dd)

            reward = net_ret - self.drawdown_penalty * delta_dd

            self.prev_weight = target_weight
            self.prev_dd = curr_dd
            self.t += 1
            done = self.t >= self.n_steps
            next_state = self._current_state()
            return next_state, float(reward), done, {
                "net_ret": net_ret,
                "nav": self.nav,
                "drawdown": curr_dd,
                "weight": target_weight,
                "turnover": turnover,
                "exposure_turnover": exposure_turnover,
            }

        # Causal split mode: decision made at day `self.t` close applies to days
        # `t_exec = self.t + 1 .. min(n_steps - 1, self.t + decision_step)`
        assert self.overnight_returns is not None and self.intraday_returns is not None
        start_nav = self.nav
        total_reward = 0.0
        total_turnover = 0.0
        end_day = min(self.n_steps - 1, self.t + self.decision_step)
        for day in range(self.t + 1, end_day + 1):
            st_turn = (
                float(self.underlying_turnover[day])
                if self.underlying_turnover is not None
                else 0.0
            )
            (
                self.nav,
                self.peak_nav,
                self.prev_dd,
                _,
                day_turn,
                day_rew,
                self.prev_weight,
            ) = settle_causal_day(
                nav=self.nav,
                peak_nav=self.peak_nav,
                prev_dd=self.prev_dd,
                held_weight=self.prev_weight,
                target_weight=target_weight,
                overnight_ret=float(self.overnight_returns[day]),
                intraday_ret=float(self.intraday_returns[day]),
                stock_turnover=st_turn,
                cost_rate=cost_rate,
                drawdown_penalty=self.drawdown_penalty,
                cliff_threshold=self.cliff_threshold,
            )
            total_reward += day_rew
            total_turnover += day_turn

        self.t = end_day
        done = self.t >= (self.n_steps - 1)
        next_state = self._current_state()
        period_ret = self.nav / start_nav - 1.0 if start_nav > 0.0 else 0.0
        return next_state, float(total_reward), done, {
            "net_ret": period_ret,
            "nav": self.nav,
            "drawdown": self.prev_dd,
            "weight": target_weight,
            "turnover": total_turnover,
        }


class TabularRLAllocator:
    """Q-Learning (Off-Policy) and SARSA (On-Policy) dynamic exposure controller.

    Supports two state-action value representations projected onto the same 27x4 Q-Table:
    - `"tabular"`: Classic 27x4 lookup table (108 independent parameters).
    - `"factored"`: Additive coarse-coding / tile-coding linear approximation
      `Q(r, s, d, a) = w_bias[a] + w_R[r, a] + w_S[s, a] + w_D[d, a]` (40 shared parameters,
      Sutton & Barto §9.5 / §10.1) with optimistic bias initialization, Robbins-Monro
      step-size annealing, and uniform per-episode Ridge L2 shrinkage on state offsets.
    """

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
        n_seeds: int = 1,
        representation: RLRepresentation = "tabular",
        l2_reg: float = 0.02,
        q_init: float = 0.02,
        lr_decay: float = 0.01,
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
        self.n_seeds = max(1, int(n_seeds))
        self.representation: RLRepresentation = representation
        self.l2_reg = max(0.0, float(l2_reg))
        self.q_init = float(q_init)
        self.lr_decay = max(0.0, float(lr_decay))
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.episode_rewards: list[float] = []
        self.state_visit_counts = np.zeros(self.n_states, dtype=int)

    @staticmethod
    def _select_action_from_q(
        q_row: np.ndarray, epsilon: float, rng: np.random.Generator
    ) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(0, len(q_row)))
        return int(np.argmax(q_row))

    def _fit_single_seed(
        self, envs: Sequence[PortfolioRiskEnv], seed: int
    ) -> tuple[np.ndarray, list[float], np.ndarray]:
        rng = np.random.default_rng(seed)
        n_states = self.n_states
        n_actions = self.n_actions
        q_table = [[0.0] * n_actions for _ in range(n_states)]
        visit_counts = [0] * n_states
        rewards: list[float] = []

        # Pre-extract local Python sequences for each trajectory (exact match to env.step)
        env_specs = []
        for env in envs:
            env_specs.append(
                (
                    env.causal_mode,
                    env.decision_step,
                    [float(x) for x in env.portfolio_returns],
                    [float(x) for x in env.overnight_returns]
                    if env.overnight_returns is not None
                    else None,
                    [float(x) for x in env.intraday_returns]
                    if env.intraday_returns is not None
                    else None,
                    [int(np.clip(x, 0, 2)) for x in env.regime_ids],
                    [int(np.clip(x, 0, 2)) for x in env.signal_bins],
                    [float(x) for x in env.underlying_turnover]
                    if env.underlying_turnover is not None
                    else None,
                    float(env.cost_bps) / 10000.0,
                    float(env.drawdown_penalty),
                    float(env.cliff_threshold),
                    float(env.dd_thresholds[0]),
                    float(env.dd_thresholds[1]),
                    env.n_steps,
                )
            )
        n_envs = len(env_specs)
        actions = [float(a) for a in self.actions]
        alpha = float(self.alpha)
        gamma = float(self.gamma)
        is_q_learning = self.algorithm == "q_learning"
        episodes = self.episodes
        eps_start = float(self.epsilon_start)
        eps_delta = float(self.epsilon_end) - eps_start

        for ep in range(episodes):
            (
                causal_mode,
                dec_step,
                port_rets,
                ov_rets,
                in_rets,
                regimes,
                sig_bins,
                stock_turns,
                cost_rate,
                dd_pen,
                cliff_thr,
                dd_t0,
                dd_t1,
                n_steps,
            ) = env_specs[ep % n_envs]

            frac = ep / max(1, episodes - 1)
            epsilon = eps_start + frac * eps_delta

            # Pre-draw uniform random numbers for epsilon-greedy speed
            rand_u = rng.random(n_steps + 2)
            rand_a = rng.integers(0, n_actions, size=n_steps + 2)
            r_ptr = 0

            nav = 1.0
            peak_nav = 1.0
            prev_dd = 0.0
            prev_weight = 0.0

            state = regimes[0] * 9 + sig_bins[0] * 3
            if rand_u[r_ptr] < epsilon:
                action = int(rand_a[r_ptr])
            else:
                q_row = q_table[state]
                action = 0
                best_v = q_row[0]
                for idx in range(1, n_actions):
                    if q_row[idx] > best_v:
                        best_v = q_row[idx]
                        action = idx
            r_ptr += 1

            total_reward = 0.0
            if not causal_mode:
                for t in range(n_steps):
                    visit_counts[state] += 1
                    weight = actions[action]
                    exp_turn = abs(weight - prev_weight)
                    if stock_turns is not None:
                        min_w = weight if weight < prev_weight else prev_weight
                        turnover = exp_turn + 2.0 * min_w * stock_turns[t]
                    else:
                        turnover = exp_turn
                    net_ret = weight * port_rets[t] - turnover * cost_rate

                    mult = 1.0 + net_ret
                    nav *= mult if mult > 1e-6 else 1e-6
                    if nav > peak_nav:
                        peak_nav = nav
                    curr_dd = 1.0 - nav / peak_nav
                    if curr_dd < 0.0:
                        curr_dd = 0.0
                    prev_ex = prev_dd - cliff_thr
                    if prev_ex < 0.0:
                        prev_ex = 0.0
                    curr_ex = curr_dd - cliff_thr
                    if curr_ex < 0.0:
                        curr_ex = 0.0
                    delta_dd = curr_ex - prev_ex
                    if delta_dd < 0.0:
                        delta_dd = 0.0

                    reward = net_ret - dd_pen * delta_dd
                    total_reward += reward

                    prev_weight = weight
                    prev_dd = curr_dd
                    next_t = t + 1
                    done = next_t >= n_steps
                    idx_t = next_t if not done else n_steps - 1
                    dd_bin = 0 if prev_dd < dd_t0 else (1 if prev_dd < dd_t1 else 2)
                    next_state = regimes[idx_t] * 9 + sig_bins[idx_t] * 3 + dd_bin

                    q_row_s = q_table[state]
                    if is_q_learning:
                        if done:
                            target = reward
                        else:
                            nq = q_table[next_state]
                            max_nq = nq[0]
                            for idx in range(1, n_actions):
                                if nq[idx] > max_nq:
                                    max_nq = nq[idx]
                            target = reward + gamma * max_nq
                        q_row_s[action] += alpha * (target - q_row_s[action])
                        state = next_state
                        if not done:
                            if rand_u[r_ptr] < epsilon:
                                action = int(rand_a[r_ptr])
                            else:
                                nq = q_table[state]
                                action = 0
                                best_v = nq[0]
                                for idx in range(1, n_actions):
                                    if nq[idx] > best_v:
                                        best_v = nq[idx]
                                        action = idx
                            r_ptr += 1
                    else:
                        if done:
                            next_action = 0
                            target = reward
                        else:
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                nq = q_table[next_state]
                                next_action = 0
                                best_v = nq[0]
                                for idx in range(1, n_actions):
                                    if nq[idx] > best_v:
                                        best_v = nq[idx]
                                        next_action = idx
                            r_ptr += 1
                            target = reward + gamma * q_table[next_state][next_action]
                        q_row_s[action] += alpha * (target - q_row_s[action])
                        state = next_state
                        action = next_action
            else:
                assert ov_rets is not None and in_rets is not None
                t_curr = 0
                last_idx = n_steps - 1
                while t_curr < last_idx:
                    visit_counts[state] += 1
                    target_w = actions[action]
                    end_day = t_curr + dec_step
                    if end_day > last_idx:
                        end_day = last_idx

                    step_reward = 0.0
                    for day in range(t_curr + 1, end_day + 1):
                        # Inlined exact mirror of `settle_causal_day` for <1.5s API budget
                        nav_before = nav
                        ov_mult = 1.0 + prev_weight * ov_rets[day]
                        nav_open = nav_before * (ov_mult if ov_mult > 1e-6 else 1e-6)

                        exp_turn = abs(target_w - prev_weight)
                        if stock_turns is not None:
                            min_w = target_w if target_w < prev_weight else prev_weight
                            day_turn = exp_turn + 2.0 * min_w * stock_turns[day]
                        else:
                            day_turn = exp_turn
                        cost_mult = 1.0 - day_turn * cost_rate
                        nav_exec = nav_open * (cost_mult if cost_mult > 1e-6 else 1e-6)

                        in_mult = 1.0 + target_w * in_rets[day]
                        nav = nav_exec * (in_mult if in_mult > 1e-6 else 1e-6)
                        day_ret = nav / nav_before - 1.0 if nav_before > 0.0 else 0.0

                        if nav > peak_nav:
                            peak_nav = nav
                        curr_dd = 1.0 - nav / peak_nav if peak_nav > 0.0 else 0.0
                        if curr_dd < 0.0:
                            curr_dd = 0.0

                        prev_ex = prev_dd - cliff_thr
                        if prev_ex < 0.0:
                            prev_ex = 0.0
                        curr_ex = curr_dd - cliff_thr
                        if curr_ex < 0.0:
                            curr_ex = 0.0
                        delta_dd = curr_ex - prev_ex
                        if delta_dd < 0.0:
                            delta_dd = 0.0

                        step_reward += day_ret - dd_pen * delta_dd
                        prev_dd = curr_dd
                        prev_weight = target_w

                    total_reward += step_reward
                    t_curr = end_day
                    done = t_curr >= last_idx
                    dd_bin = 0 if prev_dd < dd_t0 else (1 if prev_dd < dd_t1 else 2)
                    next_state = regimes[t_curr] * 9 + sig_bins[t_curr] * 3 + dd_bin

                    q_row_s = q_table[state]
                    if is_q_learning:
                        if done:
                            target = step_reward
                        else:
                            nq = q_table[next_state]
                            max_nq = nq[0]
                            for idx in range(1, n_actions):
                                if nq[idx] > max_nq:
                                    max_nq = nq[idx]
                            target = step_reward + gamma * max_nq
                        q_row_s[action] += alpha * (target - q_row_s[action])
                        state = next_state
                        if not done:
                            if rand_u[r_ptr] < epsilon:
                                action = int(rand_a[r_ptr])
                            else:
                                nq = q_table[state]
                                action = 0
                                best_v = nq[0]
                                for idx in range(1, n_actions):
                                    if nq[idx] > best_v:
                                        best_v = nq[idx]
                                        action = idx
                            r_ptr += 1
                    else:
                        if done:
                            next_action = 0
                            target = step_reward
                        else:
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                nq = q_table[next_state]
                                next_action = 0
                                best_v = nq[0]
                                for idx in range(1, n_actions):
                                    if nq[idx] > best_v:
                                        best_v = nq[idx]
                                        next_action = idx
                            r_ptr += 1
                            target = step_reward + gamma * q_table[next_state][next_action]
                        q_row_s[action] += alpha * (target - q_row_s[action])
                        state = next_state
                        action = next_action

            rewards.append(total_reward)
        return (
            np.asarray(q_table, dtype=float),
            rewards,
            np.asarray(visit_counts, dtype=int),
        )

    def _fit_single_seed_factored(
        self, envs: Sequence[PortfolioRiskEnv], seed: int
    ) -> tuple[np.ndarray, list[float], np.ndarray]:
        """Semi-gradient Q-Learning / SARSA with additive factored coarse-coding (10xA)."""
        rng = np.random.default_rng(seed)
        n_states = self.n_states
        n_actions = self.n_actions
        # Weight table rows: 0=bias, 1..3=regime, 4..6=signal_bin, 7..9=dd_bin
        w_tbl = [[0.0] * n_actions for _ in range(10)]
        q_init = float(self.q_init)
        for a_idx in range(n_actions):
            w_tbl[0][a_idx] = q_init
        visit_counts = [0] * n_states
        rewards: list[float] = []

        env_specs = []
        for env in envs:
            env_specs.append(
                (
                    env.causal_mode,
                    env.decision_step,
                    [float(x) for x in env.portfolio_returns],
                    [float(x) for x in env.overnight_returns]
                    if env.overnight_returns is not None
                    else None,
                    [float(x) for x in env.intraday_returns]
                    if env.intraday_returns is not None
                    else None,
                    [int(np.clip(x, 0, 2)) for x in env.regime_ids],
                    [int(np.clip(x, 0, 2)) for x in env.signal_bins],
                    [float(x) for x in env.underlying_turnover]
                    if env.underlying_turnover is not None
                    else None,
                    float(env.cost_bps) / 10000.0,
                    float(env.drawdown_penalty),
                    float(env.cliff_threshold),
                    float(env.dd_thresholds[0]),
                    float(env.dd_thresholds[1]),
                    env.n_steps,
                )
            )
        n_envs = len(env_specs)
        actions = [float(a) for a in self.actions]
        alpha0 = float(self.alpha)
        lr_decay = float(self.lr_decay)
        gamma = float(self.gamma)
        l2_keep = 1.0 - float(self.l2_reg)
        is_q_learning = self.algorithm == "q_learning"
        episodes = self.episodes
        eps_start = float(self.epsilon_start)
        eps_delta = float(self.epsilon_end) - eps_start

        for ep in range(episodes):
            (
                causal_mode,
                dec_step,
                port_rets,
                ov_rets,
                in_rets,
                regimes,
                sig_bins,
                stock_turns,
                cost_rate,
                dd_pen,
                cliff_thr,
                dd_t0,
                dd_t1,
                n_steps,
            ) = env_specs[ep % n_envs]

            frac = ep / max(1, episodes - 1)
            epsilon = eps_start + frac * eps_delta
            lr = alpha0 / (1.0 + lr_decay * ep)

            rand_u = rng.random(n_steps + 2)
            rand_a = rng.integers(0, n_actions, size=n_steps + 2)
            r_ptr = 0

            nav = 1.0
            peak_nav = 1.0
            prev_dd = 0.0
            prev_weight = 0.0

            r0 = regimes[0]
            s0 = sig_bins[0]
            d0 = 0
            wb = w_tbl[0]
            wr = w_tbl[1 + r0]
            ws = w_tbl[4 + s0]
            wd = w_tbl[7 + d0]
            if rand_u[r_ptr] < epsilon:
                action = int(rand_a[r_ptr])
            else:
                action = 0
                best_v = wb[0] + wr[0] + ws[0] + wd[0]
                for idx in range(1, n_actions):
                    v = wb[idx] + wr[idx] + ws[idx] + wd[idx]
                    if v > best_v:
                        best_v = v
                        action = idx
            r_ptr += 1

            total_reward = 0.0
            if not causal_mode:
                for t in range(n_steps):
                    visit_counts[r0 * 9 + s0 * 3 + d0] += 1
                    weight = actions[action]
                    exp_turn = abs(weight - prev_weight)
                    if stock_turns is not None:
                        min_w = weight if weight < prev_weight else prev_weight
                        turnover = exp_turn + 2.0 * min_w * stock_turns[t]
                    else:
                        turnover = exp_turn
                    net_ret = weight * port_rets[t] - turnover * cost_rate

                    mult = 1.0 + net_ret
                    nav *= mult if mult > 1e-6 else 1e-6
                    if nav > peak_nav:
                        peak_nav = nav
                    curr_dd = 1.0 - nav / peak_nav
                    if curr_dd < 0.0:
                        curr_dd = 0.0
                    prev_ex = prev_dd - cliff_thr
                    if prev_ex < 0.0:
                        prev_ex = 0.0
                    curr_ex = curr_dd - cliff_thr
                    if curr_ex < 0.0:
                        curr_ex = 0.0
                    delta_dd = curr_ex - prev_ex
                    if delta_dd < 0.0:
                        delta_dd = 0.0

                    step_reward = net_ret - dd_pen * delta_dd
                    total_reward += step_reward

                    prev_weight = weight
                    prev_dd = curr_dd
                    next_t = t + 1
                    done = next_t >= n_steps
                    idx_t = next_t if not done else n_steps - 1
                    nr = regimes[idx_t]
                    ns = sig_bins[idx_t]
                    nd = 0 if prev_dd < dd_t0 else (1 if prev_dd < dd_t1 else 2)

                    nwr = w_tbl[1 + nr]
                    nws = w_tbl[4 + ns]
                    nwd = w_tbl[7 + nd]
                    if is_q_learning:
                        if done:
                            target = step_reward
                            next_action = 0
                        else:
                            max_nq = wb[0] + nwr[0] + nws[0] + nwd[0]
                            best_na = 0
                            for idx in range(1, n_actions):
                                v = wb[idx] + nwr[idx] + nws[idx] + nwd[idx]
                                if v > max_nq:
                                    max_nq = v
                                    best_na = idx
                            target = step_reward + gamma * max_nq
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                next_action = best_na
                            r_ptr += 1
                    else:
                        if done:
                            next_action = 0
                            target = step_reward
                        else:
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                next_action = 0
                                best_v = wb[0] + nwr[0] + nws[0] + nwd[0]
                                for idx in range(1, n_actions):
                                    v = wb[idx] + nwr[idx] + nws[idx] + nwd[idx]
                                    if v > best_v:
                                        best_v = v
                                        next_action = idx
                            r_ptr += 1
                            nq_a = (
                                wb[next_action]
                                + nwr[next_action]
                                + nws[next_action]
                                + nwd[next_action]
                            )
                            target = step_reward + gamma * nq_a

                    cur_q = (
                        wb[action]
                        + w_tbl[1 + r0][action]
                        + w_tbl[4 + s0][action]
                        + w_tbl[7 + d0][action]
                    )
                    td_err = target - cur_q
                    if td_err > 0.5:
                        td_err = 0.5
                    elif td_err < -0.5:
                        td_err = -0.5
                    gs = 0.25 * lr * td_err
                    wb[action] += gs
                    w_tbl[1 + r0][action] += gs
                    w_tbl[4 + s0][action] += gs
                    w_tbl[7 + d0][action] += gs

                    r0, s0, d0, action = nr, ns, nd, next_action
            else:
                assert ov_rets is not None and in_rets is not None
                t_curr = 0
                last_idx = n_steps - 1
                while t_curr < last_idx:
                    visit_counts[r0 * 9 + s0 * 3 + d0] += 1
                    target_w = actions[action]
                    end_day = t_curr + dec_step
                    if end_day > last_idx:
                        end_day = last_idx

                    step_reward = 0.0
                    for day in range(t_curr + 1, end_day + 1):
                        # Exact mirror of `settle_causal_day`
                        nav_before = nav
                        ov_mult = 1.0 + prev_weight * ov_rets[day]
                        nav_open = nav_before * (ov_mult if ov_mult > 1e-6 else 1e-6)

                        exp_turn = abs(target_w - prev_weight)
                        if stock_turns is not None:
                            min_w = target_w if target_w < prev_weight else prev_weight
                            day_turn = exp_turn + 2.0 * min_w * stock_turns[day]
                        else:
                            day_turn = exp_turn
                        cost_mult = 1.0 - day_turn * cost_rate
                        nav_exec = nav_open * (cost_mult if cost_mult > 1e-6 else 1e-6)

                        in_mult = 1.0 + target_w * in_rets[day]
                        nav = nav_exec * (in_mult if in_mult > 1e-6 else 1e-6)
                        day_ret = nav / nav_before - 1.0 if nav_before > 0.0 else 0.0

                        if nav > peak_nav:
                            peak_nav = nav
                        curr_dd = 1.0 - nav / peak_nav if peak_nav > 0.0 else 0.0
                        if curr_dd < 0.0:
                            curr_dd = 0.0

                        prev_ex = prev_dd - cliff_thr
                        if prev_ex < 0.0:
                            prev_ex = 0.0
                        curr_ex = curr_dd - cliff_thr
                        if curr_ex < 0.0:
                            curr_ex = 0.0
                        delta_dd = curr_ex - prev_ex
                        if delta_dd < 0.0:
                            delta_dd = 0.0

                        step_reward += day_ret - dd_pen * delta_dd
                        prev_dd = curr_dd
                        prev_weight = target_w

                    total_reward += step_reward
                    t_curr = end_day
                    done = t_curr >= last_idx
                    nr = regimes[t_curr]
                    ns = sig_bins[t_curr]
                    nd = 0 if prev_dd < dd_t0 else (1 if prev_dd < dd_t1 else 2)

                    nwr = w_tbl[1 + nr]
                    nws = w_tbl[4 + ns]
                    nwd = w_tbl[7 + nd]
                    if is_q_learning:
                        if done:
                            target = step_reward
                            next_action = 0
                        else:
                            max_nq = wb[0] + nwr[0] + nws[0] + nwd[0]
                            best_na = 0
                            for idx in range(1, n_actions):
                                v = wb[idx] + nwr[idx] + nws[idx] + nwd[idx]
                                if v > max_nq:
                                    max_nq = v
                                    best_na = idx
                            target = step_reward + gamma * max_nq
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                next_action = best_na
                            r_ptr += 1
                    else:
                        if done:
                            next_action = 0
                            target = step_reward
                        else:
                            if rand_u[r_ptr] < epsilon:
                                next_action = int(rand_a[r_ptr])
                            else:
                                next_action = 0
                                best_v = wb[0] + nwr[0] + nws[0] + nwd[0]
                                for idx in range(1, n_actions):
                                    v = wb[idx] + nwr[idx] + nws[idx] + nwd[idx]
                                    if v > best_v:
                                        best_v = v
                                        next_action = idx
                            r_ptr += 1
                            nq_a = (
                                wb[next_action]
                                + nwr[next_action]
                                + nws[next_action]
                                + nwd[next_action]
                            )
                            target = step_reward + gamma * nq_a

                    cur_q = (
                        wb[action]
                        + w_tbl[1 + r0][action]
                        + w_tbl[4 + s0][action]
                        + w_tbl[7 + d0][action]
                    )
                    td_err = target - cur_q
                    if td_err > 0.5:
                        td_err = 0.5
                    elif td_err < -0.5:
                        td_err = -0.5
                    gs = 0.25 * lr * td_err
                    wb[action] += gs
                    w_tbl[1 + r0][action] += gs
                    w_tbl[4 + s0][action] += gs
                    w_tbl[7 + d0][action] += gs

                    r0, s0, d0, action = nr, ns, nd, next_action

            # Uniform per-episode Ridge L2 shrinkage on state-conditional offsets (rows 1..9)
            if l2_keep < 1.0:
                for row_i in range(1, 10):
                    row_w = w_tbl[row_i]
                    for a_idx in range(n_actions):
                        row_w[a_idx] *= l2_keep

            rewards.append(total_reward)

        q_mat = np.zeros((n_states, n_actions), dtype=float)
        w_arr = np.asarray(w_tbl, dtype=float)
        for sid in range(n_states):
            r, s, d = decode_state(sid)
            q_mat[sid] = w_arr[0] + w_arr[1 + r] + w_arr[4 + s] + w_arr[7 + d]
        return q_mat, rewards, np.asarray(visit_counts, dtype=int)

    def fit(
        self, env: PortfolioRiskEnv | Sequence[PortfolioRiskEnv]
    ) -> "TabularRLAllocator":
        """Train Q-Table strictly on one or more in-sample training environments."""
        envs: Sequence[PortfolioRiskEnv] = [env] if isinstance(env, PortfolioRiskEnv) else list(env)
        if not envs:
            raise ValueError("At least one PortfolioRiskEnv is required for training.")

        q_tables = []
        all_rewards = []
        total_visits = np.zeros(self.n_states, dtype=int)

        fit_fn = (
            self._fit_single_seed_factored
            if self.representation == "factored"
            else self._fit_single_seed
        )
        for offset in range(self.n_seeds):
            q_seed, r_seed, v_seed = fit_fn(envs, self.random_state + offset * 97)
            q_tables.append(q_seed)
            all_rewards.append(r_seed)
            total_visits += v_seed

        self.q_table = np.mean(q_tables, axis=0)
        mean_rewards = np.mean(all_rewards, axis=0)
        self.episode_rewards = [round(float(v), 6) for v in mean_rewards]
        self.state_visit_counts = total_visits
        return self

    def _effective_q_values(self, state: int) -> np.ndarray:
        """Return learned Q-values, with hierarchical fallback for unvisited sparse states."""
        if self.state_visit_counts[state] > 0 or np.any(self.q_table[state] != 0.0):
            return self.q_table[state]

        r, s, d = decode_state(state)
        # Fallback 1: visited states sharing the same (regime_id, dd_bin)
        same_rd = [
            encode_state(r, cand_s, d)
            for cand_s in range(3)
            if self.state_visit_counts[encode_state(r, cand_s, d)] > 0
        ]
        if same_rd:
            return np.mean(self.q_table[same_rd], axis=0)

        # Fallback 2: visited states sharing the same regime_id
        same_r = [
            encode_state(r, cand_s, cand_d)
            for cand_s in range(3)
            for cand_d in range(3)
            if self.state_visit_counts[encode_state(r, cand_s, cand_d)] > 0
        ]
        if same_r:
            return np.mean(self.q_table[same_r], axis=0)

        # Fallback 3: conservative heuristic prior when entire regime was unseen
        target_w = max(0.0, min(1.0, (2 + s - r - d) / 3.0))
        if self.algorithm == "sarsa":
            target_w = max(0.0, target_w - 0.15)
        return np.array([-((w - target_w) ** 2) for w in self.actions], dtype=float)

    def predict_action(
        self,
        state: int,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[int, float]:
        """Inference returning (action_idx, target_gross_weight); greedy when epsilon=0."""
        if epsilon > 0.0 and rng is not None and rng.random() < epsilon:
            action_idx = int(rng.integers(0, self.n_actions))
            return action_idx, float(self.actions[action_idx])
        q_row = self._effective_q_values(state)
        action_idx = int(np.argmax(q_row))
        return action_idx, float(self.actions[action_idx])

    def rollout_greedy(self, env: PortfolioRiskEnv) -> dict[str, np.ndarray]:
        """Evaluate frozen Q-Table strictly out-of-sample with epsilon=0."""
        state = env.reset()
        net_rets, navs, dds, weights, turnovers, states = [], [], [], [], [], []
        done = False
        while not done:
            states.append(state)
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
            "states": np.asarray(states, dtype=int),
        }

    def export_q_table_heatmap(self) -> list[dict]:
        """Export 27x4 Q-Table in frontend-ready ECharts heatmap format."""
        rows = []
        for s_id in range(self.n_states):
            r, s, d = decode_state(s_id)
            q_row = self._effective_q_values(s_id)
            q_vals = [round(float(v), 5) for v in q_row]
            best_idx = int(np.argmax(q_row))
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

    def export_episode_rewards(self) -> list[dict[str, int | float]]:
        """Export episode convergence curve aligned with `EpisodeRewardPoint` schema."""
        return [
            {"episode": idx + 1, "reward": float(reward)}
            for idx, reward in enumerate(self.episode_rewards)
        ]

    def diagnose_state(
        self,
        regime_id: int,
        signal_bin: int,
        drawdown: float = 0.0,
        n_selected_stocks: int = 30,
        dd_thresholds: tuple[float, float] = (0.03, 0.08),
    ) -> dict[str, float | str | list[float]]:
        """Single-day Q-Table lookup aligned with `/api/v1/diagnose/{symbol}` contract."""
        dd_bin = discretize_drawdown(max(0.0, float(drawdown)), dd_thresholds)
        s_id = encode_state(regime_id, signal_bin, dd_bin)
        q_row = self._effective_q_values(s_id)
        best_idx = int(np.argmax(q_row))
        gross_pos = float(self.actions[best_idx])
        suggested_weight = round(gross_pos / max(1, int(n_selected_stocks)), 6)
        return {
            "policy": self.algorithm,
            "state_label": state_label(s_id),
            "target_gross_position": gross_pos,
            "suggested_stock_weight": suggested_weight,
            "q_values": [round(float(v), 6) for v in q_row],
        }

    def state_coverage_summary(self) -> dict[str, int | float | list[int]]:
        """Summarize training state-space visitation coverage across all 27 states."""
        visited = int(np.sum(self.state_visit_counts > 0))
        return {
            "visited_states": visited,
            "total_states": self.n_states,
            "coverage_ratio": round(visited / self.n_states, 4),
            "visit_counts": [int(c) for c in self.state_visit_counts],
        }

    def save(self, path: Path, metadata: dict | None = None) -> Path:
        """Atomically persist trained allocator and metadata via joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "allocator": self,
            "metadata": metadata or {},
        }
        with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as staged:
            temp = Path(staged.name)
        try:
            joblib.dump(payload, temp, compress=3)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: Path) -> tuple["TabularRLAllocator", dict]:
        """Load persisted allocator bundle from disk."""
        payload = joblib.load(Path(path))
        if isinstance(payload, cls):
            return payload, {}
        return payload["allocator"], payload.get("metadata", {})
