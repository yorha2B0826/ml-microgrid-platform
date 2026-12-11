"""Stage 3 (RL & Backtest): History-driven, constrained charging replay environment.

Owner: 成员 3（强化学习 + 调度回测引擎）

环境物理与防泄露约束：
- 决策步长 STEP = 0.25 h（15 分钟）
- 站点总功率上限 SITE_KW = 72.0 kW；交流桩 PORT_KW = 7.2 kW；直流快充桩 FAST_KW = 50.0 kW
- 决策特征与动作排序只能使用插枪时申报或预测值及已交付电量，严禁读取真实拔枪时刻与真实剩余电量
- 先按站点功率预算预留时隙功率，再结合实际连接时长结算交付电量
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from charging.data.source import LOCAL, local_midnight
from charging.validation.time import horizon_dates

STEP = 0.25
PORT_KW = 7.2
FAST_KW = 50.0
SITE_KW = 72.0
ACTIONS = (
    "先到先充",
    "预计最早离场",
    "预计最小余裕",
    "快充与短停优先",
    "快充与最短剩余优先",
    "峰末避让 · 15分",
    "峰末避让 · 30分",
    "谷前避让 · 双窗",
)
STATES = 4 * 3 * 3 * 2
TERMINAL = STATES
EPSILON = 1e-7


@dataclass
class Episode:
    start: str
    end: str
    midnight: float
    slots: int
    sessions: list
    available: list
    hours: list[float]


@dataclass
class Active:
    index: int
    arrival: float
    estimated_end: float
    predicted_energy: float
    urgent: bool
    remaining: float
    max_kw: float
    delivered: float = 0.0


def episodes(sessions, start, end, predictions):
    """Slice chronologically sorted sessions into 7-day replay episodes aligned to decision slots."""
    if len(predictions) != len(sessions):
        raise ValueError("Session and prediction rows differ")
    index = 0
    output = []
    for left, right in horizon_dates(start, end):
        begin, stop = local_midnight(left), local_midnight(right)
        slots = round((stop - begin) / STEP)
        batch, predictions_batch = [], []
        while index < len(sessions) and sessions[index].arrival < stop:
            session = sessions[index]
            first = int(np.ceil((session.arrival - begin) / STEP - EPSILON))
            if 0 <= first < slots and session.arrival >= begin and session.departure <= stop:
                batch.append(session)
                predictions_batch.append(predictions[index])
            index += 1
        if not batch:
            continue
        arrivals = [[] for _ in range(slots)]
        for i, (session, prediction) in enumerate(zip(batch, predictions_batch)):
            first = int(np.ceil((session.arrival - begin) / STEP - EPSILON))
            arrivals[first].append((i, *prediction))
        times = [datetime.fromtimestamp((begin + slot * STEP) * 3600, LOCAL) for slot in range(slots)]
        hours = [stamp.hour + stamp.minute / 60 for stamp in times]
        output.append(Episode(left.isoformat(), right.isoformat(), begin, slots, batch, arrivals, hours))
    return output


class Garage:
    """Constrained 15-minute EV charging station replay environment.

    TODO (成员 3): 实现状态离散化 `state()` 与一步仿真推进 `step(action)`。
    """

    def __init__(self, episode, record=False):
        self.episode = episode
        self.t = 0
        self.active = []
        self.served = 0.0
        self.shortfall = 0.0
        self.peak = 0.0
        self.energy_cost = 0.0
        self.completed = 0
        self.outcomes = np.zeros(len(episode.sessions))
        self.wanted = float(sum(s.energy for s in episode.sessions))
        self.trace = np.zeros((episode.slots, 4)) if record else None

    @property
    def now(self):
        return self.episode.midnight + self.t * STEP

    @staticmethod
    def laxity(a, now):
        return a.estimated_end - now - max(0.0, a.predicted_energy - a.delivered) / a.max_kw

    @staticmethod
    def tariff(hour):
        return 0.34 if 15 <= hour < 21 else 0.12 if hour < 9 or hour >= 22 else 0.21

    def state(self):
        """Encode current station load, tariff tier, urgency, and flexibility into [0, STATES]."""
        raise NotImplementedError("TODO (成员 3): 实现离散状态编码 Garage.state()。")

    def step(self, action):
        """Execute one 15-minute dispatch step and return `(next_state, reward)`."""
        raise NotImplementedError("TODO (成员 3): 实现功率分配、缺口结算与奖励函数 Garage.step()。")

    def metrics(self):
        return {
            "energy": self.served,
            "shortfall": self.shortfall,
            "peak": self.peak,
            "cost": self.energy_cost,
            "completed": self.completed,
            "target": self.wanted,
            "sessions": len(self.episode.sessions),
        }


def replay(episode, strategy, record=False):
    """Replay a single weekly episode under a fixed action index or tabular policy array."""
    raise NotImplementedError("TODO (成员 3): 实现单测试周回放 replay(episode, strategy, record)。")


def aggregate(values):
    result = {key: sum(row[key] for row in values) for key in values[0] if key not in ("start", "end")}
    result["peak"] = max(row["peak"] for row in values)
    result["mean_episode_peak"] = sum(row["peak"] for row in values) / len(values)
    result["completion_rate"] = result["completed"] / result["sessions"]
    result["completion_energy"] = result["energy"] / result["target"]
    return result


def evaluate(items, policy):
    """Evaluate a dispatch policy across all episodes and return `(totals, per_episode_list)`."""
    raise NotImplementedError("TODO (成员 3): 实现多窗口批量回测 evaluate(items, policy)。")
