"""Session feature builders shared across unsupervised and supervised modules.

Owners:
- `input_features`: Shared base (arrival-time calendar + declared inputs, 7 dims)
- `profile_features`: Member 1 (无监督学习：充电会话画像特征)
- `context_features`: Member 2 (监督学习：插枪时刻上下文特征，严禁泄露离场后信息)
"""

import numpy as np

FEATURE_NAMES = [
    "arrival_hour",
    "hour_sin",
    "hour_cos",
    "weekday",
    "weekend",
    "declared_hours",
    "declared_kwh",
    "fast_charge",
    "has_declared_duration",
    "declared_short",
]


def input_features(sessions):
    """Build the 7 baseline arrival-time features available at plug-in."""
    data = []
    for s in sessions:
        phase = s.hour * np.pi / 12
        data.append(
            [
                s.hour,
                np.sin(phase),
                np.cos(phase),
                s.weekday,
                float(s.weekday >= 5),
                s.declared_hours,
                s.declared_energy,
            ]
        )
    return np.asarray(data, dtype=float).reshape(-1, 7)


def profile_features(sessions):
    """Build session-level behavior features for clustering and PCA visualization.

    TODO (成员 1):
    - 基于会话到达时刻（可用周期编码 sin/cos 或小时）、停留时长（如 log1p(duration)）
      与交付电量（如 log1p(energy)）构造画像特征矩阵。
    - 返回 shape 为 (len(sessions), D) 的二维 float ndarray。
    """
    raise NotImplementedError(
        "TODO (成员 1): 实现 profile_features(sessions) 用于无监督聚类与 PCA 投影。"
    )


def context_features(rows):
    """Build arrival-time context features for short-stay classification and demand regression.

    TODO (成员 2):
    - 在 input_features(rows) 的基础上扩展插枪时刻可见的上下文特征，例如：
      fast_charge（交直流桩型，建议放在第 7 列以对齐接口契约）、是否申报停留/电量、
      已申报短停标记、最小物理充电时长等。
    - 严禁使用 departure、duration、actual energy 等离场后才可见的结果字段。
    """
    raise NotImplementedError(
        "TODO (成员 2): 实现 context_features(rows)（严格仅使用插枪时刻可见信息）。"
    )
