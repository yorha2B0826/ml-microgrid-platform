"""Stage 2 (Supervised): Expanding-window arrival-time prediction for short-stay & demand.

Owner: 成员 2（特征工程 + 监督学习）

目标产物契约：
- 模型文件：artifacts/models/supervised.joblib（供后端 /api/prediction/session 与成员 3 调度回测调用）
- 报告文件：artifacts/reports/prediction.json
    {
        "selected": str,
        "validation": {"frozen": ..., "rolling": ..., "rolling_context": ...},
        "test": {"frozen": ..., "same_history": ..., "optimized": ...},
        "folds": [{"month": str, "train": int, "validation": int, "fast": int, "metrics": ...}],
        "groups": {"ac": {"sessions": int, ...}, "dc": {"sessions": int, ...}},
        "positive_rate": float,
        "threshold": float,
        "roc": [[fpr, tpr], ...],
        "pr": [[recall, precision], ...],
        "course_models": [...],
        "course_selected": str,
    }
- 预测明细：data/features/test_session_predictions.csv
"""

import numpy as np

DEFAULT_THRESHOLD = 0.5


def labels(rows):
    """Binary classification target: short stay (duration <= 2 hours)."""
    return np.array([s.duration <= 2 for s in rows])


def target(rows, name):
    """Extract continuous regression target (`energy` in kWh or `duration` in hours)."""
    return np.array([getattr(s, name) for s in rows])


def fit_arrival(rows, seed, context=True):
    """Fit arrival-time short-stay classifier, energy regressor, and duration regressor.

    TODO (成员 2):
    - 当 context=False 时使用 input_features 拟合基线模型；
    - 当 context=True 时使用 context_features 拟合优化模型（可引入时间衰减权重与梯度提升集成）；
    - 返回可被 joblib 序列化的模型字典，至少包含 `context` 与 `threshold` 键。
    """
    raise NotImplementedError("TODO (成员 2): 实现到站预测模型训练 fit_arrival。")


def predict(rows, model):
    """Predict `(energy_kwh, duration_hours, short_stay_score)` for each session.

    TODO (成员 2): 返回 shape 为 (len(rows), 3) 的 ndarray，依次对应预测电量(>=0)、
    预测停留时长([0.25, 168])与短停概率分数。
    """
    raise NotImplementedError("TODO (成员 2): 实现批量推理接口 predict。")


def policy_inputs(rows, model, raw=None):
    """Convert raw predictions into causal RL dispatch inputs `(kwh, hours, urgent_flag)`.

    TODO (成员 2): 按 model['threshold'] 将第 3 列短停概率转为 0/1 紧急标记。
    """
    raise NotImplementedError("TODO (成员 2): 实现供成员 3 调度使用的 policy_inputs。")


def evaluate(rows, predicted, threshold):
    """Compute classification, energy regression, and duration regression metrics."""
    raise NotImplementedError("TODO (成员 2): 实现监督评估函数 evaluate。")


def run_supervised(splits, seed):
    """Run course benchmark + 2020 expanding-window validation + 2021 holdout test.

    TODO (成员 2):
    1. 调用 reference.train_supervised 获取课程对照模型表；
    2. 在 2020 年按月扩展窗口（严格使用 available_before(history, start)）评估
       frozen / rolling / rolling_context，并用 2020 逐月样本外分数选定分类阈值；
    3. 在 2019+2020 历史数据上拟合最终部署模型 deploy 与同历史无新特征基线 same_history；
    4. 在 2021 测试集及 AC/DC 分桩型子集上评估，返回 `(deploy, report_dict, test_predictions)`。
    """
    raise NotImplementedError("TODO (成员 2): 实现监督学习全流程 run_supervised。")


def prequential_policy_input(rows, seed):
    """Generate leak-free 2019 out-of-sample arrival predictions for RL training (Member 3).

    TODO (成员 2): 按月使用 available_before(rows, start)（前序不少于 1,000 条）拟合预测器，
    返回 `(retained_sessions, policy_input_array)`。
    """
    raise NotImplementedError("TODO (成员 2): 实现逐月样本外预测生成 prequential_policy_input。")
