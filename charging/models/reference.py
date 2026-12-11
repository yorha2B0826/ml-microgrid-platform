"""Course-aligned supervised benchmark suite & shared evaluation helpers.

Owner: 成员 2（特征工程 + 监督学习）
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def scores(model, values):
    if hasattr(model, "decision_function"):
        return model.decision_function(values)
    return model.predict_proba(values)[:, 1]


def choose_threshold(y, score):
    """Select the classification threshold maximizing F1 on the validation split."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def rate_metrics(y, score, threshold):
    p = score >= threshold
    return {
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "matrix": confusion_matrix(y, p, labels=[False, True]).tolist(),
    }


def regression_metrics(y, predicted):
    return {"mae": float(mean_absolute_error(y, predicted)), "r2": float(r2_score(y, predicted))}


def curve(xs, ys, limit=280):
    ids = np.linspace(0, len(xs) - 1, min(limit, len(xs)), dtype=int)
    return [[round(float(xs[i]), 6), round(float(ys[i]), 6)] for i in ids]


def train_supervised(splits, seed):
    """Train course-aligned baseline classifiers and regressors on the frozen 2019 train split.

    TODO (成员 2):
    1. 使用 input_features 在 2019 训练集上对比课程基础模型：
       多数类基线、线性 SVM、RBF SVM（含 C / gamma 敏感性对照）、决策树、
       Bagging、随机森林、AdaBoost、GBDT、直方图 GBDT；
    2. 在 2020 验证集上选阈值并按 (ROC-AUC, AP) 选型，在 2021 测试集汇总对照表；
    3. 返回 (models_dict, report_dict)，其中 report_dict 至少包含：
       {"selected": str, "rows": [...], "roc": [...], "pr": [...], "positive": {...}, "regression": {...}}。
    """
    raise NotImplementedError("TODO (成员 2): 实现课程模型对照实验 train_supervised。")
