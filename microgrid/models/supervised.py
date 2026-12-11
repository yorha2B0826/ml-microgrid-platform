"""成员 2 TODO：监督学习 —— 多任务电力市场预测与上游因果多步电价预测。

负责人：成员 2（监督学习工程师）
输入：
- `ds`: `microgrid.data.opsd_loader.GridDataset`
- `sup`: `microgrid.features.grid_features.SupervisedFeatureTable`
- `mh`: `microgrid.features.grid_features.MultiHorizonFeatureTable`
产出工件：
- `artifacts/reports/prediction.json`（严格符合 docs/API_SPEC.md）
- `artifacts/models/supervised.joblib`（包含最优分类/回归模型及因果 6h/24h 预测数组）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microgrid.data.opsd_loader import GridDataset
from microgrid.features.grid_features import MultiHorizonFeatureTable, SupervisedFeatureTable


@dataclass
class SupervisedResult:
    """成员 2 模块标准输出契约。"""

    model_bundle: dict
    causal_pred_mean_6h: np.ndarray
    causal_pred_mean_24h: np.ndarray
    report: dict


def train_supervised_models(
    ds: GridDataset,
    sup: SupervisedFeatureTable,
    mh: MultiHorizonFeatureTable,
) -> SupervisedResult:
    """完成高电价预警分类、次小时电价/净负荷回归及多步因果电价预测。

    TODO (成员 2):
    1. 任务 2A（高电价尖峰预警二分类）：在 2015-2018 训练、2019 验证调参选最优模型与 F1 阈值、
       train+val 重训后冻结评估 2020 测试集；需对比课程核心算法族：
       Dummy、Logistic、线性 SVM、决策树、Bagging、随机森林、AdaBoost、GBDT、HistGBDT；
    2. 任务 2B（次小时日前电价回归）与任务 2C（次小时净负荷回归）：
       对比 Dummy、Ridge、决策树回归、随机森林回归、HistGBDT 回归，报告 MAE / RMSE / R²；
    3. 按年严格滚动扩展训练因果多步电价预测（2016..2020 每年仅用此前历史年份训练），
       输出 `causal_pred_mean_6h` 与 `causal_pred_mean_24h` 供成员 3 的强化学习状态编码使用。
    """
    raise NotImplementedError("TODO (成员 2): 请实现监督学习多任务对比与因果多步电价预测模块。")
