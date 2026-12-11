"""成员 1 TODO：无监督学习 —— PCA 降维 + K-Means / DBSCAN 电网日负荷运行态发现。

负责人：成员 1（无监督学习工程师）
输入：
- `ds`: `microgrid.data.opsd_loader.GridDataset`
- `daily`: `microgrid.features.grid_features.DailyProfileTable`（纯连续日负荷爬坡/峰谷比值特征）
产出工件：
- `artifacts/reports/profiles.json`（严格符合 docs/API_SPEC.md）
- `artifacts/models/unsupervised.joblib`（包含 scaler, pca, kmeans, dbscan, prev_day_regime_hourly）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microgrid.data.opsd_loader import GridDataset
from microgrid.features.grid_features import DailyProfileTable


@dataclass
class UnsupervisedResult:
    """成员 1 模块标准输出契约。"""

    model_bundle: dict
    prev_day_regime_hourly: np.ndarray
    report: dict


def train_unsupervised_regimes(
    ds: GridDataset,
    daily: DailyProfileTable,
) -> UnsupervisedResult:
    """在训练集（2015-2018）拟合 PCA+K-Means+DBSCAN，验证集选超参，测试集冻结评估。

    TODO (成员 1):
    1. 仅在训练集（`daily.day_years <= 2018`）拟合 `RobustScaler` 与 `PCA(n_components=2)`；
    2. K-Means 扫描 `k in (2, 3, 4, 5)`，按 2019 验证集 Silhouette 选最佳 k，并计算测试集 Silhouette / DB / CH；
    3. DBSCAN 在 2019 验证集网格搜索 `(eps, min_samples)`（约束覆盖率 >= 85%，按 `silhouette * coverage` 选优），
       使用训练集核心点 KDTree 映射到验证/测试集（严禁在测试集重新 fit）；
    4. 汇总 2020 测试集各簇业务画像（周末占比、均负荷、新能源均值、均电价、日内价差）；
    5. 构造严格因果的 `prev_day_regime_hourly`（每小时仅使用前一个完整运行日的聚类标签），供成员 2 使用。
    """
    raise NotImplementedError("TODO (成员 1): 请实现 PCA + K-Means + DBSCAN 电网日负荷运行态发现模块。")
