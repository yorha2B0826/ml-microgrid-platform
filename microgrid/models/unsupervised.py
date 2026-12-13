"""使用完整日负荷形态发现运行态。仅训练集参与拟合，验证集负责选参。"""

# 阅读顺序：先看文件末尾的 train_unsupervised_regimes，再按调用顺序看上面的辅助函数。
# 从 scripts/train_pipeline.py 传入两张表：ds 每行是一个小时，daily.features 每行是一个完整日。
# 聚类时，一个点代表一天。每个点的坐标是 (PC1, PC2)，标签是算法分配的簇编号。

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import KDTree
from sklearn.preprocessing import RobustScaler

from microgrid.config import SEED, TEST_YEAR, TRAIN_END_YEAR, VAL_YEAR
from microgrid.data.opsd_loader import GridDataset
from microgrid.features.grid_features import DAILY_FEATURE_NAMES, DailyProfileTable


@dataclass
class UnsupervisedResult:
    """成员 1 模块标准输出契约。"""

    model_bundle: dict  # 训练好的标准化器、PCA 和两个聚类模型，供以后复用
    prev_day_regime_hourly: np.ndarray  # 与原始 CSV 逐小时对齐，供成员 2 预测时使用
    report: dict  # 评价指标、各簇统计和散点坐标，供成员 4 在前端展示


def _kmeans_metrics(points: np.ndarray, labels: np.ndarray) -> dict:
    # points[i] 是第 i 天的二维坐标，labels[i] 是该天的簇编号。
    # 例如 labels = [0, 0, 1, 1]，去重后有 2 个簇，样本总数为 4。
    # 这些指标要求 2 ≤ 簇数 < 样本数。只有一个簇或每个点各自成簇时，返回 None。
    if not 2 <= np.unique(labels).size < len(labels):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {
        # 轮廓系数（越大越好）：一个点和同簇的点有多近，和最近的其他簇有多远？
        "silhouette": float(silhouette_score(points, labels)),
        # DB 指数（越小越好）：比较簇内的分散程度与簇中心之间的距离。
        "davies_bouldin": float(davies_bouldin_score(points, labels)),
        # CH 指数（越大越好）：衡量簇间差异相对于簇内差异有多大。
        "calinski_harabasz": float(calinski_harabasz_score(points, labels)),
    }


def _select_kmeans(train: np.ndarray, val: np.ndarray) -> tuple[KMeans, dict]:
    # K 表示想把用电日分成几类。sweep 记录每个 K 的验证成绩，方便画调参曲线。
    sweep = []
    best_model = None
    # 轮廓系数可能为负，用负无穷作为起点，确保第一个有效分数能被选中。
    best_score = -np.inf
    for k in (2, 3, 4, 5):
        # 每个 K 尝试 20 组初始中心，保留训练集簇内平方和最小的一组。固定随机种子方便复现。
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(train)
        # predict 把每个验证日分给最近的训练簇中心，中心位置保持固定。
        metrics = _kmeans_metrics(val, model.predict(val))
        score = metrics["silhouette"]
        sweep.append({"k": k, "val_silhouette": score})
        # 选 K 只比较验证集轮廓系数。分数相同时保留先试的、较小的 K。
        if score is not None and score > best_score:
            best_model, best_score, best_metrics = model, score, metrics

    if best_model is None:
        raise ValueError("验证集上没有可计算轮廓系数的 K-Means 模型")
    return best_model, {"selected_k": best_model.n_clusters, "sweep": sweep, "val": best_metrics}


def _map_dbscan(model: DBSCAN, points: np.ndarray) -> np.ndarray:
    """在训练核心点的 eps 范围内取最近核心点的簇，超出范围标为噪声。"""
    # sklearn 的 DBSCAN 没有 predict。这里用训练时找到的核心点给新的一天近似归类。
    # 如果训练时一个核心点都没找到，所有新样本都记为噪声（-1）。
    if not len(model.core_sample_indices_):
        return np.full(len(points), -1, dtype=int)
    # components_ 存放核心点坐标。k=1 表示每个新样本只查最近的一个核心点。
    # 返回的距离和下标都是 (天数, 1) 的二维数组，[:, 0] 取出每一天的第一个结果。
    distances, indices = KDTree(model.components_).query(points, k=1)
    # indices 指向核心点表，labels_ 却对应全部训练日，所以先按核心点的顺序取出标签。
    core_labels = model.labels_[model.core_sample_indices_]
    # np.where(条件, 成立时的值, 不成立时的值)。例如 eps=0.26，距离 0.20 就归类，0.30 则记为 -1。
    return np.where(distances[:, 0] <= model.eps, core_labels[indices[:, 0]], -1)


def _dbscan_metrics(points: np.ndarray, labels: np.ndarray) -> dict:
    # 例如标签 [0, -1, 1, 0] 得到 [True, False, True, True]，覆盖率为 3/4。
    # 轮廓系数只比较已归类的点。噪声点彼此未必相似，把它们算成一个簇会扭曲评分。
    covered = labels != -1
    clusters = len(np.unique(labels[covered]))
    n_covered = int(covered.sum())
    silhouette = None
    if 2 <= clusters < n_covered:
        silhouette = float(silhouette_score(points[covered], labels[covered]))
    return {
        "silhouette": silhouette,
        "coverage": n_covered / len(points),
        "n_clusters": clusters,
        "noise_days": len(points) - n_covered,
    }


def _select_dbscan(train: np.ndarray, val: np.ndarray) -> tuple[DBSCAN, dict]:
    # eps 是邻域半径，min_samples 是成为核心点所需的邻域样本数（含自己）。
    # 参考训练集近邻距离，半径从 0.06 取到 0.40，步长 0.02。
    eps_grid = [i / 100 for i in range(6, 41, 2)]
    sweep = []
    best_model = None
    best_score = -np.inf
    # product 将 18 个半径和 8 个样本数逐一配对，共训练 144 个候选模型。
    for eps, min_samples in product(eps_grid, (5, 10, 15, 20, 25, 30, 40, 50)):
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(train)
        metrics = _dbscan_metrics(val, _map_dbscan(model, val))
        # **metrics 将轮廓系数、覆盖率等字段展开，和本次参数一起保存。
        sweep.append({"eps": eps, "min_samples": min_samples, **metrics})
        # 先跳过覆盖率不足或无法评分的组合，再用乘积兼顾聚类质量和成功归类的天数。
        if metrics["coverage"] < 0.85 or metrics["silhouette"] is None:
            continue
        score = metrics["silhouette"] * metrics["coverage"]
        if score > best_score:
            best_model, best_score, best_metrics = model, score, metrics

    if best_model is None:
        raise ValueError("DBSCAN 验证集上没有覆盖率达到 85% 且可计算轮廓系数的候选模型")
    return best_model, {
        "selected_eps": best_model.eps,
        "selected_min_samples": best_model.min_samples,
        "val": best_metrics,
        "sweep": sweep,
    }


def _previous_regimes(daily: DailyProfileTable, labels: np.ndarray, n_hours: int) -> np.ndarray:
    """先写入前一个完整日的标签，再更新当日状态。首个完整日结束前用 -1。"""
    # day_keys 只含有 24 条小时记录的日期，zip 把每个日期和它的 K-Means 标签配对。
    by_day = dict(zip(daily.day_keys, labels, strict=True))
    hourly = np.full(n_hours, -1, dtype=int)
    previous = -1
    for day in sorted(daily.day_groups):
        # 例如周一的标签是 1，周二的标签是 0。周二每小时都要填 1，
        # 因为在周二早上还看不到周二一整天的用电曲线。周三才能用周二的 0。
        hourly[daily.day_groups[day]] = previous
        # day_groups 还包含不完整日。遇到这种日期就沿用上一次的标签。
        previous = by_day.get(day, previous)
    return hourly


def _test_profiles(
    ds: GridDataset,
    daily: DailyProfileTable,
    test_days: np.ndarray,
    points: np.ndarray,
    k_labels: np.ndarray,
    db_labels: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """只在聚类后引入星期、风光出力和电价，解释测试集各簇。"""
    # 从“第几个完整日”找到日期，再查回原始小时记录。hours 的每一行有 24 个行号。
    dates = [daily.day_keys[i] for i in test_days]
    hours = np.array([daily.day_groups[day] for day in dates])
    # 同一天只需查第一个小时的星期编号。周一为 0，周六、周日分别为 5、6。
    weekend = ds.weekdays[hours[:, 0]] >= 5
    load = ds.load_mw[hours]
    price = ds.price_eur_mwh[hours]
    # 每一天生成一个前端散点。两种算法共享坐标，前端可以切换用哪组标签着色。
    scatter = [
        {
            "date": day,
            "pc1": float(points[i, 0]),
            "pc2": float(points[i, 1]),
            "kmeans_cluster": int(k_labels[i]),
            "dbscan_cluster": int(db_labels[i]),
            "is_weekend": bool(weekend[i]),
            "mean_load_mw": float(load[i].mean()),
            "mean_price_eur_mwh": float(price[i].mean()),
        }
        for i, day in enumerate(dates)
    ]

    profiles = []
    # 第 0 列是（白天平均负荷 - 凌晨平均负荷）/ 日均负荷，用它解释各簇的用电差异。
    ramp = daily.features[test_days, 0]
    for cluster in np.unique(k_labels):
        # mask 只选出当前簇的日期。布尔值求均值时 True 算 1，故 weekend[mask].mean() 是周末占比。
        mask = k_labels == cluster
        profiles.append({
            "cluster_id": int(cluster),
            "name": f"簇 {cluster}（平均昼夜负荷差占日均负荷 {ramp[mask].mean():.1%}）",
            "test_days": int(mask.sum()),
            "weekend_share": float(weekend[mask].mean()),
            "mean_load_mw": float(load[mask].mean()),
            "mean_renewable_mw": float(ds.renewable_mw[hours[mask]].mean()),
            "mean_price_eur_mwh": float(price[mask].mean()),
            # axis=1 表示沿每行的 24 个小时求最高价与最低价之差，再对各天取平均。
            "daily_price_spread_eur_mwh": float(np.ptp(price[mask], axis=1).mean()),
        })
    return profiles, scatter


def train_unsupervised_regimes(ds: GridDataset, daily: DailyProfileTable) -> UnsupervisedResult:
    """在 2015–2018 年拟合，2019 年选参，冻结两个模型后评估 2020 年。"""
    # 第 1 步：按年份划分完整日。daily.features 的三列来自 grid_features.py 中的
    # build_daily_profiles，依次是昼夜负荷差比、昼晚负荷差比、白天均值与日均负荷之比。
    # train_days 和 val_days 是布尔数组。flatnonzero 返回具体行号，方便后面查回测试日期。
    train_days = daily.day_years <= TRAIN_END_YEAR
    val_days = daily.day_years == VAL_YEAR
    test_days = np.flatnonzero(daily.day_years == TEST_YEAR)
    if train_days.sum() < 5 or not val_days.any() or not len(test_days):
        raise ValueError("运行态训练需要至少 5 个完整训练日和非空的验证集、测试集")

    # 第 2 步：fit 从训练集学习每列的中位数和四分位距，transform 用它们做缩放。
    # 每列的计算方式为 (原值 - 中位数) / (第 75 百分位数 - 第 25 百分位数)。
    scaler = RobustScaler().fit(daily.features[train_days])
    train_scaled = scaler.transform(daily.features[train_days])

    # 第 3 步：PCA 在训练集上找出两个主成分，把每天的 3 个特征变成 2 个坐标。
    # 验证集也用训练时的缩放参数和投影方向，这样两组点才能在同一张图上比较距离。
    pca = PCA(n_components=2, svd_solver="full").fit(train_scaled)
    train = pca.transform(train_scaled)
    val = pca.transform(scaler.transform(daily.features[val_days]))

    # 第 4 步：两种算法分别选参。每个函数都返回选中的模型和验证结果。
    kmeans, k_report = _select_kmeans(train, val)
    dbscan, db_report = _select_dbscan(train, val)

    # 第 5 步：模型已固定。把全部完整日投影到同一坐标系，只取测试日计算最终成绩。
    # K-Means 为所有完整日提供运行态，DBSCAN 的噪声不进入下游特征。
    points = pca.transform(scaler.transform(daily.features))
    labels = kmeans.predict(points)
    test = points[test_days]
    k_test = labels[test_days]
    db_test = _map_dbscan(dbscan, test)
    k_report["test"] = _kmeans_metrics(test, k_test)
    db_report["test"] = _dbscan_metrics(test, db_test)
    profiles, scatter = _test_profiles(ds, daily, test_days, test, k_test, db_test)

    # 第 6 步：训练脚本把模型和逐小时标签存到 unsupervised.joblib，把 report 写入 profiles.json。
    return UnsupervisedResult(
        model_bundle={"scaler": scaler, "pca": pca, "kmeans": kmeans, "dbscan": dbscan},
        prev_day_regime_hourly=_previous_regimes(daily, labels, ds.n_hours),
        report={
            "is_mock": False,
            "feature_names": DAILY_FEATURE_NAMES,
            "pca": {
                # 两个数分别表示 PC1、PC2 解释的训练集方差比例，相加后与 95% 的目标比较。
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "total_explained_variance": float(pca.explained_variance_ratio_.sum()),
            },
            "kmeans": k_report,
            "dbscan": db_report,
            "cluster_profiles_test": profiles,
            "scatter_test": scatter,
        },
    )
