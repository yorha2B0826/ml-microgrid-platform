"""Stage 1 (Unsupervised): PCA + Market Regime Clustering (K-Means / Hierarchical / DBSCAN / GMM).

Owner: Member 1 (数据底座 + 无监督学习)

成员 1：用每日宏观特征做 PCA 和聚类，识别沪深 300 的市场状态。

一行代表一个交易日。调用方先去掉滚动窗口尚未填满的日期，再按时间切分；
fit 只接收训练期，predict 和 evaluate 可接收后续日期。
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin_min, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RegimeMethod = Literal["kmeans", "hierarchical", "dbscan", "gmm"]

# 固定输入列及顺序。日期用于对齐结果，原始行情用于展示，只有下面九列参与聚类。
FEATURE_COLUMNS = [
    "rolling_vol_20d",
    "rolling_vol_60d",
    "trend_slope_20d",
    "trend_slope_60d",
    "amount_pct_60d",
    "market_breadth",
    "market_breadth_5d",
    "drawdown_60d",
    "index_ret_20d",
]


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    """从行情表里选出模型要用的 9 列，并检查每一列的数据。"""
    features = frame[FEATURE_COLUMNS]
    features = features.astype(float)

    if features.empty:
        raise ValueError("特征表里没有交易日。")

    for column in FEATURE_COLUMNS:
        values = features[column]
        if values.isna().any():
            raise ValueError(f"{column} 有缺失值，请先检查滚动窗口的预热期。")
        if np.isinf(values).any():
            raise ValueError(f"{column} 有无穷大，请检查这一列的计算结果。")

    return features


def _risk_score(standardized: np.ndarray) -> np.ndarray:
    """给每个交易日算一个风险分，方便后面比较各组的平均风险。"""
    # 每行是一天。给标准化后的数据加上列名，就能按名称取出指标。
    features = pd.DataFrame(standardized, columns=FEATURE_COLUMNS)

    volatility_20d = features["rolling_vol_20d"]
    volatility_60d = features["rolling_vol_60d"]
    average_volatility = (volatility_20d + volatility_60d) / 2

    trend_20d = features["trend_slope_20d"]
    trend_60d = features["trend_slope_60d"]
    average_trend = (trend_20d + trend_60d) / 2

    # 从波动分开始。上涨趋势越强，风险分越低。
    risk_score = average_volatility - average_trend

    # 回撤越深，drawdown_60d 越小。减去这个值，回撤深的日子得分就更高。
    drawdown = features["drawdown_60d"]
    risk_score = risk_score - drawdown
    return risk_score.to_numpy()


def _silhouette(points: np.ndarray, labels: np.ndarray) -> float | None:
    """计算轮廓系数；无法计算时返回 None。"""
    sample_count = len(labels)        # 一共有多少个样本
    cluster_count = len(set(labels))  # 一共有多少个不同的组

    # 情况一：至少要有两组，才能比较组与组之间的距离。
    if cluster_count < 2:
        return None

    # 情况二：每个样本都单独一组，无法比较同组样本的距离。
    if cluster_count == sample_count:
        return None

    score = silhouette_score(points, labels)
    return float(score)


class MarketRegimeDetector:
    """Unsupervised market regime detector combining PCA projection (Chapter 4.2) with
    K-Means / Hierarchical / DBSCAN / GMM clustering (Chapter 4.1).

    状态编码与下游一致：0 低波慢牛，1 高波震荡，2 恐慌下跌。
    """

    def __init__(
        self,
        method: RegimeMethod = "kmeans",
        n_regimes: int = 3,
        random_state: int = 42,
        *,
        eps: float = 0.4,
        min_samples: int = 5,
    ) -> None:
        if n_regimes != 3:
            raise ValueError("项目约定输出三个市场状态。")
        self.method = method
        self.n_regimes = n_regimes
        self.random_state = random_state
        # DBSCAN 的邻域半径（二维 PCA 空间）和形成核心点所需的最小样本数。
        self.eps = eps
        self.min_samples = min_samples
        self.scaler = None
        self.pca = None
        self.model = None

    def fit(self, macro_features: pd.DataFrame) -> "MarketRegimeDetector":
        """Fit StandardScaler + PCA + clustering model strictly on in-sample macro features.

        在训练期学习标准化参数、PCA 方向、聚类模型和状态映射。
        """
        features = _features(macro_features)
        if len(features.drop_duplicates()) < 3:
            raise ValueError("训练至少需要三个不同的交易日特征向量。")

        # 1. 各特征的单位不同。先统一尺度，再取前两个主成分用于聚类和绘图。
        scaler = StandardScaler().fit(features)
        standardized = scaler.transform(features)
        pca = PCA(n_components=2, svd_solver="full")
        points = pca.fit_transform(standardized)

        # 2. 每次训练一种算法。对比实验时，为不同算法分别创建实例。
        if self.method == "kmeans":
            model = KMeans(n_clusters=3, n_init=20, random_state=self.random_state)
        elif self.method == "hierarchical":
            model = AgglomerativeClustering(n_clusters=3, linkage="ward")
        elif self.method == "dbscan":
            model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        elif self.method == "gmm":
            model = GaussianMixture(n_components=3, random_state=self.random_state)
        else:
            raise ValueError(f"未知聚类方法：{self.method}")
        labels = model.fit_predict(points)

        # 3. 先算每天的风险，再看每个组的平均风险。
        daily_risk = _risk_score(standardized)
        days = pd.DataFrame({"cluster": labels, "risk": daily_risk})
        grouped_days = days[days["cluster"] >= 0]  # 跳过 DBSCAN 标为 -1 的噪声日
        average_risk = grouped_days.groupby("cluster")["risk"].mean()

        # 两条分界线把训练期每天的风险分成低、中、高三档，供 DBSCAN 使用。
        thresholds = np.quantile(daily_risk, [1 / 3, 2 / 3])
        mapping = {}
        if len(average_risk) == 3:
            # 把三个组按平均风险从低到高排列，再给它们固定的状态编号。
            groups = average_risk.sort_values(kind="stable").index
            mapping[groups[0]] = 0  # 风险最低的组：低波慢牛
            mapping[groups[1]] = 1  # 风险居中的组：高波震荡
            mapping[groups[2]] = 2  # 风险最高的组：恐慌下跌
        elif self.method == "dbscan":
            # DBSCAN 找到的组数可能不是三个，此时看每组的平均风险落在哪一档。
            low_cutoff, high_cutoff = thresholds
            for group, score in average_risk.items():
                if score < low_cutoff:
                    mapping[group] = 0
                elif score < high_cutoff:
                    mapping[group] = 1
                else:
                    mapping[group] = 2
        else:
            raise ValueError("训练数据未形成三个不同的簇。")

        # 保存训练结果，之后判断新交易日时继续使用。
        self.scaler = scaler
        self.pca = pca
        self.model = model
        self.cluster_to_regime_ = mapping
        self.risk_thresholds_ = thresholds
        self.training_points_ = points
        self.training_labels_ = labels
        return self

    def _standardize(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("请先用训练期数据调用 fit。")
        return self.scaler.transform(_features(frame))

    def transform_pca_2d(self, macro_features: pd.DataFrame) -> np.ndarray:
        """Project macro features into 2D PCA coordinates for frontend scatter visualization.

        返回与输入行一一对应的二维坐标；沿用训练期坐标轴。
        """
        standardized = self._standardize(macro_features)
        return self.pca.transform(standardized)

    def _cluster_labels(self, points: np.ndarray) -> np.ndarray:
        if self.method == "hierarchical":
            # 层次聚类没有 predict。新交易日沿用离它最近的训练样本的簇号。
            nearest, _ = pairwise_distances_argmin_min(points, self.training_points_)
            return self.training_labels_[nearest]
        if self.method == "dbscan":
            # 只在训练核心点的邻域内分配簇号，超出半径保留噪声标记 -1。
            core = self.model.core_sample_indices_
            if not len(core):
                return np.full(len(points), -1, dtype=int)
            nearest, distances = pairwise_distances_argmin_min(points, self.training_points_[core])
            return np.where(distances <= self.model.eps, self.training_labels_[core[nearest]], -1)
        return self.model.predict(points)

    def _classify(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        standardized = self._standardize(frame)
        points = self.pca.transform(standardized)
        labels = self._cluster_labels(points)
        states = np.array([self.cluster_to_regime_.get(label, -1) for label in labels])
        # 下游需要 0/1/2。噪声日用当天风险分回退到训练期的三档，并单独统计噪声率。
        noise = labels == -1
        if noise.any():
            states[noise] = np.digitize(_risk_score(standardized[noise]), self.risk_thresholds_)
        return points, labels, states

    def predict(self, macro_features: pd.DataFrame) -> np.ndarray:
        """Predict discrete regime IDs (0=Low-Vol Bull, 1=High-Vol Choppy, 2=Panic Bear).

        返回每个交易日的经济状态编号，保持输入顺序。
        """
        _, _, states = self._classify(macro_features)
        return states

    def compute_elbow_curve(
        self, macro_features: pd.DataFrame, k_range: range = range(2, 8)
    ) -> list[dict[str, float | None]]:
        """Compute SSE elbow curve and Silhouette scores across candidate K values.

        在训练期的 PCA 坐标上比较不同 K 的簇内平方和与轮廓系数。
        """
        points = self.transform_pca_2d(macro_features)
        curve = []
        for k in k_range:
            if 2 <= k < len(points):
                candidate = KMeans(n_clusters=k, n_init=20, random_state=self.random_state)
                labels = candidate.fit_predict(points)
                curve.append(
                    {
                        "k": k,
                        "sse": float(candidate.inertia_),
                        "silhouette": _silhouette(points, labels),
                    }
                )
        return curve

    def evaluate(
        self, macro_features: pd.DataFrame, index_returns: pd.Series
    ) -> dict[str, float | None]:
        """Compute Silhouette Score, average Regime Persistence (days), and per-regime variance.

        评估连续交易日。index_returns 为同行同序的指数日收益率。
        """
        if not macro_features.index.equals(index_returns.index):
            raise ValueError("指数收益率与特征表的行索引必须对齐。")
        if "date" in macro_features:
            dates = pd.to_datetime(macro_features["date"])
            if not dates.is_monotonic_increasing or not dates.is_unique:
                raise ValueError("评估数据需要按日期升序排列，每个日期一行。")
        points, labels, states = self._classify(macro_features)
        assigned = labels >= 0
        # 连续区段数 = 状态切换次数 + 1；交易日总数除以区段数即平均持续期。
        runs = 1 + np.count_nonzero(np.diff(states))
        metrics = {
            "silhouette_score": _silhouette(points[assigned], labels[assigned]),
            "avg_persistence_days": float(len(states) / runs),
            "noise_ratio": float((~assigned).mean()),
        }
        for state in range(self.n_regimes):
            variance = index_returns[states == state].var()
            metrics[f"regime_{state}_return_var"] = float(variance) if pd.notna(variance) else None
        metrics["panic_state_return_var"] = metrics["regime_2_return_var"]
        return metrics
