"""校验当前 API 骨架所消费的报告字段，不转换单位或阻断合法空数组。"""

from math import isfinite


def numbers(*keys):
    return dict.fromkeys(keys, float)


def nullable_numbers(*keys):
    """为指标保留合法的 null，表示当前数据无法计算该指标。"""
    return dict.fromkeys(keys, float | None)


# 聚类结果在只有一个簇或全部点为噪声时，轮廓系数等指标按约定返回 null。
kmeans_metrics = nullable_numbers("silhouette", "davies_bouldin", "calinski_harabasz")
dbscan_metrics = {"silhouette": float | None, "coverage": float, "n_clusters": int}
profit_metrics = numbers(
    "net_profit_eur", "oracle_capture_ratio", "equivalent_cycles", "profit_per_cycle_eur"
)


def regression(unit):
    return {
        "selected_model": str,
        "models": [
            {
                "model": str,
                **numbers(
                    f"val_mae_{unit}",
                    "val_r2",
                    f"test_mae_{unit}",
                    f"test_rmse_{unit}",
                    "test_r2",
                ),
            }
        ],
    }


REPORT_SHAPES = {
    "profiles": {
        "pca": {"explained_variance_ratio": [float], "total_explained_variance": float},
        "kmeans": {
            "selected_k": int,
            # 调参只使用验证集；测试集指标只在最终选定模型上计算。
            "sweep": [{"k": int, "val_silhouette": float | None}],
            "val": kmeans_metrics,
            "test": kmeans_metrics,
        },
        "dbscan": {
            "selected_eps": float,
            "selected_min_samples": int,
            "val": dbscan_metrics,
            "test": {**dbscan_metrics, "noise_days": int},
        },
        "cluster_profiles_test": [
            {
                "cluster_id": int,
                "name": str,
                "test_days": int,
                **numbers(
                    "weekend_share",
                    "mean_load_mw",
                    "mean_renewable_mw",
                    "mean_price_eur_mwh",
                    "daily_price_spread_eur_mwh",
                ),
            }
        ],
        "scatter_test": [
            {"date": str, **numbers("pc1", "pc2"), "kmeans_cluster": int, "dbscan_cluster": int}
        ],
    },
    "prediction": {
        "high_price_classification": {
            "selected_model": str,
            "selected_threshold": float,
            "models": [
                {
                    "model": str,
                    **numbers(
                        "val_auc",
                        "val_ap",
                        "val_f1",
                        "test_auc",
                        "test_ap",
                        "test_f1",
                        "test_brier",
                    ),
                }
            ],
        },
        "price_regression": regression("eur_mwh"),
        "net_load_regression": regression("mw"),
        "sample_week_price_forecast": [{"timestamp": str, **numbers("actual_price", "predicted_price")}],
    },
    "dispatch": {
        "recommended_algorithm": str,
        **numbers("recommended_gain_vs_fixed_tou_pct", "recommended_gain_vs_threshold_pct"),
        "lp_oracle_upper_bound": numbers("val_net_profit_eur", "test_net_profit_eur"),
        "strategies": [{"strategy": str, "category": str, "val": profit_metrics, "test": profit_metrics}],
        "sample_week_trajectory": [
            {
                "timestamp": str,
                "action_id": int,
                **numbers(
                    "price_eur_mwh",
                    "soc_before_mwh",
                    "soc_after_mwh",
                ),
            }
        ],
    },
}


def validate_shape(value, shape, path="报告"):
    """保留额外字段，错误路径定位到报告内具体行。"""
    if isinstance(shape, dict) and isinstance(value, dict):
        for key, child in shape.items():
            child_path = f"{path}.{key}"
            if key not in value:
                raise ValueError(f"{child_path} 缺失")
            validate_shape(value[key], child, child_path)
        return
    if isinstance(shape, list) and isinstance(value, list):
        for i, row in enumerate(value):
            validate_shape(row, shape[0], f"{path}[{i}]")
        return
    # 仅允许声明为可空的指标返回 null；非空时沿用相同的有限数值检查。
    if shape == (float | None):
        if value is None:
            return
        shape = float
    if shape is float and type(value) in (int, float) and isfinite(value):
        return
    if shape is not float and type(value) is shape:
        return
    raise ValueError(f"{path} 类型或数值无效")
