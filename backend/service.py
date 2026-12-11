"""应用服务层：自动衔接真实数据集与 Mock 占位，支持 4 人并行开发与一键切换真实模型。

负责人：成员 4（全栈工程与可视化部署）

并行开发机制：
1. `/api/dataset` 始终直接读取 `data/raw/opsd_dk1_hourly.csv` 的真实统计数据；
2. 当成员 1/2/3 尚未产出 `artifacts/reports/*.json` 或 `artifacts/models/*.joblib` 时，
   自动返回严格符合 `docs/API_SPEC.md` 的 Mock 占位响应，前端可立即联调图表与交互；
3. 当真实报告与 joblib 模型落盘后，自动无缝切换为真实实验结果与实时策略推理。
"""

from __future__ import annotations

from microgrid.artifacts import load_model, load_report
from microgrid.backtest.bess_env import ACTION_MW, ACTION_NAMES
from microgrid.config import MODELS, REPORTS
from microgrid.data.opsd_loader import load_opsd_dk1
from microgrid.models.rl_arbitrage import encode_rl_state


def _mock_profiles() -> dict:
    """等待成员 1 交付 artifacts/reports/profiles.json 期间的占位数据。"""
    return {
        "is_mock": True,
        "feature_names": ["day_night_ramp_ratio", "day_evening_diff_ratio", "daytime_load_share"],
        "pca": {"explained_variance_ratio": [0.78, 0.21], "total_explained_variance": 0.99},
        "kmeans": {
            "selected_k": 2,
            "sweep": [
                {"k": 2, "val_silhouette": 0.60, "test_silhouette": 0.56},
                {"k": 3, "val_silhouette": 0.44, "test_silhouette": 0.41},
            ],
            "val": {"silhouette": 0.60, "davies_bouldin": 0.55, "calinski_harabasz": 780.0},
            "test": {"silhouette": 0.56, "davies_bouldin": 0.61, "calinski_harabasz": 540.0},
        },
        "dbscan": {
            "selected_eps": 0.22,
            "selected_min_samples": 30,
            "val": {"silhouette": 0.65, "coverage": 0.89, "n_clusters": 2},
            "test": {"silhouette": 0.62, "coverage": 0.88, "n_clusters": 2, "noise_days": 31},
        },
        "cluster_profiles_test": [
            {
                "cluster_id": 0,
                "name": "工商业高爬坡运行日（Mock 示例）",
                "test_days": 172,
                "weekend_share": 0.0,
                "mean_load_mw": 2477.0,
                "mean_renewable_mw": 1650.0,
                "mean_price_eur_mwh": 27.7,
                "daily_price_spread_eur_mwh": 30.8,
            },
            {
                "cluster_id": 1,
                "name": "周末/公共假期平缓日（Mock 示例）",
                "test_days": 100,
                "weekend_share": 0.77,
                "mean_load_mw": 2185.0,
                "mean_renewable_mw": 1590.0,
                "mean_price_eur_mwh": 17.5,
                "daily_price_spread_eur_mwh": 25.0,
            },
        ],
        "scatter_test": [
            {"date": "2020-01-06", "pc1": 0.9, "pc2": 0.1, "kmeans_cluster": 0, "dbscan_cluster": 0, "is_weekend": False, "mean_load_mw": 2510.0, "mean_price_eur_mwh": 29.4},
            {"date": "2020-01-11", "pc1": -1.2, "pc2": -0.2, "kmeans_cluster": 1, "dbscan_cluster": 1, "is_weekend": True, "mean_load_mw": 2120.0, "mean_price_eur_mwh": 16.2},
        ],
    }


def _mock_prediction() -> dict:
    """等待成员 2 交付 artifacts/reports/prediction.json 期间的占位数据。"""
    return {
        "is_mock": True,
        "high_price_classification": {
            "selected_model": "HistGBDT（Mock 示例）",
            "selected_threshold": 0.48,
            "models": [
                {"model": "Dummy 基线", "val_auc": 0.50, "val_ap": 0.24, "val_f1": 0.39, "test_auc": 0.50, "test_ap": 0.26, "test_f1": 0.00, "test_brier": 0.193},
                {"model": "Logistic 回归", "val_auc": 0.97, "val_ap": 0.93, "val_f1": 0.86, "test_auc": 0.97, "test_ap": 0.93, "test_f1": 0.87, "test_brier": 0.052},
                {"model": "HistGBDT（Mock 示例）", "val_auc": 0.975, "val_ap": 0.932, "val_f1": 0.857, "test_auc": 0.972, "test_ap": 0.935, "test_f1": 0.855, "test_brier": 0.054},
            ],
        },
        "price_regression": {
            "selected_model": "HistGBDT 回归（Mock 示例）",
            "models": [
                {"model": "Dummy 基线", "val_mae_eur_mwh": 11.7, "val_r2": -0.32, "test_mae_eur_mwh": 14.2, "test_rmse_eur_mwh": 17.9, "test_r2": -0.29},
                {"model": "Ridge 线性回归", "val_mae_eur_mwh": 2.3, "val_r2": 0.92, "test_mae_eur_mwh": 2.7, "test_rmse_eur_mwh": 4.7, "test_r2": 0.91},
                {"model": "HistGBDT 回归（Mock 示例）", "val_mae_eur_mwh": 2.2, "val_r2": 0.928, "test_mae_eur_mwh": 2.5, "test_rmse_eur_mwh": 4.6, "test_r2": 0.916},
            ],
        },
        "net_load_regression": {
            "selected_model": "HistGBDT 回归（Mock 示例）",
            "models": [
                {"model": "Dummy 基线", "val_mae_mw": 836.0, "val_r2": -0.02, "test_mae_mw": 884.0, "test_rmse_mw": 1066.0, "test_r2": -0.03},
                {"model": "HistGBDT 回归（Mock 示例）", "val_mae_mw": 98.0, "val_r2": 0.980, "test_mae_mw": 115.0, "test_rmse_mw": 168.0, "test_r2": 0.974},
            ],
        },
        "sample_week_price_forecast": [
            {"timestamp": "2020-09-24T00:00:00+0200", "actual_price": 18.5, "predicted_price": 19.2},
            {"timestamp": "2020-09-24T08:00:00+0200", "actual_price": 46.2, "predicted_price": 44.8},
            {"timestamp": "2020-09-24T19:00:00+0200", "actual_price": 52.1, "predicted_price": 50.6},
        ],
    }


def _mock_dispatch() -> dict:
    """等待成员 3 交付 artifacts/reports/dispatch.json 期间的占位数据。"""
    return {
        "is_mock": True,
        "recommended_algorithm": "Q-learning（Mock 示例）",
        "recommended_gain_vs_fixed_tou_pct": 40.0,
        "recommended_gain_vs_threshold_pct": 72.0,
        "lp_oracle_upper_bound": {"val_net_profit_eur": 10183.0, "test_net_profit_eur": 9254.0},
        "strategies": [
            {
                "strategy": "无储能静置",
                "category": "baseline",
                "val": {"net_profit_eur": 0.0, "oracle_capture_ratio": 0.0, "equivalent_cycles": 0.0, "profit_per_cycle_eur": 0.0},
                "test": {"net_profit_eur": 0.0, "oracle_capture_ratio": 0.0, "equivalent_cycles": 0.0, "profit_per_cycle_eur": 0.0},
            },
            {
                "strategy": "均值阈值规则",
                "category": "baseline",
                "val": {"net_profit_eur": 4071.0, "oracle_capture_ratio": 0.400, "equivalent_cycles": 240.0, "profit_per_cycle_eur": 16.96},
                "test": {"net_profit_eur": 2944.0, "oracle_capture_ratio": 0.318, "equivalent_cycles": 190.6, "profit_per_cycle_eur": 15.44},
            },
            {
                "strategy": "固定定时充放",
                "category": "baseline",
                "val": {"net_profit_eur": 5021.0, "oracle_capture_ratio": 0.493, "equivalent_cycles": 350.0, "profit_per_cycle_eur": 14.35},
                "test": {"net_profit_eur": 3615.0, "oracle_capture_ratio": 0.391, "equivalent_cycles": 262.2, "profit_per_cycle_eur": 13.79},
            },
            {
                "strategy": "Q-learning（Mock 示例）",
                "category": "rl",
                "val": {"net_profit_eur": 6099.0, "oracle_capture_ratio": 0.599, "equivalent_cycles": 300.0, "profit_per_cycle_eur": 20.33},
                "test": {"net_profit_eur": 5075.0, "oracle_capture_ratio": 0.549, "equivalent_cycles": 224.9, "profit_per_cycle_eur": 22.57},
            },
        ],
        "sample_week_trajectory": [
            {"timestamp": "2020-07-05T03:00:00+0200", "price_eur_mwh": -12.5, "pred_mean_24h_eur_mwh": 24.0, "action": "充电 (+0.5 MW)", "action_id": 0, "soc_before_mwh": 0.5, "soc_after_mwh": 0.975, "step_cashflow_eur": 5.25, "cum_profit_eur": 5.25},
            {"timestamp": "2020-07-05T19:00:00+0200", "price_eur_mwh": 58.0, "pred_mean_24h_eur_mwh": 26.0, "action": "放电 (-0.5 MW)", "action_id": 2, "soc_before_mwh": 1.8, "soc_after_mwh": 1.274, "step_cashflow_eur": 28.0, "cum_profit_eur": 33.25},
        ],
    }


class MicrogridService:
    """核心服务类：优先加载真实报告与 joblib 工件，缺失时自动回退至 Mock。"""

    def __init__(self) -> None:
        ds = load_opsd_dk1()
        self.dataset = load_report("dataset") if (REPORTS / "dataset.json").exists() else ds.summary()
        self.profiles = load_report("profiles") if (REPORTS / "profiles.json").exists() else _mock_profiles()
        self.prediction = load_report("prediction") if (REPORTS / "prediction.json").exists() else _mock_prediction()
        self.dispatch = load_report("dispatch") if (REPORTS / "dispatch.json").exists() else _mock_dispatch()
        self.rl_bundle = load_model("dispatch") if (MODELS / "dispatch.joblib").exists() else None

    def simulate_dispatch(self, req) -> dict:
        if self.rl_bundle is None:
            # TODO (成员 4): 当成员 3 产出 artifacts/models/dispatch.joblib 后将自动切换为真实 RL 策略查表。
            ref = 0.65 * req.pred_mean_24h_eur_mwh + 0.35 * req.roll_mean_24h_eur_mwh
            if req.price_now_eur_mwh <= ref - 5.0 and req.soc_mwh < 1.9:
                action_id = 0
            elif req.price_now_eur_mwh >= ref + 5.0 and req.soc_mwh > 0.1:
                action_id = 2
            else:
                action_id = 1
            return {
                "is_mock": True,
                "algorithm": req.algorithm or "Mock 价差启发式",
                "state_id": -1,
                "action_id": action_id,
                "action_name": ACTION_NAMES[action_id],
                "power_mw": ACTION_MW[action_id],
            }

        algo = req.algorithm or self.rl_bundle["recommended_algorithm"]
        policies = self.rl_bundle["policies"]
        if algo not in policies:
            raise ValueError(f"不支持的策略算法: {algo}")
        state_id = encode_rl_state(
            soc_mwh=req.soc_mwh,
            hour=req.hour,
            price_now=req.price_now_eur_mwh,
            roll_mean_24h=req.roll_mean_24h_eur_mwh,
            pred_mean_6h=req.pred_mean_6h_eur_mwh,
            pred_mean_24h=req.pred_mean_24h_eur_mwh,
        )
        action_id = int(policies[algo][state_id])
        return {
            "is_mock": False,
            "algorithm": algo,
            "state_id": state_id,
            "action_id": action_id,
            "action_name": ACTION_NAMES[action_id],
            "power_mw": ACTION_MW[action_id],
        }
