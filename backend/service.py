"""启动时独立读取真实 CSV、报告及可信本地策略工件。"""

from __future__ import annotations

import json
import logging
from numbers import Integral

import joblib

from backend.report_contract import REPORT_SHAPES, validate_shape
from backend.schemas import DispatchSimRequest
from microgrid.backtest.bess_env import ACTION_MW, ACTION_NAMES
from microgrid.config import EXPECTED_SHA256_PREFIX, MODELS, REPORTS
from microgrid.data.opsd_loader import load_opsd_dk1
from microgrid.models import rl_arbitrage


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
            {
                "date": "2020-01-06",
                "pc1": 0.9,
                "pc2": 0.1,
                "kmeans_cluster": 0,
                "dbscan_cluster": 0,
                "is_weekend": False,
                "mean_load_mw": 2510.0,
                "mean_price_eur_mwh": 29.4,
            },
            {
                "date": "2020-01-11",
                "pc1": -1.2,
                "pc2": -0.2,
                "kmeans_cluster": 1,
                "dbscan_cluster": 1,
                "is_weekend": True,
                "mean_load_mw": 2120.0,
                "mean_price_eur_mwh": 16.2,
            },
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
                {
                    "model": "Dummy 基线",
                    "val_auc": 0.50,
                    "val_ap": 0.24,
                    "val_f1": 0.39,
                    "test_auc": 0.50,
                    "test_ap": 0.26,
                    "test_f1": 0.00,
                    "test_brier": 0.193,
                },
                {
                    "model": "Logistic 回归",
                    "val_auc": 0.97,
                    "val_ap": 0.93,
                    "val_f1": 0.86,
                    "test_auc": 0.97,
                    "test_ap": 0.93,
                    "test_f1": 0.87,
                    "test_brier": 0.052,
                },
                {
                    "model": "HistGBDT（Mock 示例）",
                    "val_auc": 0.975,
                    "val_ap": 0.932,
                    "val_f1": 0.857,
                    "test_auc": 0.972,
                    "test_ap": 0.935,
                    "test_f1": 0.855,
                    "test_brier": 0.054,
                },
            ],
        },
        "price_regression": {
            "selected_model": "HistGBDT 回归（Mock 示例）",
            "models": [
                {
                    "model": "Dummy 基线",
                    "val_mae_eur_mwh": 11.7,
                    "val_r2": -0.32,
                    "test_mae_eur_mwh": 14.2,
                    "test_rmse_eur_mwh": 17.9,
                    "test_r2": -0.29,
                },
                {
                    "model": "Ridge 线性回归",
                    "val_mae_eur_mwh": 2.3,
                    "val_r2": 0.92,
                    "test_mae_eur_mwh": 2.7,
                    "test_rmse_eur_mwh": 4.7,
                    "test_r2": 0.91,
                },
                {
                    "model": "HistGBDT 回归（Mock 示例）",
                    "val_mae_eur_mwh": 2.2,
                    "val_r2": 0.928,
                    "test_mae_eur_mwh": 2.5,
                    "test_rmse_eur_mwh": 4.6,
                    "test_r2": 0.916,
                },
            ],
        },
        "net_load_regression": {
            "selected_model": "HistGBDT 回归（Mock 示例）",
            "models": [
                {
                    "model": "Dummy 基线",
                    "val_mae_mw": 836.0,
                    "val_r2": -0.02,
                    "test_mae_mw": 884.0,
                    "test_rmse_mw": 1066.0,
                    "test_r2": -0.03,
                },
                {
                    "model": "HistGBDT 回归（Mock 示例）",
                    "val_mae_mw": 98.0,
                    "val_r2": 0.980,
                    "test_mae_mw": 115.0,
                    "test_rmse_mw": 168.0,
                    "test_r2": 0.974,
                },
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
                "val": {
                    "net_profit_eur": 0.0,
                    "oracle_capture_ratio": 0.0,
                    "equivalent_cycles": 0.0,
                    "profit_per_cycle_eur": 0.0,
                },
                "test": {
                    "net_profit_eur": 0.0,
                    "oracle_capture_ratio": 0.0,
                    "equivalent_cycles": 0.0,
                    "profit_per_cycle_eur": 0.0,
                },
            },
            {
                "strategy": "均值阈值规则",
                "category": "baseline",
                "val": {
                    "net_profit_eur": 4071.0,
                    "oracle_capture_ratio": 0.400,
                    "equivalent_cycles": 240.0,
                    "profit_per_cycle_eur": 16.96,
                },
                "test": {
                    "net_profit_eur": 2944.0,
                    "oracle_capture_ratio": 0.318,
                    "equivalent_cycles": 190.6,
                    "profit_per_cycle_eur": 15.44,
                },
            },
            {
                "strategy": "固定定时充放",
                "category": "baseline",
                "val": {
                    "net_profit_eur": 5021.0,
                    "oracle_capture_ratio": 0.493,
                    "equivalent_cycles": 350.0,
                    "profit_per_cycle_eur": 14.35,
                },
                "test": {
                    "net_profit_eur": 3615.0,
                    "oracle_capture_ratio": 0.391,
                    "equivalent_cycles": 262.2,
                    "profit_per_cycle_eur": 13.79,
                },
            },
            {
                "strategy": "Q-learning（Mock 示例）",
                "category": "rl",
                "val": {
                    "net_profit_eur": 6099.0,
                    "oracle_capture_ratio": 0.599,
                    "equivalent_cycles": 300.0,
                    "profit_per_cycle_eur": 20.33,
                },
                "test": {
                    "net_profit_eur": 5075.0,
                    "oracle_capture_ratio": 0.549,
                    "equivalent_cycles": 224.9,
                    "profit_per_cycle_eur": 22.57,
                },
            },
        ],
        "sample_week_trajectory": [
            {
                "timestamp": "2020-07-05T03:00:00+0200",
                "price_eur_mwh": -12.5,
                "pred_mean_24h_eur_mwh": 24.0,
                "action": "充电 (+0.5 MW)",
                "action_id": 0,
                "soc_before_mwh": 0.5,
                "soc_after_mwh": 0.975,
                "step_cashflow_eur": 5.25,
                "cum_profit_eur": 5.25,
            },
            {
                "timestamp": "2020-07-05T19:00:00+0200",
                "price_eur_mwh": 58.0,
                "pred_mean_24h_eur_mwh": 26.0,
                "action": "放电 (-0.5 MW)",
                "action_id": 2,
                "soc_before_mwh": 1.8,
                "soc_after_mwh": 1.274,
                "step_cashflow_eur": 28.0,
                "cum_profit_eur": 33.25,
            },
        ],
    }


logger = logging.getLogger(__name__)


class DataUnavailable(Exception):
    """某一数据源不可用，不影响服务中的其他接口。"""


class UnknownAlgorithm(Exception):
    """真实策略包不支持所请求的算法键。"""


def _load_report(name, mock):
    path = REPORTS / f"{name}.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if not path.is_symlink():
            return mock()
        error = exc
    except OSError as exc:
        error = exc
    except UnicodeError as exc:
        error = exc
    else:
        try:
            report = json.loads(raw)
            validate_shape(report, REPORT_SHAPES[name])
            if name == "dispatch":
                for index, row in enumerate(report["sample_week_trajectory"]):
                    if not 0 <= row["action_id"] < len(ACTION_MW):
                        raise ValueError(f"sample_week_trajectory[{index}].action_id 无效")
            # 额外字段也不能携带 JSON 不支持的非有限值。
            json.dumps(report, allow_nan=False)
            report["is_mock"] = False
            return report
        except (ValueError, OverflowError, RecursionError) as exc:
            error = exc
    logger.error("报告 %s 无法使用：%s", path.name, error)
    return DataUnavailable(f"{path.name} 无法使用：{error}")


def _load_policies():
    path = MODELS / "dispatch.joblib"
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.error("无法访问 %s：%s", path.name, exc)
        return DataUnavailable("无法访问本地 dispatch.joblib 策略包。")
    try:
        # joblib 仅用于仓库固定位置的团队可信工件，不能接收用户提供的路径或文件。
        bundle = joblib.load(path)
        recommended = bundle["recommended_algorithm"]
        policies = bundle["policies"]
        continuous_raw = bundle.get("continuous_policies", {})
        if (
            not isinstance(recommended, str)
            or not isinstance(policies, dict)
            or not isinstance(continuous_raw, dict)
            or (recommended not in policies and recommended not in continuous_raw)
        ):
            raise ValueError("recommended_algorithm 未对应 policies 或 continuous_policies 策略键")
        checked = {}
        for name, table in policies.items():
            if (
                not isinstance(name, str)
                or not name
                or len(table)
                not in (
                    rl_arbitrage.N_STATES,
                    rl_arbitrage.N_STATES + 1,
                )
            ):
                raise ValueError(f"policies[{name!r}] 未覆盖非终止状态")
            actions = [table[i] for i in range(rl_arbitrage.N_STATES)]
            if any(
                isinstance(a, bool) or not isinstance(a, Integral) or not 0 <= a < len(ACTION_MW)
                for a in actions
            ):
                raise ValueError(f"policies[{name!r}] 含非法动作 ID")
            checked[name] = tuple(map(int, actions))
        checked_continuous = {}
        for name, model in continuous_raw.items():
            if not isinstance(name, str) or not name or not callable(getattr(model, "act_from_six_inputs", None)):
                raise ValueError(f"continuous_policies[{name!r}] 缺少可调用推理接口")
            checked_continuous[name] = model
        return recommended, checked, checked_continuous
    except Exception:
        # 反序列化错误种类取决于包版本；只降级仿真接口。
        logger.exception("策略包 %s 无法使用", path.name)
        return DataUnavailable("dispatch.joblib 无法使用，请核对推荐键、动作表及工件版本。")


class MicrogridService:
    """快照在进程启动时读取；替换工件后重启服务。"""

    def __init__(self) -> None:
        try:
            dataset = load_opsd_dk1()
            if not dataset.sha256.startswith(EXPECTED_SHA256_PREFIX):
                raise ValueError("CSV SHA-256 与数据快照不符")
            self.dataset = dataset.summary()
        except (OSError, ValueError, KeyError, IndexError) as exc:
            logger.error("opsd_dk1_hourly.csv 无法使用：%s", exc)
            self.dataset = DataUnavailable("无法读取 DK_1 数据，请恢复原始 data/raw/opsd_dk1_hourly.csv。")
        self.reports = {
            "profiles": _load_report("profiles", _mock_profiles),
            "prediction": _load_report("prediction", _mock_prediction),
            "dispatch": _load_report("dispatch", _mock_dispatch),
        }
        self.rl_bundle = _load_policies()

    def report(self, name: str) -> dict:
        result = self.reports[name]
        if isinstance(result, DataUnavailable):
            raise DataUnavailable(str(result))
        return result

    def dataset_summary(self) -> dict:
        if isinstance(self.dataset, DataUnavailable):
            raise DataUnavailable(str(self.dataset))
        return self.dataset

    def simulate_dispatch(self, req: DispatchSimRequest) -> dict:
        if isinstance(self.rl_bundle, DataUnavailable):
            raise DataUnavailable(str(self.rl_bundle))
        if self.rl_bundle is None:
            # 仅缺包时使用示例；请求中的名称不能冒充已运行的算法。
            ref = 0.65 * req.pred_mean_24h_eur_mwh + 0.35 * req.roll_mean_24h_eur_mwh
            if req.price_now_eur_mwh <= ref - 5.0 and req.soc_mwh < 1.9:
                action_id = 0
            elif req.price_now_eur_mwh >= ref + 5.0 and req.soc_mwh > 0.1:
                action_id = 2
            else:
                action_id = 1
            algo, state_id, is_mock = "Mock 价差启发式", -1, True
        else:
            recommended, policies, continuous_policies = self.rl_bundle
            algo = recommended if req.algorithm is None else req.algorithm
            if algo not in policies and algo not in continuous_policies:
                raise UnknownAlgorithm(f"不支持的策略算法: {algo}")
            try:
                state = rl_arbitrage.encode_rl_state(
                    soc_mwh=req.soc_mwh,
                    hour=req.hour,
                    price_now=req.price_now_eur_mwh,
                    roll_mean_24h=req.roll_mean_24h_eur_mwh,
                    pred_mean_6h=req.pred_mean_6h_eur_mwh,
                    pred_mean_24h=req.pred_mean_24h_eur_mwh,
                )
                if (
                    isinstance(state, bool)
                    or not isinstance(state, Integral)
                    or not 0 <= state < rl_arbitrage.N_STATES
                ):
                    raise ValueError("非终止状态 ID 无效")
            except Exception as exc:
                logger.error("dispatch.joblib 共享状态编码失败：%s", exc)
                raise DataUnavailable("共享状态编码器未就绪或与策略包不兼容。") from exc
            state_id, is_mock = int(state), False
            if algo in policies:
                action_id = policies[algo][state_id]
            else:
                try:
                    raw_action = continuous_policies[algo].act_from_six_inputs(
                        soc_mwh=req.soc_mwh,
                        hour=req.hour,
                        price_now=req.price_now_eur_mwh,
                        roll_mean_24h=req.roll_mean_24h_eur_mwh,
                        pred_mean_6h=req.pred_mean_6h_eur_mwh,
                        pred_mean_24h=req.pred_mean_24h_eur_mwh,
                    )
                    if (
                        isinstance(raw_action, bool)
                        or not isinstance(raw_action, Integral)
                        or not 0 <= raw_action < len(ACTION_MW)
                    ):
                        raise ValueError("连续策略返回了非法动作 ID")
                    action_id = int(raw_action)
                except Exception as exc:
                    logger.error("dispatch.joblib 连续策略推理失败：%s", exc)
                    raise DataUnavailable("连续价值策略包推理失败。") from exc
        return {
            "is_mock": is_mock,
            "algorithm": algo,
            "state_id": state_id,
            "action_id": action_id,
            "action_name": ACTION_NAMES[action_id],
            "power_mw": ACTION_MW[action_id],
        }
