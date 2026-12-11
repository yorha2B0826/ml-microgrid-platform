"""Application service layer with automatic Mock fallback for parallel development.

Owner: 成员 4（全栈工程与可视化部署）

并行开发机制：
- 数据集划分（/api/dataset）直接读取 data/raw/acn_sessions.json 真实统计；
- 当成员 1/2/3 尚未生成 artifacts/reports/*.json 与 artifacts/models/*.joblib 时，
  自动返回符合 docs/API_SPEC.md 契约的 Mock 数据，供前端并行联调；
- 当真实模型与报告落盘后，自动无缝切换为真实推理与回放。
"""

from datetime import UTC, datetime

import numpy as np

from charging.artifacts import model, report
from charging.backtest.engine import FAST_KW, PORT_KW, SITE_KW, STEP, episodes, replay
from charging.config import MODELS, RAW_DATA, REPORTS, SEED
from charging.data.source import DIGEST, END, SOURCE, START, TEST_FROM, VALID_FROM, Session, read_data
from charging.models.supervised import policy_inputs, predict
from charging.validation.time import horizon_dates, split


def _build_dataset_summary(data, raw):
    periods = {"train": (START, VALID_FROM), "validation": (VALID_FROM, TEST_FROM), "test": (TEST_FROM, END)}
    return {
        "raw": raw,
        "source": SOURCE,
        "sha256": DIGEST,
        "seed": SEED,
        "generated_at": datetime.now(UTC).isoformat(),
        "splits": {
            name: {
                "start": begin.isoformat(),
                "end_exclusive": stop.isoformat(),
                "sessions": len(data[name]),
                "fast": sum(s.fast_charge for s in data[name]),
                "declared": sum(s.declared_hours > 0 for s in data[name]),
            }
            for name, (begin, stop) in periods.items()
        },
    }


def _mock_profiles():
    """Week-1 placeholder matching docs/API_SPEC.md until Member 1 delivers profiles.json."""
    return {
        "kmeans": {"silhouette": 0.45, "coverage": 1.0, "clusters": 2, "noise": 0, "k": 2},
        "dbscan": {"silhouette": 0.42, "coverage": 0.88, "clusters": 2, "noise": 360, "eps": 0.25, "min_samples": 20},
        "pca_variance": 0.82,
        "k_trials": [
            {"k": 2, "silhouette": 0.48, "coverage": 1.0, "clusters": 2, "noise": 0},
            {"k": 3, "silhouette": 0.36, "coverage": 1.0, "clusters": 3, "noise": 0},
        ],
        "db_trials": [
            {"eps": 0.2, "min_samples": 20, "silhouette": 0.44, "coverage": 0.88, "clusters": 2, "noise": 290},
            {"eps": 0.3, "min_samples": 30, "silhouette": 0.40, "coverage": 0.91, "clusters": 2, "noise": 220},
        ],
        "means": [
            {"label": 0, "count": 2000, "arrival": 11.2, "dwell": 3.8, "energy": 10.5},
            {"label": 1, "count": 1034, "arrival": 17.4, "dwell": 1.5, "energy": 15.2},
        ],
        "points": [[-1.1, 0.3, 0, 0], [1.4, -0.4, 1, 1], [-0.8, 0.2, 0, -1]],
    }


def _mock_metric_block(auc, mae_e, mae_d):
    return {
        "classification": {
            "auc": auc,
            "ap": auc,
            "f1": auc - 0.05,
            "recall": auc - 0.04,
            "precision": auc - 0.06,
            "matrix": [[900, 432], [350, 1352]],
        },
        "energy": {"mae": mae_e, "r2": 0.25},
        "duration": {"mae": mae_d, "r2": 0.20},
    }


def _mock_prediction():
    """Week-1 placeholder matching docs/API_SPEC.md until Member 2 delivers prediction.json."""
    return {
        "selected": "TODO（等待成员 2 产出监督学习模型）",
        "threshold": 0.35,
        "positive_rate": 0.561,
        "validation": {
            "frozen": _mock_metric_block(0.79, 5.6, 2.6),
            "rolling": _mock_metric_block(0.80, 5.5, 2.5),
            "rolling_context": _mock_metric_block(0.82, 5.4, 2.4),
        },
        "test": {
            "frozen": _mock_metric_block(0.74, 7.6, 3.0),
            "same_history": _mock_metric_block(0.76, 7.2, 2.4),
            "optimized": _mock_metric_block(0.86, 6.8, 1.8),
        },
        "groups": {
            "ac": {"sessions": 2037, **_mock_metric_block(0.75, 4.8, 2.4)},
            "dc": {"sessions": 997, **_mock_metric_block(0.55, 11.0, 0.45)},
        },
        "folds": [
            {"month": "2020-01-01", "train": 10607, "validation": 822, "fast": 0, "metrics": None},
            {"month": "2020-12-01", "train": 12881, "validation": 201, "fast": 108, "metrics": None},
        ],
        "roc": [[0.0, 0.0], [0.2, 0.8], [1.0, 1.0]],
        "pr": [[0.0, 1.0], [0.8, 0.82], [1.0, 0.56]],
        "course_models": [
            {
                "name": "随机森林（Mock 示例）",
                "validation": _mock_metric_block(0.79, 5.6, 2.6)["classification"],
                "test": _mock_metric_block(0.74, 7.6, 3.0)["classification"],
            }
        ],
        "course_selected": "随机森林（Mock 示例）",
    }


def _mock_dispatch(windows):
    """Week-1 placeholder matching docs/API_SPEC.md until Member 3 delivers dispatch.json."""
    ep_rows = [
        {
            "start": left.isoformat(),
            "end": right.isoformat(),
            "energy": 980.0,
            "shortfall": 25.0,
            "peak": 64.0,
            "cost": 235.0,
            "completed": 74,
            "target": 1005.0,
            "sessions": 82,
            "reward": 340.0,
        }
        for left, right in windows
    ]
    total = {
        "energy": 36400.0,
        "shortfall": 920.0,
        "peak": 72.0,
        "cost": 8680.0,
        "completed": 2715,
        "target": 37320.0,
        "sessions": 3025,
        "reward": 12550.0,
        "mean_episode_peak": 62.5,
        "completion_rate": 0.8975,
        "completion_energy": 0.9753,
    }
    strategies = {
        name: {"total": total, "episodes": ep_rows}
        for name in ("FIFO", "EDF", "LLF", "价值迭代", "SARSA", "Q-learning")
    }
    return {
        "strategies": strategies,
        "validation": {name: total for name in strategies},
        "recommended": "Q-learning",
        "td": {
            name: {
                "traces": [[{"episodes": 25, "reward": 0.35}, {"episodes": 350, "reward": 0.40}]],
                "selected_episode": 350,
            }
            for name in ("SARSA", "Q-learning")
        },
        "site_kw": SITE_KW,
        "port_kw": PORT_KW,
        "fast_kw": FAST_KW,
        "step_hours": STEP,
        "oracle_kwh": 36455.0,
        "counts": {
            "train": {"episodes": 40, "sessions": 9500},
            "validation": {"episodes": 45, "sessions": 2470},
            "test": {"episodes": len(ep_rows), "sessions": 3025},
        },
    }


class ChargingService:
    def __init__(self):
        sessions, raw = read_data(RAW_DATA)
        data = split(sessions)
        self.dataset = (
            report("dataset") if (REPORTS / "dataset.json").exists() else _build_dataset_summary(data, raw)
        )
        self.profiles = report("profiles") if (REPORTS / "profiles.json").exists() else _mock_profiles()
        self.supervised_report = (
            report("prediction") if (REPORTS / "prediction.json").exists() else _mock_prediction()
        )
        windows = list(horizon_dates(TEST_FROM, END))
        self.dispatch_report = (
            report("dispatch") if (REPORTS / "dispatch.json").exists() else _mock_dispatch(windows)
        )
        self.arrival_model = model("supervised") if (MODELS / "supervised.joblib").exists() else None
        self.strategies = (
            model("dispatch")
            if (MODELS / "dispatch.joblib").exists()
            else {name: idx for idx, name in enumerate(("FIFO", "EDF", "LLF", "价值迭代", "SARSA", "Q-learning"))}
        )
        if self.arrival_model is not None and (MODELS / "dispatch.joblib").exists():
            test = data["test"]
            replay_windows = episodes(test, TEST_FROM, END, policy_inputs(test, self.arrival_model))
            self.replay_windows = {window.start: window for window in replay_windows}
        else:
            # TODO (成员 4): 当成员 2 与成员 3 完成模型产出后，自动切换为真实周窗回放。
            self.replay_windows = {left.isoformat(): (left.isoformat(), right.isoformat()) for left, right in windows}

    def predict(self, request):
        if self.arrival_model is None:
            # TODO (成员 4): 接入成员 2 训练出的 artifacts/models/supervised.joblib。
            threshold = float(self.supervised_report["threshold"])
            score = 0.85 if request.device == "DC" else (0.72 if (request.declared_hours or 9.0) <= 2 else 0.22)
            hours = 0.8 if request.device == "DC" else float(request.declared_hours or 4.5)
            kwh = 18.0 if request.device == "DC" else float(request.declared_kwh or 9.0)
            return {
                "predicted_kwh": kwh,
                "predicted_hours": hours,
                "short_score": score,
                "threshold": threshold,
                "short_stay": bool(score >= threshold),
            }
        local = request.arrival
        hours = request.declared_hours if request.declared_hours is not None else -1.0
        energy = request.declared_kwh if request.declared_kwh is not None else -1.0
        session = Session(
            0.0,
            0.0,
            local.date(),
            local.hour + local.minute / 60 + local.second / 3600,
            local.weekday(),
            0.0,
            hours,
            energy,
            request.device == "DC",
        )
        predicted_kwh, duration, score = predict([session], self.arrival_model)[0]
        threshold = self.arrival_model["threshold"]
        return {
            "predicted_kwh": float(predicted_kwh),
            "predicted_hours": float(duration),
            "short_score": float(score),
            "threshold": threshold,
            "short_stay": bool(score >= threshold),
        }

    def replay(self, window, strategy):
        batch = self.replay_windows[window]
        if isinstance(batch, tuple):
            # TODO (成员 4): 接入成员 3 的 charging.backtest.engine.replay 实时回放。
            start, end = batch
            mock_metrics = {
                "energy": 980.0,
                "shortfall": 25.0,
                "peak": 64.0,
                "cost": 235.0,
                "completed": 74,
                "target": 1005.0,
                "sessions": 82,
                "reward": 340.0,
            }
            mock_series = [[28.8, 0.0, 0.21, 4], [43.2, 0.0, 0.34, 6], [14.4, 0.0, 0.12, 2]]
            result = {
                name: {"metrics": mock_metrics, "series": mock_series}
                for name in dict.fromkeys(("FIFO", strategy))
            }
            return {
                "start": start,
                "end_exclusive": end,
                "steps": len(mock_series),
                "strategy": strategy,
                "series_columns": ["power_kw", "shortfall_kwh", "tariff", "connected"],
                "strategies": result,
            }
        result = {}
        for name in dict.fromkeys(("FIFO", strategy)):
            env, reward = replay(batch, self.strategies[name], record=True)
            assert isinstance(env.trace, np.ndarray)
            result[name] = {"metrics": {**env.metrics(), "reward": reward}, "series": env.trace.tolist()}
        return {
            "start": batch.start,
            "end_exclusive": batch.end,
            "steps": batch.slots,
            "strategy": strategy,
            "series_columns": ["power_kw", "shortfall_kwh", "tariff", "connected"],
            "strategies": result,
        }
