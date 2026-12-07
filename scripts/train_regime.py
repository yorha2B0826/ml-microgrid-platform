"""成员 1 训练入口。在项目根目录执行 python -m scripts.train_regime。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import sklearn

from quant.config import ARTIFACTS_DIR, DEFAULT_CONFIG, FEATURES_DATA_DIR, MODELS_DIR, REPORTS_DIR
from quant.models.regime import FEATURE_COLUMNS, MarketRegimeDetector
from quant.models.rl_allocator import REGIME_NAMES


def train_regime(train_days: int) -> None:
    """用早期交易日拟合模型，把随后交易日的状态交给回测和看板。"""
    macro = pd.read_parquet(FEATURES_DATA_DIR / "macro_features.parquet")
    macro["date"] = pd.to_datetime(macro["date"], errors="raise")
    macro = macro.sort_values("date").reset_index(drop=True)
    if macro["date"].isna().any() or macro["date"].duplicated().any():
        raise ValueError("宏观特征表必须每个交易日一行，且日期有效。")

    # 滚动特征需要预热。只裁掉开头的缺失日期，中途缺失则提示核查。
    complete = macro[FEATURE_COLUMNS].notna().all(axis=1)
    if not complete.any():
        raise ValueError("没有特征齐全的交易日。")
    warmup_days = int(complete.idxmax())
    if not complete.iloc[warmup_days:].all():
        raise ValueError("预热期之后仍有宏观特征缺失，请检查数据。")
    usable = macro.iloc[warmup_days:]
    if not 3 <= train_days < len(usable):
        raise ValueError("训练期至少需要三天，并且必须保留样本外交易日。")
    train, test = usable.iloc[:train_days], usable.iloc[train_days:]

    caps = (1.0, 0.7, DEFAULT_CONFIG.panic_position_cap)
    report = {
        "default_method": "kmeans",
        "sklearn_version": sklearn.__version__,
        "feature_columns": FEATURE_COLUMNS,
        "position_caps": dict(zip(REGIME_NAMES, caps, strict=True)),
        "split": {
            "warmup_days": warmup_days,
            "train_days": len(train),
            "test_days": len(test),
            "train_start": train.date.min().date().isoformat(),
            "train_end": train.date.max().date().isoformat(),
            "test_start": test.date.min().date().isoformat(),
            "test_end": test.date.max().date().isoformat(),
        },
        "methods": {},
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # 先在临时目录完成全部训练，避免某个方法拟合失败时覆盖旧结果。
    with TemporaryDirectory(dir=ARTIFACTS_DIR) as scratch:
        stage = Path(scratch)
        for method in ("kmeans", "hierarchical", "dbscan", "gmm"):
            detector = MarketRegimeDetector(method=method).fit(train)
            states = detector.predict(test)
            xy = detector.transform_pca_2d(test)
            daily = pd.DataFrame(
                {
                    "date": test.date.to_numpy(),
                    "regime_id": states,
                    "regime_label": [REGIME_NAMES[state] for state in states],
                    "position_cap": [caps[state] for state in states],
                    "pca_x": xy[:, 0],
                    "pca_y": xy[:, 1],
                }
            )
            # 默认表保持六列契约，其他方法各存一份对照表供看板按 method 切换。
            filename = (
                "regime_daily.parquet" if method == "kmeans" else f"regime_daily_{method}.parquet"
            )
            daily.to_parquet(stage / filename, index=False)
            joblib.dump(detector, stage / f"regime_{method}.joblib")
            report["methods"][method] = detector.evaluate(test, test.daily_ret)
            if method == "kmeans":
                joblib.dump(detector.pca, stage / "pca.joblib")
                report["elbow_curve"] = detector.compute_elbow_curve(train)

        (stage / "regime_metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for path in stage.iterdir():
            destination = MODELS_DIR if path.suffix == ".joblib" else REPORTS_DIR
            path.replace(destination / path.name)
    print(f"训练期 {len(train)} 天，样本外 {len(test)} 天；状态表已写入 {REPORTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练四种市场状态模型并导出样本外结果")
    parser.add_argument(
        "--train-days",
        type=int,
        default=DEFAULT_CONFIG.train_window_days,
        help="从首个完整特征日起，用于训练的连续交易日数（默认 504）",
    )
    train_regime(parser.parse_args().train_days)


if __name__ == "__main__":
    main()
