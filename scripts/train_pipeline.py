"""统一训练流水线入口：支持按成员模块分段运行（--stage all | profiles | supervised | rl）。"""

from __future__ import annotations

import argparse

import numpy as np

from microgrid.artifacts import load_model, save_model, save_report
from microgrid.config import MODELS
from microgrid.data.opsd_loader import load_opsd_dk1
from microgrid.features.grid_features import (
    build_daily_profiles,
    build_multi_horizon_features,
    build_supervised_features,
)
from microgrid.models.rl_arbitrage import train_rl_arbitrage
from microgrid.models.supervised import train_supervised_models
from microgrid.models.unsupervised import train_unsupervised_regimes


def run_stage(stage: str) -> None:
    ds = load_opsd_dk1()
    save_report("dataset", ds.summary())

    prev_day_regime: np.ndarray | None = None
    if stage in ("all", "profiles"):
        daily = build_daily_profiles(ds)
        unsup = train_unsupervised_regimes(ds, daily)
        save_report("profiles", unsup.report)
        save_model(
            "unsupervised",
            {**unsup.model_bundle, "prev_day_regime_hourly": unsup.prev_day_regime_hourly},
        )
        prev_day_regime = unsup.prev_day_regime_hourly
        print("[Stage profiles] Saved artifacts/reports/profiles.json and artifacts/models/unsupervised.joblib")

    if prev_day_regime is None and (MODELS / "unsupervised.joblib").exists():
        prev_day_regime = load_model("unsupervised").get("prev_day_regime_hourly")

    pred_m6: np.ndarray | None = None
    pred_m24: np.ndarray | None = None
    if stage in ("all", "supervised"):
        sup_table = build_supervised_features(ds, prev_day_regime)
        mh_table = build_multi_horizon_features(ds, prev_day_regime)
        sup = train_supervised_models(ds, sup_table, mh_table)
        save_report("prediction", sup.report)
        save_model(
            "supervised",
            {
                **sup.model_bundle,
                "causal_pred_mean_6h": sup.causal_pred_mean_6h,
                "causal_pred_mean_24h": sup.causal_pred_mean_24h,
            },
        )
        pred_m6 = sup.causal_pred_mean_6h
        pred_m24 = sup.causal_pred_mean_24h
        print("[Stage supervised] Saved artifacts/reports/prediction.json and artifacts/models/supervised.joblib")

    if (pred_m6 is None or pred_m24 is None) and (MODELS / "supervised.joblib").exists():
        sup_bundle = load_model("supervised")
        pred_m6 = sup_bundle.get("causal_pred_mean_6h")
        pred_m24 = sup_bundle.get("causal_pred_mean_24h")

    if stage in ("all", "rl"):
        if pred_m6 is None or pred_m24 is None:
            # 若成员 2 尚未产出多步预测，临时使用过去 24h 滚动均价占位，方便成员 3 独立联调
            roll = np.array([float(np.mean(ds.price_eur_mwh[max(0, i - 23) : i + 1])) for i in range(ds.n_hours)])
            pred_m6, pred_m24 = roll, roll
        rl = train_rl_arbitrage(ds, pred_mean_6h=pred_m6, pred_mean_24h=pred_m24)
        save_report("dispatch", rl.report)
        save_model(
            "dispatch",
            {
                "policies": rl.policies,
                "continuous_policies": rl.continuous_policies,
                "recommended_algorithm": rl.recommended_algorithm,
            },
        )
        print("[Stage rl] Saved artifacts/reports/dispatch.json and artifacts/models/dispatch.joblib")


def main() -> None:
    parser = argparse.ArgumentParser(description="智能微电网三范式训练流水线")
    parser.add_argument(
        "--stage",
        choices=("all", "profiles", "supervised", "rl"),
        default="all",
        help="选择执行全部流水线或单个成员负责阶段",
    )
    args = parser.parse_args()
    run_stage(args.stage)


if __name__ == "__main__":
    main()
