"""项目初始框架验收测试：验证真实 OPSD DK_1 数据、公共特征与物理仿真器、以及 FastAPI 契约接口。"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from microgrid.backtest.bess_env import (
    evaluate_rule_policy,
    make_rolling_threshold_rule,
    make_weekly_episodes,
    rolling_price_stats,
    rule_fixed_tou,
    rule_idle,
)
from microgrid.backtest.oracle import solve_lp_oracle
from microgrid.config import EXPECTED_SHA256_PREFIX, TEST_YEAR, TRAIN_END_YEAR
from microgrid.data.opsd_loader import load_opsd_dk1
from microgrid.features.grid_features import (
    DAILY_FEATURE_NAMES,
    SUPERVISED_FEATURE_NAMES,
    build_daily_profiles,
    build_multi_horizon_features,
    build_supervised_features,
)
from microgrid.models.rl_arbitrage import train_rl_arbitrage
from microgrid.models.supervised import train_supervised_models
from microgrid.models.unsupervised import train_unsupervised_regimes


def test_real_opsd_dk1_dataset_integrity() -> None:
    ds = load_opsd_dk1()
    assert ds.sha256.startswith(EXPECTED_SHA256_PREFIX)
    assert ds.n_hours == 50377
    summary = ds.summary()
    assert summary["negative_price_hours"] == 539
    assert summary["splits"]["train"]["hours"] == 35051
    assert summary["splits"]["validation"]["hours"] == 8758
    assert summary["splits"]["test"]["hours"] == 6568


def test_common_feature_builders() -> None:
    ds = load_opsd_dk1()
    daily = build_daily_profiles(ds)
    assert daily.features.shape[1] == len(DAILY_FEATURE_NAMES)
    assert len(daily.day_keys) >= 2000

    sup = build_supervised_features(ds)
    assert sup.X.shape[1] == len(SUPERVISED_FEATURE_NAMES)
    assert len(sup.y_price) == len(sup.y_net_load) == len(sup.y_high_price)

    mh = build_multi_horizon_features(ds)
    assert len(mh.y_mean_6h) == len(mh.y_mean_24h) == len(mh.decision_indices)


def test_bess_simulator_and_rule_baselines() -> None:
    ds = load_opsd_dk1()
    te_eps = make_weekly_episodes(ds, TEST_YEAR, TEST_YEAR)
    assert len(te_eps) >= 35
    roll_mean, roll_std = rolling_price_stats(ds.price_eur_mwh)

    idle_res = evaluate_rule_policy(ds, te_eps, rule_idle)
    tou_res = evaluate_rule_policy(ds, te_eps, rule_fixed_tou)
    th_res = evaluate_rule_policy(ds, te_eps, make_rolling_threshold_rule(roll_mean, roll_std))

    assert idle_res["net_profit_eur"] == 0.0
    assert tou_res["net_profit_eur"] > 3000.0
    assert th_res["net_profit_eur"] > 2500.0


def test_daily_regime_selection_and_hourly_alignment() -> None:
    ds = load_opsd_dk1()
    daily = build_daily_profiles(ds)
    result = train_unsupervised_regimes(ds, daily)
    models = result.model_bundle
    train = daily.features[daily.day_years <= TRAIN_END_YEAR]
    np.testing.assert_allclose(models["scaler"].center_, np.median(train, axis=0))
    assert models["pca"].n_samples_ == len(train)
    assert len(models["kmeans"].labels_) == len(models["dbscan"].labels_) == len(train)

    report = result.report
    kmeans = report["kmeans"]
    assert [row["k"] for row in kmeans["sweep"]] == [2, 3, 4, 5]
    assert kmeans["selected_k"] == max(kmeans["sweep"], key=lambda row: row["val_silhouette"])["k"]
    dbscan = report["dbscan"]
    valid = [row for row in dbscan["sweep"] if row["coverage"] >= 0.85 and row["silhouette"] is not None]
    best = max(valid, key=lambda row: row["coverage"] * row["silhouette"])
    assert (dbscan["selected_eps"], dbscan["selected_min_samples"]) == (best["eps"], best["min_samples"])

    scatter = report["scatter_test"]
    assert len(scatter) == sum(row["test_days"] for row in report["cluster_profiles_test"]) == 272
    noise = sum(row["dbscan_cluster"] == -1 for row in scatter)
    assert dbscan["test"]["noise_days"] == noise
    assert dbscan["test"]["coverage"] == pytest.approx(1 - noise / len(scatter))

    # 逐小时核对跨年和夏令时切换日，确保只能看到当天之前最近的完整日。
    points = models["pca"].transform(models["scaler"].transform(daily.features))
    labels = models["kmeans"].predict(points)
    previous = np.searchsorted(daily.day_keys, ds.dates, side="left") - 1
    np.testing.assert_array_equal(result.prev_day_regime_hourly, np.where(previous < 0, -1, labels[previous]))


def test_todo_placeholders_raise_not_implemented() -> None:
    ds = load_opsd_dk1()
    sup = build_supervised_features(ds)
    mh = build_multi_horizon_features(ds)

    with pytest.raises(NotImplementedError):
        train_supervised_models(ds, sup, mh)
    with pytest.raises(NotImplementedError):
        train_rl_arbitrage(ds, ds.price_eur_mwh, ds.price_eur_mwh)
    with pytest.raises(NotImplementedError):
        solve_lp_oracle(ds, make_weekly_episodes(ds, TEST_YEAR, TEST_YEAR))


def test_backend_api_contract_with_mock_fallback() -> None:
    with TestClient(create_app(serve_frontend=False)) as client:
        assert client.get("/api/health").status_code == 200
        ds_resp = client.get("/api/dataset")
        assert ds_resp.status_code == 200
        assert ds_resp.json()["total_hours"] == 50377

        assert client.get("/api/profiles").status_code == 200
        assert client.get("/api/prediction").status_code == 200
        assert client.get("/api/dispatch").status_code == 200

        sim = client.post(
            "/api/dispatch/simulate",
            json={
                "soc_mwh": 0.5,
                "hour": 3,
                "price_now_eur_mwh": -10.0,
                "roll_mean_24h_eur_mwh": 25.0,
                "pred_mean_6h_eur_mwh": 22.0,
                "pred_mean_24h_eur_mwh": 28.0,
            },
        )
        assert sim.status_code == 200
        assert sim.json()["action_id"] == 0
