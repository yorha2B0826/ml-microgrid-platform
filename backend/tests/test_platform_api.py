"""成员 4 平台契约：用临时目录验证降级，不接触团队真实工件。"""

import json

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import service
from backend.main import create_app
from backend.report_contract import REPORT_SHAPES, validate_shape
from microgrid.config import EXPECTED_SHA256_PREFIX

SAMPLE = {
    "soc_mwh": 0.5,
    "hour": 3,
    "price_now_eur_mwh": -10,
    "roll_mean_24h_eur_mwh": 25,
    "pred_mean_6h_eur_mwh": 22,
    "pred_mean_24h_eur_mwh": 28,
}
MOCKS = {
    "profiles": service._mock_profiles,
    "prediction": service._mock_prediction,
    "dispatch": service._mock_dispatch,
}


@pytest.fixture
def paths(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    models = tmp_path / "models"
    for name, path in [("REPORTS", reports), ("MODELS", models)]:
        path.mkdir()
        monkeypatch.setattr(service, name, path)
    return reports, models


def test_missing_reports_mock_contract(paths):
    # 伪造的 dataset.json 不应取代真实 CSV 统计。
    (paths[0] / "dataset.json").write_text('{"total_hours": 1}')
    with TestClient(create_app(False)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert set(health.json()) == {"status", "dataset_region", "models_ready"}
        assert health.json()["models_ready"] == dict.fromkeys(MOCKS, False)
        response = client.get("/api/dataset")
        assert response.status_code == 200
        ds = response.json()
        assert ds["sha256"].startswith(EXPECTED_SHA256_PREFIX)
        assert ds["total_hours"] == 50377 and ds["negative_price_hours"] == 539
        assert [ds["splits"][key]["hours"] for key in ("train", "validation", "test")] == [35051, 8758, 6568]
        for name, shape in REPORT_SHAPES.items():
            response = client.get(f"/api/{name}")
            assert response.status_code == 200 and response.json()["is_mock"] is True
            validate_shape(response.json(), shape)
        result = client.post("/api/dispatch/simulate", json={**SAMPLE, "algorithm": "不应冒用的名称"})
        assert result.status_code == 200
        assert result.json() == {
            "is_mock": True,
            "algorithm": "Mock 价差启发式",
            "state_id": -1,
            "action_id": 0,
            "action_name": "充电 (+0.5 MW)",
            "power_mw": 0.5,
        }


def test_profiles_contract_matches_member1_report_shape(paths):
    """成员 1 的扫描只提供验证指标，无法计算的聚类指标允许为 null。"""
    report = MOCKS["profiles"]()
    report["kmeans"]["sweep"] = [
        {"k": 2, "val_silhouette": 0.42},
        {"k": 3, "val_silhouette": None},
    ]
    report["kmeans"]["val"]["silhouette"] = None
    report["dbscan"]["val"]["silhouette"] = None
    (paths[0] / "profiles.json").write_text(json.dumps(report), encoding="utf-8")

    with TestClient(create_app(False)) as client:
        response = client.get("/api/profiles")
        assert response.status_code == 200
        assert response.json()["is_mock"] is False
        assert response.json()["kmeans"]["sweep"] == [
            {"k": 2, "val_silhouette": 0.42},
            {"k": 3, "val_silhouette": None},
        ]


@pytest.mark.parametrize("names", [("dispatch",), tuple(MOCKS)])
def test_report_sources_independent_of_simulator(paths, names):
    for name in names:
        payload = MOCKS[name]()
        if name == "dispatch":
            payload["sample_week_trajectory"] = []
        (paths[0] / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    with TestClient(create_app(False)) as client:
        assert client.get("/api/health").json()["models_ready"] == {name: name in names for name in MOCKS}
        assert client.get("/api/dispatch").json()["sample_week_trajectory"] == []
        for name in MOCKS:
            assert client.get(f"/api/{name}").json()["is_mock"] is (name not in names)
        assert client.post("/api/dispatch/simulate", json=SAMPLE).json()["is_mock"] is True


def test_bad_reports_and_missing_csv_are_isolated(paths, monkeypatch, caplog):
    (paths[0] / "profiles.json").write_text("{")
    (paths[0] / "dispatch.json").write_text('{"recommended_algorithm": false}')

    def missing_csv():
        raise FileNotFoundError()

    monkeypatch.setattr(service, "load_opsd_dk1", missing_csv)
    with TestClient(create_app(False)) as client:
        for endpoint, detail in [
            ("profiles", "profiles.json"),
            ("dispatch", "recommended_algorithm"),
            ("dataset", "opsd_dk1_hourly.csv"),
        ]:
            response = client.get(f"/api/{endpoint}")
            assert response.status_code == 503 and detail in response.json()["detail"]
        assert "profiles.json" in caplog.text and "recommended_algorithm" in caplog.text
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/prediction").json()["is_mock"] is True
        assert client.post("/api/dispatch/simulate", json=SAMPLE).json()["is_mock"] is True


@pytest.mark.parametrize("soc,hour", [(0, 0), (2, 23)])
def test_physical_edge_inputs(paths, soc, hour):
    with TestClient(create_app(False)) as client:
        result = client.post("/api/dispatch/simulate", json={**SAMPLE, "soc_mwh": soc, "hour": hour})
        assert result.status_code == 200
        assert result.json()["action_id"] == (0 if soc == 0 else 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("soc_mwh", 2.1),
        ("hour", 24),
        ("hour", 3.5),
        ("hour", True),
        ("price_now_eur_mwh", "no"),
        ("price_now_eur_mwh", float("nan")),
        ("pred_mean_24h_eur_mwh", float("inf")),
    ],
)
def test_invalid_inputs(paths, field, value):
    with TestClient(create_app(False)) as client:
        response = client.post(
            "/api/dispatch/simulate",
            content=json.dumps({**SAMPLE, field: value}),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", field]


def test_fixed_policy_and_encoder(paths, monkeypatch):
    # 测试替身只验证委托与查表，不能代替成员 3 的真实策略黄金样例。
    table = np.ones(service.rl_arbitrage.N_STATES, dtype=int)
    table[7] = 2
    joblib.dump(
        {"recommended_algorithm": "fixture", "policies": {"fixture": table}}, paths[1] / "dispatch.joblib"
    )
    with TestClient(create_app(False)) as client:
        # 显式模拟编码器不可用，避免成员 3 合入实现后本测试失效。
        def unavailable_encoder(**kwargs):
            raise NotImplementedError

        monkeypatch.setattr(service.rl_arbitrage, "encode_rl_state", unavailable_encoder)
        assert client.post("/api/dispatch/simulate", json=SAMPLE).status_code == 503

        def fixture_encoder(**values):
            assert values == {
                "soc_mwh": 0.5,
                "hour": 3,
                "price_now": -10,
                "roll_mean_24h": 25,
                "pred_mean_6h": 22,
                "pred_mean_24h": 28,
            }
            return 7

        monkeypatch.setattr(service.rl_arbitrage, "encode_rl_state", fixture_encoder)
        result = client.post("/api/dispatch/simulate", json=SAMPLE)
        assert result.status_code == 200
        assert result.json() == {
            "is_mock": False,
            "algorithm": "fixture",
            "state_id": 7,
            "action_id": 2,
            "action_name": "放电 (-0.5 MW)",
            "power_mw": -0.5,
        }
        bad = client.post("/api/dispatch/simulate", json={**SAMPLE, "algorithm": "unknown"})
        assert bad.status_code == 400
        assert client.get("/api/dispatch").json()["is_mock"] is True


class _DummyContinuousPolicy:
    def act_from_six_inputs(self, *, soc_mwh, hour, price_now, roll_mean_24h, pred_mean_6h, pred_mean_24h):
        return 0 if price_now < 0 else 1


def test_continuous_policy_dispatch_contract(paths):
    table = np.ones(service.rl_arbitrage.N_STATES, dtype=int)
    joblib.dump(
        {
            "recommended_algorithm": "continuous_fixture",
            "policies": {"tabular_fixture": table},
            "continuous_policies": {"continuous_fixture": _DummyContinuousPolicy()},
        },
        paths[1] / "dispatch.joblib",
    )
    with TestClient(create_app(False)) as client:
        res = client.post("/api/dispatch/simulate", json=SAMPLE)
        assert res.status_code == 200
        body = res.json()
        assert body["is_mock"] is False
        assert body["algorithm"] == "continuous_fixture"
        assert body["action_id"] == 0
        assert body["power_mw"] == 0.5
        assert 0 <= body["state_id"] < service.rl_arbitrage.N_STATES

        res_tab = client.post("/api/dispatch/simulate", json={**SAMPLE, "algorithm": "tabular_fixture"})
        assert res_tab.status_code == 200
        assert res_tab.json()["action_id"] == 1


@pytest.mark.parametrize("kind", ["bytes", "short", "action", "recommended"])
def test_invalid_policy_is_not_mock(paths, kind):
    path = paths[1] / "dispatch.joblib"
    if kind == "bytes":
        path.write_bytes(b"")
    else:
        table = [1] * service.rl_arbitrage.N_STATES
        if kind == "short":
            table.pop()
        if kind == "action":
            table[0] = 3
        joblib.dump(
            {
                "recommended_algorithm": "absent" if kind == "recommended" else "fixture",
                "policies": {"fixture": table},
            },
            path,
        )
    with TestClient(create_app(False)) as client:
        assert client.post("/api/dispatch/simulate", json=SAMPLE).status_code == 503
        assert client.get("/api/dispatch").json()["is_mock"] is True


@pytest.mark.parametrize("value", [True, "0.5", float("inf"), float("nan")])
def test_invalid_nullable_score(value):
    # 可空不等于可接受非法类型、无穷大或 NaN。
    report = service._mock_profiles()
    report["kmeans"]["sweep"] = [{"k": 2, "val_silhouette": value}]
    with pytest.raises(ValueError, match="val_silhouette"):
        validate_shape(report, REPORT_SHAPES["profiles"])


def test_sweep_required_fields_and_dbscan_coverage():
    # 整数零是有效分数，缺少验证分数键、覆盖率为空仍应报错。
    report = service._mock_profiles()
    row = {"k": 2, "val_silhouette": 0}
    report["kmeans"]["sweep"] = [row]
    validate_shape(report, REPORT_SHAPES["profiles"])
    del row["val_silhouette"]
    with pytest.raises(ValueError, match="val_silhouette 缺失"):
        validate_shape(report, REPORT_SHAPES["profiles"])
    row["val_silhouette"] = None
    report["dbscan"]["test"]["coverage"] = None
    with pytest.raises(ValueError, match="coverage"):
        validate_shape(report, REPORT_SHAPES["profiles"])
