from fastapi.testclient import TestClient

from backend.main import app
from backend.mock_backtest import demo_q_table


def test_regime_date_range_filters_both_charts() -> None:
    with TestClient(app) as client:
        url = "/api/v1/regime/overview"
        response = client.get(url, params={"start_date": "2026-12-02", "end_date": "2026-12-02"})
        assert response.status_code == 200
        data = response.json()
        for field in ("timeline", "scatter_2d"):
            assert [row["date"] for row in data[field]] == ["2026-12-02"]
        assert data["elbow_curve"]
        assert client.get(url, params={"start_date": "2026-12-03"}).json()["timeline"] == []
        assert client.get(url, params={"start_date": "bad-date"}).status_code == 422
        reversed_dates = client.get(
            url, params={"start_date": "2026-12-02", "end_date": "2026-12-01"}
        )
        assert reversed_dates.status_code == 422


def test_diagnosis_respects_requested_inputs_in_mock_mode() -> None:
    with TestClient(app) as client:
        response = client.get(
            "/api/v1/diagnose/sz.000001",
            params={"trade_date": "2026-12-01", "rl_policy": "sarsa"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["symbol"] == "sz.000001"
        assert data["trade_date"] == "2026-12-01"
        assert data["rl_decision"]["policy"] == "sarsa"
        assert len(data["rl_decision"]["q_values"]) == 4
        assert data["shap_waterfall"]["features"]


def test_mock_q_table_covers_every_state_and_action() -> None:
    actions = (0.0, 0.3, 0.7, 1.0)
    for policy in ("q_learning", "sarsa"):
        rows = demo_q_table(policy)
        assert [row.state_id for row in rows] == list(range(27))
        for row in rows:
            assert row.state_id == 9 * row.regime_id + 3 * row.signal_bin + row.dd_bin
            assert len(row.q_values) == len(actions)
            assert row.q_values[actions.index(row.best_action)] == max(row.q_values)
