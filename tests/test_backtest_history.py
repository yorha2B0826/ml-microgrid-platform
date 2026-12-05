from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import db
from backend.main import app
from backend.routers import backtest
from backend.schemas import BacktestRequest

BASE_URL = "/api/v1/backtest"


def use_database(url, monkeypatch):
    engine = create_engine(url)
    sessions = sessionmaker(bind=engine)
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(backtest, "SessionLocal", sessions)
    return engine, sessions


def test_snapshot_survives_database_reopen(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'history.db').as_posix()}"
    engine, _ = use_database(url, monkeypatch)
    with TestClient(app) as client:
        response = client.post(f"{BASE_URL}/run", json={"rl_policy": "sarsa", "cost_bps": 25})
        assert response.status_code == 200
        saved = response.json()
        assert saved["params"]["cost_bps"] == 25
        assert saved["mode"] == "mock"
        assert len(saved["curves"]["dates"]) > 4
        assert len({len(series) for series in saved["curves"].values()}) == 1
        newer = client.post(f"{BASE_URL}/run", json={"rl_policy": "full_invest"}).json()
        assert newer["curves"]["strategy_nav"] != saved["curves"]["strategy_nav"]
        assert not newer["q_table_heatmap"]
    engine.dispose()

    reopened, _ = use_database(url, monkeypatch)
    with TestClient(app) as client:
        rows = client.get(f"{BASE_URL}/history").json()
        assert [row["run_id"] for row in rows] == [newer["run_id"], saved["run_id"]]
        assert rows[1]["has_snapshot"] is True
        assert "curves" not in rows[1]
        assert client.get(f"{BASE_URL}/history/{saved['run_id']}").json() == saved
        assert client.get(f"{BASE_URL}/history", params={"limit": 0}).status_code == 422
    reopened.dispose()


def test_legacy_history_is_preserved_without_inventing_curves(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}"
    engine, sessions = use_database(url, monkeypatch)
    db.BacktestRecord.__table__.create(engine)
    with sessions.begin() as session:
        session.add(
            db.BacktestRecord(
                created_at=datetime.now(UTC),
                params_json=BacktestRequest().model_dump_json(),
                metrics_json='{"sharpe": 1.2}',
                elapsed_ms=3,
            )
        )

    with TestClient(app) as client:
        legacy = client.get(f"{BASE_URL}/history").json()[0]
        assert legacy["metrics"] == {"sharpe": 1.2}
        assert legacy["has_snapshot"] is False
        assert legacy["mode"] is None
        response = client.get(f"{BASE_URL}/history/{legacy['run_id']}")
        assert response.status_code == 404
        assert response.json() == {"detail": "snapshot_unavailable"}
        assert client.get(f"{BASE_URL}/history/9999").json() == {"detail": "run_not_found"}
    engine.dispose()
