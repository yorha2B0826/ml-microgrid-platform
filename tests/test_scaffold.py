"""Scaffold integrity tests for dataset, anti-leakage splits, stub contracts, and Mock API."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from charging.backtest.engine import Garage, episodes, evaluate, replay
from charging.backtest.oracle import energy_upper_bound
from charging.config import RAW_DATA
from charging.data.source import Session, local_midnight, read_data
from charging.features.sessions import context_features, input_features, profile_features
from charging.models.profiles import train_profiles
from charging.models.reference import train_supervised
from charging.models.rl import empirical_value_iteration, train_td
from charging.models.supervised import fit_arrival, run_supervised
from charging.validation.time import available_before, split


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(serve_frontend=False)) as http:
        yield http


def test_dataset_integrity_and_causal_time_split():
    sessions, raw = read_data(RAW_DATA)
    assert raw == 16117
    assert len(sessions) > 16000
    sets = split(sessions)
    assert len(sets["train"]) == 10607
    assert len(sets["validation"]) == 2475
    assert len(sets["test"]) == 3034
    start = date(2020, 7, 1)
    assert all(
        row.date < start and row.departure <= local_midnight(start)
        for row in available_before(sessions, start)
    )
    assert max(x.departure for x in sets["train"]) <= min(x.arrival for x in sets["validation"])
    assert max(x.departure for x in sets["validation"]) <= min(x.arrival for x in sets["test"])


def test_base_input_features_ignore_post_arrival_outcomes():
    base = Session(10, 11, date(2020, 6, 12), 9.0, 4, 2.0, -1.0, -1.0, True)
    changed = Session(10, 25, base.date, base.hour, base.weekday, 200.0, -1.0, -1.0, True)
    feats_base = input_features([base])
    feats_changed = input_features([changed])
    assert feats_base.shape == (1, 7)
    assert (feats_base == feats_changed).all()


def test_unfinished_module_stubs_raise_not_implemented():
    sample = Session(10, 12, date(2020, 6, 12), 9.0, 4, 8.0, 2.0, 10.0, False)
    with pytest.raises(NotImplementedError):
        profile_features([sample])
    with pytest.raises(NotImplementedError):
        context_features([sample])
    with pytest.raises(NotImplementedError):
        train_profiles({}, 42)
    with pytest.raises(NotImplementedError):
        train_supervised({}, 42)
    with pytest.raises(NotImplementedError):
        fit_arrival([sample], 42)
    with pytest.raises(NotImplementedError):
        run_supervised({}, 42)
    with pytest.raises(NotImplementedError):
        empirical_value_iteration([], 42)
    with pytest.raises(NotImplementedError):
        train_td([], [], "Q-learning", 42, 10)
    with pytest.raises(NotImplementedError):
        energy_upper_bound(None)
    with pytest.raises(NotImplementedError):
        replay(None, 0)
    with pytest.raises(NotImplementedError):
        evaluate([], 0)
    # Verify episodes() helper works and Garage methods are stubbed
    eps = episodes([sample], date(2020, 6, 12), date(2020, 6, 13), [[8.0, 2.0, 1.0]])
    assert len(eps) == 0 or isinstance(Garage(eps[0]), Garage)


def test_mock_api_endpoints_ready(client):
    assert client.get("/api/health").json()["status"] == "ready"
    dataset = client.get("/api/dataset").json()
    assert dataset["raw"] == 16117
    assert dataset["splits"]["test"]["sessions"] == 3034
    assert client.get("/api/profiles/report").status_code == 200
    assert client.get("/api/prediction/report").status_code == 200
    pred = client.post(
        "/api/prediction/session",
        json={"arrival": "2021-08-11T10:00", "device": "DC", "declared_hours": 1.0, "declared_kwh": 8.0},
    )
    assert pred.status_code == 200
    assert pred.json()["predicted_kwh"] >= 0
    dispatch = client.get("/api/dispatch/report").json()
    first_window = dispatch["strategies"]["FIFO"]["episodes"][0]["start"]
    assert client.get(f"/api/dispatch/replay/{first_window}?strategy=Q-learning").status_code == 200
    assert client.get("/api/dispatch/replay/unknown").status_code == 404
    assert client.get(f"/api/dispatch/replay/{first_window}?strategy=invalid").status_code == 422
