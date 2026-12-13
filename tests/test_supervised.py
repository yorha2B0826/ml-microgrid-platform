from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score

from microgrid.features.grid_features import MultiHorizonFeatureTable
from microgrid.models.supervised import (
    NO_REGIME,
    PREVIOUS_DAY_REGIME,
    REGIME_COLUMN,
    _compare_inputs,
    _complete_windows,
    _horizon_forecast,
    _pipeline,
    _threshold,
    _trailing_price_mean,
    _utc_clock,
)


def test_regime_mode_selection_uses_validation_and_prefers_baseline_on_ties() -> None:
    alternatives = {
        NO_REGIME: {"base": ({"ap": 0.9, "mae": 2.0}, None)},
        PREVIOUS_DAY_REGIME: {"with_regime": ({"ap": 0.9, "mae": 1.8}, None)},
    }
    mode, model, comparison = _compare_inputs(alternatives, ("ap",), maximize=True)
    assert (mode, model) == (NO_REGIME, "base")
    assert comparison["validation"][PREVIOUS_DAY_REGIME]["ap"] == 0.9
    assert _compare_inputs(alternatives, ("mae",), maximize=False)[:2] == (
        PREVIOUS_DAY_REGIME,
        "with_regime",
    )


def test_selected_regime_columns_are_categorical_and_absent_from_baseline() -> None:
    X = np.zeros((6, REGIME_COLUMN + 1))
    X[:, REGIME_COLUMN] = [10, 20, 40, 10, 20, 40]
    y = np.array([0, 1, 0, 0, 1, 0])
    baseline = _pipeline(LinearRegression(), [0]).fit(X, y)
    with_regime = _pipeline(LinearRegression(), [0], PREVIOUS_DAY_REGIME).fit(X, y)
    np.testing.assert_allclose(baseline.predict(X), 1 / 3)
    np.testing.assert_allclose(with_regime.predict(X), y, atol=1e-12)
    X[0, REGIME_COLUMN] = 99
    assert np.isfinite(with_regime.predict(X[:1])).all()


def test_gap_excludes_windows_but_not_the_next_same_run_window() -> None:
    start = datetime(2019, 12, 1, tzinfo=UTC)
    timestamps = [(start + timedelta(hours=i + (i >= 200))).isoformat() for i in range(400)]
    ds = SimpleNamespace(utc_timestamps=timestamps, n_hours=len(timestamps))
    _, runs = _utc_clock(ds)

    assert _complete_windows(runs, np.array([167, 198, 199, 367, 399]), 1).tolist() == [
        True,
        True,
        False,
        True,
        False,
    ]
    assert _complete_windows(runs, np.array([174, 175, 176, 367]), 24).tolist() == [
        True,
        True,
        False,
        True,
    ]


def test_threshold_uses_the_best_available_f1_cutoff() -> None:
    labels = np.array([0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.3, 0.4, 0.5, 0.8])
    cutoff = _threshold(labels, probabilities)
    assert cutoff == 0.3
    assert f1_score(labels, probabilities >= cutoff) > f1_score(labels, probabilities >= 0.5)


def test_multihorizon_ignores_labels_which_finish_in_the_predicted_year() -> None:
    start = datetime(2015, 12, 10, tzinfo=UTC)
    times = [start + timedelta(hours=i) for i in range(1056)]
    values = np.arange(len(times))
    ds = SimpleNamespace(
        utc_timestamps=[time.isoformat() for time in times],
        n_hours=len(times),
        years=np.array([time.year for time in times]),
    )
    clock, runs = _utc_clock(ds)
    price = np.sin(values / 4) + np.cos(values / 30)
    baseline = _trailing_price_mean(clock, price)
    indices = values[168:-25]
    horizon = np.mean(price[indices[:, None] + np.arange(1, 25)], axis=1)
    X = np.zeros((len(indices), 34))
    X[:, 8] = price[indices]
    features = MultiHorizonFeatureTable(X, horizon, horizon, indices, ds.years[indices])

    output, _, report = _horizon_forecast(ds, features, 24, runs, baseline)
    tampered = features.y_mean_24h.copy()
    tampered[ds.years[indices + 24] == 2016] += 10_000
    changed, _, _ = _horizon_forecast(ds, replace(features, y_mean_24h=tampered), 24, runs, baseline)
    np.testing.assert_array_equal(output, changed)
    assert report["yearly"][0]["forecast_year"] == 2016
    assert report["yearly"][0]["last_training_label_local_year"] == 2015
    assert report["yearly"][0]["training_rows"] < int(np.sum(ds.years[indices] == 2015))
    assert np.all(output[ds.years == 2015] == baseline[ds.years == 2015])
