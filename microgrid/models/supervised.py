"""Member 2: hourly market prediction and causal price forecasts for storage dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from microgrid.config import SEED, TEST_YEAR, TRAIN_END_YEAR, VAL_YEAR
from microgrid.data.opsd_loader import GridDataset
from microgrid.features.grid_features import (
    SUPERVISED_FEATURE_NAMES,
    MultiHorizonFeatureTable,
    SupervisedFeatureTable,
)

HISTORY_HOURS = 168
SECONDS_PER_HOUR = 3600
# These six public multi-horizon columns are forecasts indexed by target hour,
# with no as-of publication timestamps in the checked-in extract.
MULTI_FORECAST_COLUMNS = range(21, 27)
REGIME_COLUMN = SUPERVISED_FEATURE_NAMES.index("prev_day_regime")
NO_REGIME = "all_zero"
PREVIOUS_DAY_REGIME = "previous_day_regime"


@dataclass
class SupervisedResult:
    model_bundle: dict
    causal_pred_mean_6h: np.ndarray
    causal_pred_mean_24h: np.ndarray
    report: dict


def _utc_clock(ds: GridDataset) -> tuple[np.ndarray, np.ndarray]:
    clock = np.fromiter(
        (int(datetime.fromisoformat(value).timestamp()) for value in ds.utc_timestamps),
        dtype=np.int64,
        count=ds.n_hours,
    )
    gaps = np.diff(clock)
    if np.any(gaps <= 0):
        raise ValueError("UTC observations must be strictly increasing.")
    runs = np.r_[0, (gaps != SECONDS_PER_HOUR).cumsum()]
    return clock, runs


def _complete_windows(runs: np.ndarray, decisions: np.ndarray, horizon: int) -> np.ndarray:
    start = decisions - (HISTORY_HOURS - 1)
    end = decisions + horizon
    in_bounds = (start >= 0) & (end < len(runs))
    good = np.zeros(len(decisions), dtype=bool)
    good[in_bounds] = runs[start[in_bounds]] == runs[end[in_bounds]]
    return good


def _pipeline(estimator, columns: list[int], mode: str = NO_REGIME):
    # Keep the serialized model callable on an unchanged public feature matrix.
    transformers = [("observed", "passthrough", columns)]
    if mode == PREVIOUS_DAY_REGIME:
        transformers.append(
            ("regime", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [REGIME_COLUMN])
        )
    select = ColumnTransformer(transformers)
    return make_pipeline(select, clone(estimator))


def _classifiers() -> dict:
    svm = make_pipeline(StandardScaler(), LinearSVC(C=0.1, dual=False, random_state=SEED))
    return {
        "Dummy": [DummyClassifier(strategy="prior")],
        "Logistic": [
            make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000)) for c in (0.3, 3.0)
        ],
        "Linear SVM": [
            CalibratedClassifierCV(
                estimator=svm,
                method="sigmoid",
                cv=TimeSeriesSplit(n_splits=3),
                ensemble=True,
            )
        ],
        "Decision Tree": [
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=40, random_state=SEED)
            for depth in (6, 10)
        ],
        "Bagging": [
            BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=9, min_samples_leaf=35),
                n_estimators=32,
                max_samples=0.7,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "Random Forest": [
            RandomForestClassifier(
                n_estimators=64,
                max_depth=12,
                min_samples_leaf=16,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "AdaBoost": [AdaBoostClassifier(n_estimators=60, learning_rate=0.5, random_state=SEED)],
        "GBDT": [
            GradientBoostingClassifier(
                n_estimators=65,
                max_depth=2,
                min_samples_leaf=25,
                random_state=SEED,
            )
        ],
        "HistGBDT": [
            HistGradientBoostingClassifier(
                max_iter=125,
                max_leaf_nodes=leaves,
                min_samples_leaf=30,
                early_stopping=False,
                random_state=SEED,
            )
            for leaves in (15, 31)
        ]
        + [
            HistGradientBoostingClassifier(
                max_iter=260,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=30,
                l2_regularization=2.0,
                early_stopping=False,
                random_state=SEED,
            )
        ],
        "Ensemble (HistGBDT + Logistic)": [
            VotingClassifier(
                estimators=[
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            max_iter=260,
                            learning_rate=0.05,
                            max_leaf_nodes=31,
                            min_samples_leaf=30,
                            l2_regularization=2.0,
                            early_stopping=False,
                            random_state=SEED,
                        ),
                    ),
                    ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))),
                ],
                voting="soft",
                weights=[0.65, 0.35],
            )
        ],
    }


def _regressors() -> dict:
    return {
        "Dummy": [DummyRegressor(strategy="mean")],
        "Ridge": [make_pipeline(StandardScaler(), Ridge(alpha=alpha)) for alpha in (1.0, 30.0)],
        "Decision Tree": [
            DecisionTreeRegressor(max_depth=depth, min_samples_leaf=30, random_state=SEED)
            for depth in (6, 10)
        ],
        "Random Forest": [
            RandomForestRegressor(
                n_estimators=48,
                max_depth=14,
                min_samples_leaf=12,
                max_features=0.8,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "HistGBDT": [
            HistGradientBoostingRegressor(
                max_iter=135,
                max_leaf_nodes=leaves,
                min_samples_leaf=30,
                early_stopping=False,
                random_state=SEED,
            )
            for leaves in (15, 31)
        ]
        + [
            HistGradientBoostingRegressor(
                max_iter=280,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=2.0,
                early_stopping=False,
                random_state=SEED,
            )
        ],
        "Ensemble (HistGBDT + Ridge)": [
            VotingRegressor(
                estimators=[
                    (
                        "hgb",
                        HistGradientBoostingRegressor(
                            max_iter=280,
                            learning_rate=0.05,
                            max_leaf_nodes=31,
                            min_samples_leaf=25,
                            l2_regularization=2.0,
                            early_stopping=False,
                            random_state=SEED,
                        ),
                    ),
                    ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
                ],
                weights=[0.75, 0.25],
            )
        ],
    }


def _threshold(y: np.ndarray, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def _classification_metrics(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    return {
        "auc": float(roc_auc_score(y, prob)),
        "ap": float(average_precision_score(y, prob)),
        "f1": float(f1_score(y, prob >= threshold, zero_division=0)),
        "brier": float(brier_score_loss(y, prob)),
    }


def _curve_points(x: np.ndarray, y: np.ndarray, x_name: str, y_name: str) -> list[dict]:
    selected = np.linspace(0, len(x) - 1, min(350, len(x)), dtype=int)
    return [{x_name: float(x[i]), y_name: float(y[i])} for i in selected]


def _compare_inputs(candidates_by_input: dict, validation_keys: tuple[str, ...], *, maximize: bool) -> tuple:
    choose = max if maximize else min

    def score(candidate):
        return tuple(candidate[0][metric] for metric in validation_keys)

    best_by_input = {
        mode: choose(candidates, key=lambda name: score(candidates[name]))
        for mode, candidates in candidates_by_input.items()
    }
    mode = choose(best_by_input, key=lambda key: score(candidates_by_input[key][best_by_input[key]]))
    comparison = {
        "selected_input": mode,
        "selection_metric": validation_keys[0],
        "validation": {
            key: {"model": name, **candidates_by_input[key][name][0]} for key, name in best_by_input.items()
        },
    }
    return mode, best_by_input[mode], comparison


def _classification_candidates(
    X: np.ndarray, y: np.ndarray, columns: list[int], train: np.ndarray, val: np.ndarray, mode: str
) -> dict:
    candidates = {}
    for name, variants in _classifiers().items():
        ranked = []
        for variant in variants:
            fitted = _pipeline(variant, columns, mode).fit(X[train], y[train])
            probability = fitted.predict_proba(X[val])[:, 1]
            threshold = _threshold(y[val], probability)
            metrics = _classification_metrics(y[val], probability, threshold)
            ranked.append((metrics, threshold, variant))
        candidates[name] = max(ranked, key=lambda row: (row[0]["ap"], row[0]["auc"], row[0]["f1"]))
    return candidates


def _classify(
    X: np.ndarray, y: np.ndarray, columns: list[int], masks: tuple, modes: tuple[str, ...]
) -> tuple[dict, object]:
    train, val, test = masks
    candidates_by_input = {
        mode: _classification_candidates(X, y, columns, train, val, mode) for mode in modes
    }
    mode, selected, comparison = _compare_inputs(
        candidates_by_input,
        ("ap", "auc", "f1"),
        maximize=True,
    )
    candidates = candidates_by_input[mode]
    fitted_models, test_probabilities, rows = {}, {}, []
    for name, (metrics, threshold, variant) in candidates.items():
        fitted = _pipeline(variant, columns, mode).fit(X[train | val], y[train | val])
        probability = fitted.predict_proba(X[test])[:, 1]
        rows.append(
            {
                "model": name,
                "threshold": threshold,
                **{f"val_{key}": value for key, value in metrics.items()},
                **{
                    f"test_{key}": value
                    for key, value in _classification_metrics(y[test], probability, threshold).items()
                },
            }
        )
        fitted_models[name] = fitted
        test_probabilities[name] = probability
    probability = test_probabilities[selected]
    fpr, tpr, _ = roc_curve(y[test], probability)
    precision, recall, _ = precision_recall_curve(y[test], probability)
    return {
        "selected_model": selected,
        "selected_threshold": candidates[selected][1],
        "regime_comparison": comparison,
        "models": rows,
        "test_positive_rate": float(y[test].mean()),
        "test_roc_curve": _curve_points(fpr, tpr, "fpr", "tpr"),
        "test_pr_curve": _curve_points(recall, precision, "recall", "precision"),
    }, fitted_models[selected]


def _errors(y: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(root_mean_squared_error(y, prediction)),
        "r2": float(r2_score(y, prediction)),
    }


def _regression_row(name: str, validation: dict, test: dict, unit: str) -> dict:
    return {
        "model": name,
        f"val_mae_{unit}": validation["mae"],
        f"val_rmse_{unit}": validation["rmse"],
        "val_r2": validation["r2"],
        f"test_mae_{unit}": test["mae"],
        f"test_rmse_{unit}": test["rmse"],
        "test_r2": test["r2"],
    }


def _regression_candidates(
    X: np.ndarray, y: np.ndarray, columns: list[int], train: np.ndarray, val: np.ndarray, mode: str
) -> dict:
    candidates = {}
    for name, variants in _regressors().items():
        ranked = []
        for variant in variants:
            fitted = _pipeline(variant, columns, mode).fit(X[train], y[train])
            ranked.append((_errors(y[val], fitted.predict(X[val])), variant))
        candidates[name] = min(ranked, key=lambda row: (row[0]["mae"], row[0]["rmse"]))
    return candidates


def _regress(
    X: np.ndarray,
    y: np.ndarray,
    persistence: np.ndarray,
    columns: list[int],
    masks: tuple,
    unit: str,
    modes: tuple[str, ...],
) -> tuple[dict, object, np.ndarray]:
    train, val, test = masks
    candidates_by_input = {mode: _regression_candidates(X, y, columns, train, val, mode) for mode in modes}
    mode, selected, comparison = _compare_inputs(candidates_by_input, ("mae", "rmse"), maximize=False)
    candidates = candidates_by_input[mode]
    rows = [
        _regression_row(
            "Persistence", _errors(y[val], persistence[val]), _errors(y[test], persistence[test]), unit
        )
    ]
    models, predictions = {}, {}
    for name, (validation, variant) in candidates.items():
        fitted = _pipeline(variant, columns, mode).fit(X[train | val], y[train | val])
        prediction = fitted.predict(X[test])
        rows.append(_regression_row(name, validation, _errors(y[test], prediction), unit))
        models[name] = fitted
        predictions[name] = prediction
    report = {"selected_model": selected, "models": rows, "regime_comparison": comparison}
    return report, models[selected], predictions[selected]


def _trailing_price_mean(clock: np.ndarray, price: np.ndarray) -> np.ndarray:
    first = np.searchsorted(clock, clock - 23 * SECONDS_PER_HOUR)
    end = np.arange(1, len(price) + 1)
    total = np.r_[0.0, price.cumsum()]
    return (total[end] - total[first]) / (end - first)


def _horizon_forecast(
    ds: GridDataset,
    mh: MultiHorizonFeatureTable,
    horizon: int,
    runs: np.ndarray,
    baseline: np.ndarray,
) -> tuple[np.ndarray, dict, dict]:
    indices = mh.decision_indices
    y = mh.y_mean_6h if horizon == 6 else mh.y_mean_24h
    complete = _complete_windows(runs, indices, horizon)
    ends = np.minimum(indices + horizon, ds.n_hours - 1)
    # The current upstream regime model has no per-vintage provenance for the early years.
    columns = [i for i in range(mh.X.shape[1]) if i != REGIME_COLUMN and i not in MULTI_FORECAST_COLUMNS]
    hgb_l2 = HistGradientBoostingRegressor(
        max_iter=260,
        learning_rate=0.04,
        max_leaf_nodes=23,
        min_samples_leaf=35,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=SEED,
    )
    hgb_mae = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=260,
        learning_rate=0.04,
        max_leaf_nodes=23,
        min_samples_leaf=35,
        l2_regularization=3.0,
        early_stopping=False,
        random_state=SEED,
    )
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
    available = {
        "Ridge": ridge,
        "HistGBDT_L2": hgb_l2,
        "HistGBDT_MAE": hgb_mae,
        "Blend_HGB_Ridge": VotingRegressor(
            estimators=[("hgb_l2", hgb_l2), ("hgb_mae", hgb_mae), ("ridge", ridge)],
            weights=[0.45, 0.35, 0.20],
        ),
    }
    prediction = baseline.copy()
    models = {}
    yearly = []
    for year in np.unique(mh.decision_years):
        earlier = complete & (ds.years[ends] < year)
        current = complete & (mh.decision_years == year)
        if not earlier.any() or not current.any():
            continue
        historical = np.flatnonzero(earlier)
        cutoff = indices[historical[len(historical) * 4 // 5]]
        tune_train = earlier & (ends < cutoff)
        tune_validation = earlier & (indices >= cutoff)
        errors = {
            name: _errors(
                y[tune_validation],
                _pipeline(model, columns).fit(mh.X[tune_train], y[tune_train]).predict(mh.X[tune_validation]),
            )
            for name, model in available.items()
        }
        name = min(errors, key=lambda key: (errors[key]["mae"], errors[key]["rmse"]))
        fitted = _pipeline(available[name], columns).fit(mh.X[earlier], y[earlier])
        prediction[indices[current]] = fitted.predict(mh.X[current])
        models[int(year)] = fitted
        scored = current & (ds.years[ends] == year)
        yearly.append(
            {
                "forecast_year": int(year),
                "selected_model": name,
                "training_rows": int(earlier.sum()),
                "last_training_label_utc": ds.utc_timestamps[int(ends[earlier].max())],
                "last_training_label_local_year": int(ds.years[ends[earlier]].max()),
                "model_prediction_hours": int(current.sum()),
                "evaluated_hours": int(scored.sum()),
                "model": _errors(y[scored], prediction[indices[scored]]),
                "rolling_24h_baseline": _errors(y[scored], baseline[indices[scored]]),
                "selection_validation": errors,
            }
        )
    return (
        prediction,
        models,
        {
            "horizon_hours": horizon,
            "fallback": "trailing_24h_mean",
            "fallback_hours": int(ds.n_hours - sum(row["model_prediction_hours"] for row in yearly)),
            "yearly": yearly,
        },
    )


def _sample_week(ds: GridDataset, indices: np.ndarray, runs: np.ndarray) -> slice:
    # Pick by calendar and continuity before looking at the outcomes.
    for start in range(len(indices) - HISTORY_HOURS + 1):
        first, last = indices[start], indices[start + HISTORY_HOURS - 1]
        if (
            ds.weekdays[first] == 0
            and ds.hours[first] == 0
            and (last - first == HISTORY_HOURS - 1 and runs[first] == runs[last])
        ):
            return slice(start, start + HISTORY_HOURS)
    raise ValueError("The test partition must contain a continuous calendar week.")


def train_supervised_models(
    ds: GridDataset,
    sup: SupervisedFeatureTable,
    mh: MultiHorizonFeatureTable,
) -> SupervisedResult:
    """Select on 2019, refit on train + validation, and score the frozen 2020 holdout."""
    clock, runs = _utc_clock(ds)
    # Use only measured values known by decision hour, and known calendar fields.
    columns = [
        i
        for i, name in enumerate(SUPERVISED_FEATURE_NAMES)
        if i != REGIME_COLUMN and not name.startswith("load_forecast")
    ]
    valid = _complete_windows(runs, sup.target_indices - 1, 1)
    masks = (
        valid & (sup.target_years <= TRAIN_END_YEAR),
        valid & (sup.target_years == VAL_YEAR),
        valid & (sup.target_years == TEST_YEAR),
    )
    regime_levels = np.unique(sup.X[masks[0], REGIME_COLUMN])
    known_regimes = regime_levels[np.isfinite(regime_levels) & (regime_levels >= 0)]
    modes = (NO_REGIME, PREVIOUS_DAY_REGIME) if len(known_regimes) > 1 else (NO_REGIME,)
    with threadpool_limits(limits=2):
        classification, classifier = _classify(sup.X, sup.y_high_price, columns, masks, modes)
        price, price_model, price_predictions = _regress(
            sup.X,
            sup.y_price,
            ds.price_eur_mwh[sup.target_indices - 1],
            columns,
            masks,
            "eur_mwh",
            modes,
        )
        net, net_model, net_predictions = _regress(
            sup.X,
            sup.y_net_load,
            ds.net_load_mw[sup.target_indices - 1],
            columns,
            masks,
            "mw",
            modes,
        )
        baseline = _trailing_price_mean(clock, ds.price_eur_mwh)
        p6, models6, report6 = _horizon_forecast(ds, mh, 6, runs, baseline)
        p24, models24, report24 = _horizon_forecast(ds, mh, 24, runs, baseline)

    test = masks[2]
    targets = sup.target_indices[test]
    week = _sample_week(ds, targets, runs)
    task_regimes = {
        name: section["regime_comparison"]["selected_input"]
        for name, section in (
            ("high_price_classification", classification),
            ("price_regression", price),
            ("net_load_regression", net),
        )
    }
    report = {
        "is_mock": False,
        "high_price_classification": classification,
        "price_regression": price,
        "net_load_regression": net,
        "sample_week_price_forecast": [
            {
                "timestamp": ds.local_timestamps[int(idx)],
                "actual_price": float(actual),
                "predicted_price": float(predicted),
            }
            for idx, actual, predicted in zip(
                targets[week], sup.y_price[test][week], price_predictions[week], strict=True
            )
        ],
        "sample_week_net_load_forecast": [
            {
                "timestamp": ds.local_timestamps[int(idx)],
                "actual_net_load_mw": float(actual),
                "predicted_net_load_mw": float(predicted),
            }
            for idx, actual, predicted in zip(
                targets[week], sup.y_net_load[test][week], net_predictions[week], strict=True
            )
        ],
        "multi_horizon_price": {"6h": report6, "24h": report24},
        "evaluation": {
            "dataset_sha256": ds.sha256,
            "train_years": [int(ds.years.min()), TRAIN_END_YEAR],
            "validation_year": VAL_YEAR,
            "test_year": TEST_YEAR,
            "eligible_rows": dict(
                zip(("train", "validation", "test"), (int(mask.sum()) for mask in masks), strict=True)
            ),
            "non_hourly_utc_transitions": int(runs[-1]),
            "one_hour_rows_excluded_for_gaps": int((~valid).sum()),
            "one_hour_regime": classification["regime_comparison"]["selected_input"]
            if len(set(task_regimes.values())) == 1
            else "mixed",
            "one_hour_regime_by_task": task_regimes,
            "one_hour_available_regimes": known_regimes.astype(int).tolist(),
            "multi_horizon_regime": "excluded_without_yearly_vintage",
            "load_forecast_columns": "excluded_without_as_of_publication_time",
        },
    }
    return SupervisedResult(
        model_bundle={
            "high_price_classifier": classifier,
            "high_price_threshold": classification["selected_threshold"],
            "price_regressor": price_model,
            "net_load_regressor": net_model,
            "price_mean_6h_models_by_year": models6,
            "price_mean_24h_models_by_year": models24,
            "dataset_sha256": ds.sha256,
            "one_hour_feature_names": SUPERVISED_FEATURE_NAMES,
            "one_hour_regime_by_task": task_regimes,
        },
        causal_pred_mean_6h=p6,
        causal_pred_mean_24h=p24,
        report=report,
    )
