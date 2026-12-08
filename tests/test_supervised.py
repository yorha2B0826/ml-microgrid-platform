import numpy as np
import pandas as pd
import pytest

from quant.models.meta_labeling import MetaLabelingClassifier, apply_triple_barrier
from quant.models.supervised import outer_splits, rank_candidates


def test_triple_barrier_uses_open_entry_and_conservative_daily_order() -> None:
    dates = pd.bdate_range("2024-01-02", periods=6)
    panel = pd.DataFrame(
        [
            (date, symbol, 100.0, 105.0, 95.0, 100.0, 1, True)
            for date in dates
            for symbol in ("gap", "double", "timeout", "missing", "suspended")
        ],
        columns=["date", "symbol", "open", "high", "low", "close", "tradestatus", "is_tradable"],
    )
    panel.loc[panel["date"].eq(dates[1]), "high"] = 135.0  # Entry-day high cannot trigger exits.
    panel.loc[
        panel["date"].eq(dates[2]) & panel["symbol"].eq("gap"), ["open", "high", "low", "close"]
    ] = [125.0, 130.0, 90.0, 125.0]
    panel.loc[panel["date"].eq(dates[2]) & panel["symbol"].eq("double"), ["high", "low"]] = [
        125.0,
        80.0,
    ]
    panel.loc[panel["date"].eq(dates[3]) & panel["symbol"].eq("timeout"), "close"] = 103.0
    panel.loc[panel["date"].eq(dates[2]) & panel["symbol"].eq("missing"), "open"] = np.nan
    panel.loc[panel["date"].eq(dates[2]) & panel["symbol"].eq("suspended"), "tradestatus"] = 0
    labels = panel.join(
        apply_triple_barrier(panel, pd.Series(0.10, index=panel.index), max_holding_days=2)
    )
    first = labels.loc[labels["date"].eq(dates[0])].set_index("symbol")
    assert first.at["gap", "meta_label"] == 1
    assert first.at["gap", "realized_return"] == pytest.approx(0.25)
    assert first.at["gap", "barrier_hit_date"] == dates[2]
    assert not first.at["gap", "both_barriers_hit"]
    assert first.at["double", "meta_label"] == 0
    assert first.at["double", "realized_return"] == pytest.approx(-0.15)
    assert first.at["double", "both_barriers_hit"]
    assert first.at["timeout", "meta_label"] == 0
    assert first.at["timeout", "realized_return"] == pytest.approx(0.03)
    assert first.at["timeout", "barrier_hit_date"] == dates[3]
    assert pd.isna(first.at["missing", "meta_label"])
    assert first.at["suspended", "barrier_hit_date"] == dates[3]
    assert labels.loc[labels["date"].eq(dates[-1]), "meta_label"].isna().all()


def test_outer_splits_include_latest_tail_with_no_label_overlap() -> None:
    dates = pd.bdate_range("2022-01-03", periods=581)
    ends = pd.Series(dates).shift(-6)
    panel = pd.DataFrame({"date": dates, "alpha_label_end": ends})
    full, tail = outer_splits(panel)
    assert len(full.test_idx) == 63
    assert len(tail.test_idx) == 4
    assert set(full.test_idx).isdisjoint(tail.test_idx)
    assert tail.test_end == dates[-1]
    for split in (full, tail):
        assert panel.iloc[split.train_idx]["alpha_label_end"].max() < split.test_start


def test_tied_alpha_scores_keep_a_deterministic_top_decile() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "symbol": list("kabcdefghij"),
            "score": 0.1,
        }
    )
    ranked = rank_candidates(frame, "score")
    assert ranked.loc[ranked["alpha_selected"], "symbol"].tolist() == ["a", "b"]
    assert ranked["alpha_rank_pct"].iloc[0] == 1


def test_platt_calibrator_is_strictly_monotonic_even_on_inverted_calibration_fold() -> None:
    x_vals = np.linspace(-2.0, 2.0, 80)
    X_train = pd.DataFrame({"f1": x_vals})
    y_train = pd.Series((x_vals > 0.0).astype(int))
    clf = MetaLabelingClassifier(model_type="lr", random_state=42).fit(X_train, y_train)
    # Deliberately anti-correlated labels on a noisy calibration slice
    y_cal_inverted = pd.Series((x_vals < 0.0).astype(int))
    clf.fit_calibration(X_train, y_cal_inverted)
    assert clf.calibrator is not None and clf.calibrator[0] >= 0.05
    probs = clf.predict_proba(X_train)
    assert np.all(np.diff(probs) > 0.0)
    assert np.all((probs > 0.0) & (probs < 1.0))
