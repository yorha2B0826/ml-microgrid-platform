"""Fit and score the supervised stages with chronological, purged validation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.config import DEFAULT_CONFIG, FEATURES_DATA_DIR, PROCESSED_DATA_DIR
from quant.factors.alpha_factors import ALPHA_FACTOR_COLS, TRADING_DAYS_PER_YEAR
from quant.factors.neutralize import neutralize_cross_section
from quant.models.alpha import AlphaModelType, AlphaPredictor
from quant.models.meta_labeling import MetaLabelingClassifier, MetaModelType, apply_triple_barrier
from quant.validation.walk_forward import PurgedWalkForwardSplit, PurgedWalkForwardSplitter

ALPHA_MODELS: tuple[AlphaModelType, ...] = ("ridge", "gbdt", "lightgbm")
META_MODELS: tuple[MetaModelType, ...] = ("lr", "svm", "rf")
ALPHA_SCORE_COLS = {
    "ridge": "alpha_score_ridge",
    "gbdt": "alpha_score_gbdt",
    "lightgbm": "alpha_score_lgbm",
}
DEFAULT_ALPHA = "lightgbm"
DEFAULT_META = "rf"
KEY = ["date", "symbol"]
TOP_PCT = 0.10
SEED = 42


@dataclass
class FoldResult:
    scores: pd.DataFrame
    alpha_models: dict[str, AlphaPredictor]
    meta_models: dict[str, MetaLabelingClassifier]
    audit: dict


def load_training_panel() -> tuple[pd.DataFrame, dict]:
    """Use the archived factor set and repair any dates affected by future cap fills."""
    factors = pd.read_parquet(
        FEATURES_DATA_DIR / "factors_neutral.parquet",
        columns=[*KEY, "raw_vol_20d", *ALPHA_FACTOR_COLS],
    )
    quotes = pd.read_parquet(
        PROCESSED_DATA_DIR / "market_panel.parquet",
        columns=[
            *KEY,
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "turnover",
            "tradestatus",
            "is_tradable",
            "log_market_cap",
        ],
    )
    for frame in (quotes, factors):
        frame["date"] = pd.to_datetime(frame["date"])
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Panel dates and symbols must be non-null and jointly unique.")

    quotes = quotes.sort_values(KEY).reset_index(drop=True)
    cap = quotes["amount"].div(quotes["turnover"].where(quotes["turnover"] > 0)).mul(100)
    safe_cap = cap.groupby(quotes["symbol"], sort=False).ffill()
    safe_log = np.log(safe_cap.where(safe_cap > 0))
    changed = ~np.isclose(quotes["log_market_cap"], safe_log, equal_nan=True)
    affected_dates = quotes.loc[changed, "date"].unique()
    if len(affected_dates):
        raw = pd.read_parquet(FEATURES_DATA_DIR / "factors_raw.parquet")
        raw["date"] = pd.to_datetime(raw["date"])
        cap_map = quotes.loc[quotes["date"].isin(affected_dates), KEY].assign(
            log_market_cap=safe_log
        )
        affected = raw.loc[raw["date"].isin(affected_dates)].drop(columns="log_market_cap")
        repaired = neutralize_cross_section(
            affected.merge(cap_map, on=KEY, validate="one_to_one"), ALPHA_FACTOR_COLS
        )
        factors = pd.concat(
            [
                factors.loc[~factors["date"].isin(affected_dates)],
                repaired[factors.columns],
            ]
        )

    panel = quotes.merge(factors, on=KEY, how="left", validate="one_to_one")
    panel[ALPHA_FACTOR_COLS] = panel[ALPHA_FACTOR_COLS].replace([np.inf, -np.inf], np.nan)
    for column in ALPHA_FACTOR_COLS:
        if panel[column].notna().sum() == 0:
            raise ValueError(f"Entire factor is missing: {column}")

    panel = panel.join(
        apply_triple_barrier(
            panel,
            panel["raw_vol_20d"] / np.sqrt(TRADING_DAYS_PER_YEAR),
            DEFAULT_CONFIG.take_profit_k,
            DEFAULT_CONFIG.stop_loss_k,
            DEFAULT_CONFIG.max_holding_days,
        )
    )

    # By date rather than per-stock row offset, so a missing session cannot change the horizon.
    calendar = pd.DatetimeIndex(panel["date"].unique())
    dates = pd.Series(calendar, index=calendar)
    for name, lag in (("entry", 1), ("exit", DEFAULT_CONFIG.forward_horizon + 1)):
        session = panel["date"].map(dates.shift(-lag))
        lookup = pd.MultiIndex.from_arrays([session, panel["symbol"]], names=KEY)
        trade_open = panel.loc[panel["tradestatus"].eq(1)].set_index(KEY)["open"]
        panel[f"{name}_open"] = trade_open.reindex(lookup).to_numpy()
        if name == "exit":
            panel["alpha_label_end"] = session

    panel["forward_return"] = panel["exit_open"].div(panel["entry_open"]).sub(1)
    panel["forward_return"] = panel["forward_return"].where(panel["is_tradable"])
    panel["target"] = panel["forward_return"].sub(
        panel.groupby("date")["forward_return"].transform("mean")
    )
    panel["eligible"] = (
        panel["tradestatus"].eq(1)
        & panel["volume"].gt(0)
        & panel[ALPHA_FACTOR_COLS].notna().sum(axis=1).ge(len(ALPHA_FACTOR_COLS) // 2)
    )
    audit = {
        "panel_rows": len(panel),
        "market_sessions": len(calendar),
        "first_date": str(calendar[0].date()),
        "last_date": str(calendar[-1].date()),
        "capital_rows_corrected": int(changed.sum()),
        "capital_dates_recomputed": len(affected_dates),
        "factor_coverage": panel[ALPHA_FACTOR_COLS].notna().mean().to_dict(),
        "both_barriers_hit_events": int(panel["both_barriers_hit"].sum()),
    }
    return panel, audit


def outer_splits(panel: pd.DataFrame) -> list[PurgedWalkForwardSplit]:
    config = DEFAULT_CONFIG
    kwargs = {
        "train_days": config.train_window_days,
        "purge_days": 0,
        "embargo_days": config.embargo_days,
    }
    splits = list(
        PurgedWalkForwardSplitter(test_days=config.test_window_days, **kwargs).split(
            panel["date"], panel["alpha_label_end"]
        )
    )
    if not splits:
        raise ValueError("Not enough market dates for the configured walk-forward.")
    remaining_dates = panel.loc[panel["date"].gt(splits[-1].test_end), "date"].nunique()
    if remaining_dates:
        dates_needed = config.train_window_days + config.embargo_days + remaining_dates
        tail = panel["date"].unique()[-dates_needed:]
        indexer = np.flatnonzero(panel["date"].isin(tail))
        subset = panel.iloc[indexer]
        (partial,) = list(
            PurgedWalkForwardSplitter(test_days=remaining_dates, **kwargs).split(
                subset["date"], subset["alpha_label_end"]
            )
        )
        splits.append(
            PurgedWalkForwardSplit(
                fold=len(splits),
                train_idx=indexer[partial.train_idx],
                test_idx=indexer[partial.test_idx],
                train_start=partial.train_start,
                train_end=partial.train_end,
                test_start=partial.test_start,
                test_end=partial.test_end,
            )
        )
    return splits


def rank_candidates(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    ranked = frame.sort_values(["date", score_col, "symbol"], ascending=[True, False, True]).copy()
    group = ranked.groupby("date", sort=False)
    ordinal = group.cumcount()
    count = group["symbol"].transform("size")
    ranked["alpha_rank_pct"] = (count - ordinal) / count
    ranked["alpha_selected"] = ordinal < np.ceil(count * TOP_PCT)
    return ranked


def _alpha_fit(panel: pd.DataFrame, model: AlphaModelType) -> AlphaPredictor:
    samples = panel.loc[panel["eligible"] & panel["target"].notna()]
    return AlphaPredictor(model, SEED).fit(samples[ALPHA_FACTOR_COLS], samples["target"])


def _historical_candidates(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Generate the meta training cohort using predictions from earlier fitted Alpha models."""
    split = PurgedWalkForwardSplitter(
        train_days=252,
        test_days=42,
        purge_days=0,
        embargo_days=DEFAULT_CONFIG.embargo_days,
    )
    candidates = []
    for fold in split.split(panel["date"], panel["alpha_label_end"]):
        alpha = _alpha_fit(panel.iloc[fold.train_idx], DEFAULT_ALPHA)
        scores = panel.iloc[fold.test_idx].loc[lambda x: x["eligible"]].copy()
        scores["score"] = alpha.predict(scores[ALPHA_FACTOR_COLS])
        ranked = rank_candidates(scores, "score")
        candidates.append(ranked.loc[ranked["alpha_selected"]])
    if not candidates:
        raise ValueError("No inner folds were available for meta-label training.")
    history = pd.concat(candidates, ignore_index=True)
    return history.loc[history["barrier_hit_date"].lt(cutoff)]


def _fit_meta_models(history: pd.DataFrame) -> tuple[dict[str, MetaLabelingClassifier], dict]:
    dates = history["date"].sort_values().unique()
    if len(dates) < 100:
        raise ValueError("At least 100 dated candidate sessions are needed for meta training.")
    train = history.loc[history["barrier_hit_date"].lt(dates[-84])]
    calibration = history.loc[
        history["date"].ge(dates[-84]) & history["barrier_hit_date"].lt(dates[-42])
    ]
    selection = history.loc[history["date"].ge(dates[-42])]
    for name, frame in (("train", train), ("calibration", calibration), ("threshold", selection)):
        if frame.empty or (name != "threshold" and frame["meta_label"].nunique() != 2):
            raise ValueError(f"Insufficient outcome variation in the meta {name} window.")

    models, thresholds = {}, {}
    net_return = selection["realized_return"].to_numpy() - (
        2 * DEFAULT_CONFIG.single_side_cost_bps / 10_000
    )
    for name in META_MODELS:
        model = MetaLabelingClassifier(name, SEED).fit(
            train[ALPHA_FACTOR_COLS], train["meta_label"]
        )
        model.fit_calibration(calibration[ALPHA_FACTOR_COLS], calibration["meta_label"])
        prob = model.predict_proba(selection[ALPHA_FACTOR_COLS])
        choices = []
        for threshold in (0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75):
            keep = prob >= threshold
            if keep.mean() >= 0.10:
                choices.append((float(np.where(keep, net_return, 0.0).mean()), threshold))
        thresholds[name] = max(choices)[1]
        models[name] = model
    return models, {
        "meta_train_rows": len(train),
        "meta_calibration_rows": len(calibration),
        "meta_threshold_rows": len(selection),
        "meta_train_max_label_end": str(train["barrier_hit_date"].max().date()),
        "meta_calibration_start": str(calibration["date"].min().date()),
        "meta_calibration_max_label_end": str(calibration["barrier_hit_date"].max().date()),
        "meta_threshold_start": str(selection["date"].min().date()),
        "meta_threshold_max_label_end": str(selection["barrier_hit_date"].max().date()),
        "meta_thresholds": thresholds,
    }


def train_fold(panel: pd.DataFrame, fold: PurgedWalkForwardSplit) -> FoldResult:
    train = panel.iloc[fold.train_idx]
    test = panel.iloc[fold.test_idx].loc[lambda x: x["eligible"]].copy()
    alpha_models = {}
    for name in ALPHA_MODELS:
        alpha = _alpha_fit(train, name)
        test[ALPHA_SCORE_COLS[name]] = alpha.predict(test[ALPHA_FACTOR_COLS])
        alpha_models[name] = alpha
    ranked = rank_candidates(test, ALPHA_SCORE_COLS[DEFAULT_ALPHA])

    # Keep the complete session calendar for inner validation, before outer label purging.
    historical = panel.loc[panel["date"].between(fold.train_start, fold.train_end)]
    history = _historical_candidates(historical, fold.test_start)
    meta_models, audit = _fit_meta_models(history)
    for name, model in meta_models.items():
        ranked[f"meta_prob_{name}"] = model.predict_proba(ranked[ALPHA_FACTOR_COLS])

    ranked["meta_win_prob"] = ranked[f"meta_prob_{DEFAULT_META}"]
    ranked["fold"] = fold.fold
    return FoldResult(
        ranked[
            [
                *KEY,
                *ALPHA_SCORE_COLS.values(),
                "alpha_rank_pct",
                "alpha_selected",
                "meta_win_prob",
                *(f"meta_prob_{name}" for name in META_MODELS),
                "target",
                "forward_return",
                "meta_label",
                "realized_return",
                "is_tradable",
                "fold",
            ]
        ],
        alpha_models,
        meta_models,
        {
            "fold": fold.fold,
            "train_start": str(fold.train_start.date()),
            "train_end": str(fold.train_end.date()),
            "test_start": str(fold.test_start.date()),
            "test_end": str(fold.test_end.date()),
            "max_alpha_label_end": str(train["alpha_label_end"].max().date()),
            "alpha_train_rows": int((train["eligible"] & train["target"].notna()).sum()),
            "scored_rows": len(ranked),
            **audit,
        },
    )
