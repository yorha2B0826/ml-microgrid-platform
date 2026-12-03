"""Train the Member 2 models and export the offline API contract.

Run from the repository root:
    uv run --locked --with matplotlib python -m scripts.train_supervised
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from quant.config import (
    DEFAULT_CONFIG,
    FEATURES_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from quant.factors.alpha_factors import ALPHA_FACTOR_COLS
from quant.models.alpha import AlphaPredictor, daily_ic
from quant.models.explain import compute_permutation_importance, explain_single_stock
from quant.models.meta_labeling import MetaLabelingClassifier
from quant.models.supervised import (
    ALPHA_MODELS,
    ALPHA_SCORE_COLS,
    DEFAULT_ALPHA,
    DEFAULT_META,
    KEY,
    META_MODELS,
    FoldResult,
    load_training_panel,
    outer_splits,
    train_fold,
)


def replace_file(path: Path, write) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as staged:
        temp = Path(staged.name)
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(data: dict, path: Path) -> None:
    replace_file(
        path,
        lambda temp: temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        ),
    )


def write_model(model, path: Path) -> None:
    replace_file(path, lambda temp: joblib.dump(model, temp, compress=3))


def training_signature() -> str:
    root = Path(__file__).resolve().parents[1]
    files = [
        PROCESSED_DATA_DIR / "market_panel.parquet",
        FEATURES_DATA_DIR / "factors_neutral.parquet",
        FEATURES_DATA_DIR / "factors_raw.parquet",
        root / "uv.lock",
        root / "quant/config.py",
        root / "quant/validation/walk_forward.py",
        root / "quant/factors/alpha_factors.py",
        root / "quant/factors/neutralize.py",
        *(root / f"quant/models/{name}.py" for name in ("alpha", "meta_labeling", "supervised")),
    ]
    signature = hashlib.sha256()
    for path in files:
        if path.exists():
            with path.open("rb") as stream:
                signature.update(hashlib.file_digest(stream, "sha256").digest())
    return signature.hexdigest()


def quantile_nav(scores: pd.DataFrame, score_col: str, calendar: pd.DatetimeIndex) -> dict:
    horizon = DEFAULT_CONFIG.forward_horizon
    start = calendar.get_loc(scores["date"].min())
    rebalance = calendar[start : len(calendar) - horizon - 1 : horizon]
    days = scores.loc[scores["date"].isin(rebalance)].sort_values(["date", score_col, "symbol"])
    if days.empty:
        return {name: [] for name in ("dates", "q1", "q2", "q3", "q4", "q5", "long_short")}
    group = days.groupby("date")
    days = days.assign(
        bucket=(group.cumcount() * 5 // group["symbol"].transform("size") + 1).astype(int),
        # An unfilled entry leaves its capital in cash.
        period_return=days["forward_return"].where(days["is_tradable"], 0.0),
    )
    returns = days.groupby(["date", "bucket"])["period_return"].mean().unstack()
    returns = returns.reindex(columns=range(1, 6)).dropna()
    returns = returns.rename(columns=lambda bucket: f"q{bucket}")
    returns["long_short"] = returns["q5"] - returns["q1"]
    nav = (1.0 + returns).cumprod()
    signal_days = pd.DatetimeIndex(nav.index)
    initial_day = calendar[calendar.get_loc(signal_days[0]) + 1] if len(signal_days) else None
    exit_days = calendar[calendar.get_indexer(signal_days) + horizon + 1]
    dates = [str(initial_day.date()), *(str(day.date()) for day in exit_days)] if len(nav) else []
    return {"dates": dates, **{col: [1.0, *nav[col].tolist()] if dates else [] for col in nav}}


def regression_report(
    name: str, scores: pd.DataFrame, panel: pd.DataFrame, validation: FoldResult
) -> dict:
    column = ALPHA_SCORE_COLS[name]
    scored = scores.rename(columns={column: "score"})
    ic = daily_ic(scored)
    ic["date"] = ic["date"].dt.strftime("%Y-%m-%d")
    estimator = validation.alpha_models[name].model.steps[-1][1]
    importance = np.abs(estimator.coef_) if name == "ridge" else estimator.feature_importances_
    pairs = sorted(zip(ALPHA_FACTOR_COLS, importance, strict=True), key=lambda row: -row[1])
    calendar = pd.DatetimeIndex(panel["date"].unique())
    oos = validation.scores.loc[validation.scores["target"].notna(), KEY + ["target"]]
    dates = oos["date"].unique()
    sample_dates = dates[np.linspace(0, len(dates) - 1, min(20, len(dates)), dtype=int)]
    oos = (
        oos.loc[oos["date"].isin(sample_dates)]
        .merge(panel[KEY + ALPHA_FACTOR_COLS], on=KEY, validate="one_to_one")
        .set_index(KEY)
    )
    perm = compute_permutation_importance(
        validation.alpha_models[name], oos[ALPHA_FACTOR_COLS], oos["target"], n_repeats=3
    )
    return {
        "summary": {
            key: value if np.isfinite(value) else None
            for key, value in AlphaPredictor.evaluate_ic(scored).items()
        },
        "ic_series": ic.to_dict("records"),
        "quantile_nav": quantile_nav(scores, column, calendar),
        "feature_importance": [
            {"factor": factor, "importance": float(value)} for factor, value in pairs
        ],
        "permutation_importance": perm,
        "permutation_dates": [str(pd.Timestamp(day).date()) for day in sample_dates],
    }


def classification_report(scores: pd.DataFrame, folds: list[dict]) -> dict:
    sample = scores.loc[scores["alpha_selected"] & scores["meta_label"].notna()].copy()
    cost = 2 * DEFAULT_CONFIG.single_side_cost_bps / 10_000
    sample["net_event_return"] = sample["realized_return"] - cost
    results = {}
    for model in META_MODELS:
        probabilities = sample[f"meta_prob_{model}"]
        metrics = MetaLabelingClassifier.evaluate(sample["meta_label"], probabilities)
        curve = metrics.pop("calibration_curve")
        thresholds = {row["fold"]: row["meta_thresholds"][model] for row in folds}
        decisions = {
            "unfiltered": np.ones(len(sample), dtype=bool),
            "fixed_050": probabilities.ge(0.50),
            "validation_threshold": probabilities.ge(sample["fold"].map(thresholds)),
        }
        results[model] = {
            "summary": metrics,
            "calibration_curve": curve,
            "evaluated_candidates": len(sample),
            "positive_rate": float(sample["meta_label"].mean()),
            "filter_evaluation": {
                name: {
                    "coverage": float(keep.mean()),
                    "mean_net_return_per_candidate": float(
                        sample["net_event_return"].where(keep, 0.0).mean()
                    ),
                }
                for name, keep in decisions.items()
            },
        }
    return results


def diagnostic(latest: FoldResult, panel: pd.DataFrame) -> dict:
    example = (
        latest.scores.loc[latest.scores["alpha_selected"]]
        .sort_values(["date", "alpha_rank_pct", "symbol"], ascending=[False, False, True])
        .iloc[0]
    )
    feature_row = panel.loc[
        panel["date"].eq(example["date"]) & panel["symbol"].eq(example["symbol"]),
        ALPHA_FACTOR_COLS,
    ]
    waterfall = explain_single_stock(latest.alpha_models[DEFAULT_ALPHA], feature_row)
    score = float(example[ALPHA_SCORE_COLS[DEFAULT_ALPHA]])
    total = waterfall["base_value"] + sum(item["shap_value"] for item in waterfall["features"])
    if not np.isclose(score, total, atol=1e-9):
        raise ValueError("SHAP contributions do not reconcile to the exported Alpha score.")
    return {
        "symbol": example["symbol"],
        "trade_date": str(example["date"].date()),
        "alpha": {"score": score, "rank_pct": float(example["alpha_rank_pct"]), "selected": True},
        "meta": {
            "win_prob": float(example["meta_win_prob"]),
            "passed_filter": bool(example["meta_win_prob"] >= 0.5),
        },
        "shap_waterfall": waterfall,
    }


def draw_figures(report: dict, example: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(exist_ok=True)

    def save(fig, name: str) -> None:
        fig.tight_layout()
        replace_file(output / f"{name}.png", lambda path: fig.savefig(path, dpi=175))
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, result in report["regression"].items():
        ic = pd.DataFrame(result["ic_series"])
        axes[0].plot(
            pd.to_datetime(ic["date"]),
            ic["rank_ic"].rolling(21, min_periods=10).mean(),
            label=name,
            linewidth=1.2,
        )
    axes[0].axhline(0, color="grey", linewidth=0.8)
    axes[0].set(title="Out-of-sample Rank IC (21 sessions)", ylabel="Rank IC")
    axes[0].legend()
    axes[0].tick_params(axis="x", labelrotation=30)
    nav = report["quantile_nav"]
    for name in ("q1", "q2", "q3", "q4", "q5", "long_short"):
        axes[1].plot(pd.to_datetime(nav["dates"]), nav[name], label=name.upper(), linewidth=1.1)
    axes[1].set(title="LightGBM quintiles (5-session horizon)", ylabel="Gross index value")
    axes[1].legend(ncol=2)
    axes[1].tick_params(axis="x", labelrotation=30)
    save(fig, "alpha_evaluation")

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Ideal")
    for name, result in report["classification"].items():
        curve = pd.DataFrame(result["calibration_curve"])
        ax.plot(curve["prob_pred"], curve["prob_true"], "o-", label=name.upper(), markersize=4)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted probability",
        ylabel="Observed hit rate",
        title="Out-of-sample probability calibration",
    )
    ax.legend()
    save(fig, "meta_calibration")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    features = pd.DataFrame(report["permutation_importance"][:12]).iloc[::-1]
    ax.barh(features["factor"], features["mean_drop"], xerr=features["std_drop"], color="#167d85")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set(title="LightGBM permutation importance", xlabel="Mean reduction in daily Rank IC")
    save(fig, "permutation_importance")

    waterfall = example["shap_waterfall"]
    values = np.array([item["shap_value"] for item in waterfall["features"]])
    start = waterfall["base_value"] + np.r_[0, np.cumsum(values)[:-1]]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(
        [item["name"] for item in waterfall["features"]],
        values,
        left=start,
        color=np.where(values > 0, "#167d85", "#b74f42"),
    )
    ax.axvline(waterfall["base_value"], color="grey", linestyle="--", label="Base value")
    ax.axvline(example["alpha"]["score"], color="black", linewidth=1, label="Alpha score")
    ax.invert_yaxis()
    ax.set(
        title=f"LightGBM SHAP | {example['symbol']} | {example['trade_date']}",
        xlabel="Predicted relative return",
    )
    ax.legend()
    save(fig, "single_stock_shap")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Run one fold to isolated output paths."
    )
    parser.add_argument("--fresh", action="store_true", help="Recompute fold checkpoints.")
    args = parser.parse_args()
    reports = REPORTS_DIR / "supervised_smoke" if args.smoke else REPORTS_DIR
    models = MODELS_DIR / "supervised_smoke" if args.smoke else MODELS_DIR
    checkpoints = REPORTS_DIR / ".supervised_checkpoints" / training_signature()
    for folder in (reports, models, checkpoints):
        folder.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    panel, data_audit = load_training_panel()
    folds = outer_splits(panel)
    if args.smoke:
        folds = folds[:1]
    print(f"Loaded {len(panel):,} rows. Processing {len(folds)} folds.", flush=True)
    scores_by_fold, audits = [], []
    validation = None
    for fold in folds:
        path = checkpoints / f"fold_{fold.fold:02d}.joblib"
        tick = perf_counter()
        if path.exists() and not args.fresh:
            latest = joblib.load(path)
        else:
            print(
                f"Training fold {fold.fold + 1}: {fold.test_start.date()}–{fold.test_end.date()}",
                flush=True,
            )
            latest = train_fold(panel, fold)
            latest.audit["fit_seconds"] = round(perf_counter() - tick, 2)
            write_model(latest, path)
        scores_by_fold.append(latest.scores)
        audits.append(latest.audit)
        if latest.scores["target"].notna().any():
            validation = latest
        print(f"Finished fold {fold.fold + 1}: {len(latest.scores):,} scores.", flush=True)

    scores = pd.concat(scores_by_fold, ignore_index=True).sort_values(KEY)
    if validation is None or scores.duplicated(KEY).any():
        raise ValueError("The run must produce non-overlapping predictions and evaluated returns.")
    regression = {name: regression_report(name, scores, panel, validation) for name in ALPHA_MODELS}
    classification = classification_report(scores, audits)
    default = regression[DEFAULT_ALPHA]
    meta = classification[DEFAULT_META]
    scoring = {
        "model": DEFAULT_ALPHA,
        "meta_model": DEFAULT_META,
        "horizon": DEFAULT_CONFIG.forward_horizon,
        **default,
        "summary": {**default["summary"], **meta["summary"]},
        "calibration_curve": meta["calibration_curve"],
        "regression": regression,
        "classification": classification,
        "folds": audits,
        "data_audit": data_audit,
    }
    example = diagnostic(latest, panel)

    score_cols = [
        *KEY,
        *ALPHA_SCORE_COLS.values(),
        "alpha_rank_pct",
        "meta_win_prob",
        "alpha_selected",
        *(f"meta_prob_{name}" for name in META_MODELS),
        "fold",
    ]
    replace_file(
        reports / "alpha_oof_scores.parquet",
        lambda path: scores[score_cols].to_parquet(path, index=False),
    )
    daily = (
        scores.loc[scores["alpha_selected"]]
        .groupby("date")["meta_win_prob"]
        .agg(signal_confidence="mean", candidate_count="size")
    )
    replace_file(
        reports / "supervised_daily_signals.parquet",
        lambda path: daily.reset_index().to_parquet(path, index=False),
    )

    for name, model in latest.alpha_models.items():
        file_name = "lgbm" if name == "lightgbm" else name
        write_model(model, models / f"alpha_{file_name}.joblib")
    for name, model in latest.meta_models.items():
        write_model(model, models / f"meta_{name}.joblib")

    write_json(example, reports / "supervised_diagnostic_example.json")
    draw_figures(scoring, example, reports / "supervised_figures")
    scoring["elapsed_seconds"] = round(perf_counter() - start, 2)
    write_json(scoring, reports / "supervised_eval.json")
    print(
        f"Exported {len(scores):,} scores and evaluation in {scoring['elapsed_seconds']} s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
