"""Stage 2B: volatility-scaled event labels and calibrated meta-classifiers."""

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

MetaModelType = Literal["lr", "rf", "svm"]


def apply_triple_barrier(
    prices: pd.DataFrame,
    volatility: pd.Series,
    take_profit_k: float = 2.0,
    stop_loss_k: float = 1.5,
    max_holding_days: int = 10,
) -> pd.DataFrame:
    """Label each T-close signal using a T+1 open entry and first exit from T+2.

    Volatility is in daily return units, indexed like prices. The horizon counts market
    sessions starting at T+2. An opening gap executes at the open, an intraday touch
    executes at the barrier, and an intraday double touch is resolved stop first.
    Explicit suspensions do not trigger a barrier. Unknown paths and unfinished events
    leave the target missing.
    """
    if max_holding_days < 1 or min(take_profit_k, stop_loss_k) <= 0:
        raise ValueError("Barrier multipliers and holding days must be positive.")

    panel = prices.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["sigma"] = volatility.reindex(panel.index)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    symbols = pd.Index(panel["symbol"].unique())
    date_id = dates.get_indexer(panel["date"])
    symbol_id = symbols.get_indexer(panel["symbol"])

    def price_grid(column: str, default: float = np.nan) -> np.ndarray:
        grid = np.full((len(dates), len(symbols)), np.nan)
        grid[date_id, symbol_id] = panel[column].to_numpy() if column in panel else default
        return grid

    def future(grid: np.ndarray, lag: int) -> np.ndarray:
        values = np.full_like(grid, np.nan)
        if lag < len(dates):
            values[:-lag] = grid[lag:]
        return values

    opens, highs, lows, closes = map(price_grid, ("open", "high", "low", "close"))
    status = price_grid("tradestatus", 1.0)
    sigma = price_grid("sigma")
    entry = future(opens, 1)
    upper = entry * (1.0 + take_profit_k * sigma)
    lower = entry * (1.0 - stop_loss_k * sigma)
    pending = (entry > 0) & (sigma > 0) & (lower > 0) & (future(status, 1) == 1)
    if "is_tradable" in panel:
        pending &= price_grid("is_tradable") == 1

    label = np.full_like(entry, np.nan)
    exit_price = np.full_like(entry, np.nan)
    hit_date = np.full(entry.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    double_touch = np.zeros_like(pending)
    for lag in range(2, max_holding_days + 2):
        session_open, high, low, close = (
            future(grid, lag) for grid in (opens, highs, lows, closes)
        )
        trade_status = future(status, lag)
        tradable = (trade_status == 1) & (session_open > 0) & (high > 0) & (low > 0) & (close > 0)
        pending &= tradable | (trade_status == 0)
        active = pending & tradable
        gap_up = active & (session_open >= upper)
        gap_down = active & (session_open <= lower)
        inside = active & ~gap_up & ~gap_down
        up = inside & (high >= upper)
        down = inside & (low <= lower)
        double_touch |= up & down
        win = gap_up | (up & ~down)
        loss = gap_down | down
        timeout = active & ~win & ~loss & (lag == max_holding_days + 1)
        resolved = win | loss | timeout
        label[resolved] = win[resolved]
        exit_price[gap_up | gap_down] = session_open[gap_up | gap_down]
        exit_price[up & ~down] = upper[up & ~down]
        exit_price[down] = lower[down]
        exit_price[timeout] = close[timeout]
        row, column = np.nonzero(resolved)
        hit_date[row, column] = dates.to_numpy()[row + lag]
        pending &= ~resolved

    indexer = (date_id, symbol_id)
    returns = np.divide(exit_price, entry, out=np.full_like(entry, np.nan), where=entry > 0) - 1
    return pd.DataFrame(
        {
            "meta_label": label[indexer],
            "barrier_hit_date": hit_date[indexer],
            "realized_return": returns[indexer],
            "both_barriers_hit": double_touch[indexer],
        },
        index=panel.index,
    )


class MetaLabelingClassifier:
    """Predict the probability that a candidate touches take-profit first."""

    def __init__(self, model_type: MetaModelType = "rf", random_state: int = 42) -> None:
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.calibrator = None
        self.feature_cols: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> "MetaLabelingClassifier":
        estimators = {
            "lr": LogisticRegression(C=0.05, max_iter=1000, random_state=self.random_state),
            "svm": LinearSVC(
                C=0.01, dual=False, max_iter=2000, random_state=self.random_state
            ),
            "rf": RandomForestClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=80,
                max_features="sqrt",
                n_jobs=4,
                random_state=self.random_state,
            ),
        }
        self.feature_cols = list(X.columns)
        preprocessor = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if self.model_type in ("lr", "svm"):
            preprocessor.append(StandardScaler())
        self.model = make_pipeline(*preprocessor, estimators[self.model_type])
        fit_kwargs = {}
        if sample_weight is not None:
            est_step_name = self.model.steps[-1][0]
            fit_kwargs[f"{est_step_name}__sample_weight"] = sample_weight
        self.model.fit(X, y, **fit_kwargs)
        self.calibrator = None
        return self

    def _margin(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Fit the meta-classifier before prediction.")
        X = X[self.feature_cols]
        if self.model_type != "rf":
            return self.model.decision_function(X)
        p = self.model.predict_proba(X)[:, 1].clip(1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def fit_calibration(self, X: pd.DataFrame, y: pd.Series) -> "MetaLabelingClassifier":
        """Fit a strictly monotonic sigmoid (Platt) mapping on held-out dated predictions."""
        margins = np.asarray(self._margin(X), dtype=float)
        labels = np.asarray(y, dtype=float)

        def nll(params: np.ndarray) -> float:
            slope, intercept = float(params[0]), float(params[1])
            probs = expit(slope * margins + intercept).clip(1e-7, 1.0 - 1e-7)
            loss = -float(np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))
            return loss + 1e-4 * (slope - 1.0) ** 2

        opt = minimize(
            nll,
            x0=np.array([0.5, 0.0], dtype=float),
            bounds=[(0.05, 5.0), (-5.0, 5.0)],
            method="L-BFGS-B",
        )
        self.calibrator = (float(opt.x[0]), float(opt.x[1]))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.calibrator is None:
            raise RuntimeError("Fit probability calibration before predicting probabilities.")
        margins = np.asarray(self._margin(X), dtype=float)
        if isinstance(self.calibrator, tuple):
            slope, intercept = self.calibrator
            return np.asarray(expit(slope * margins + intercept), dtype=float)
        return self.calibrator.predict_proba(margins.reshape(-1, 1))[:, 1]

    @staticmethod
    def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
        y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
        bins = np.minimum((y_prob * 10).astype(int), 9)
        calibration = []
        for bin_id in np.unique(bins):
            mask = bins == bin_id
            calibration.append(
                {
                    "prob_pred": float(y_prob[mask].mean()),
                    "prob_true": float(y_true[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
        both_classes = np.unique(y_true).size == 2
        return {
            "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else None,
            "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else None,
            "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) else None,
            "calibration_curve": calibration,
        }
