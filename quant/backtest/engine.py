"""High-speed vectorized backtest engine with strict causal close/open alignment.

Owner: Member 3 (强化学习 + 回测引擎)

Causal timeline for every trading day t:
1. Morning (`open_t`):
   - Overnight return (`close_{t-1} -> open_t`) accrues to holdings carried from day t-1.
   - Pending target decision from day t-1 close executes at `open_t`, checked strictly by
     opening-auction fillability (not suspended & not opening at limit-up/down; NO peek at
     day t full-day volume).
2. Daytime (`open_t -> close_t`):
   - Post-execution holdings earn intraday return (`open_t -> close_t`).
   - Mark-to-market NAV and drawdown are updated strictly at `close_t`.
3. Close (`15:00` of day t):
   - Observe `(regime_t, signal_bin_t, dd_bin(dd_close_t))` using ONLY info <= `close_t`.
   - Choose target exposure `w_t` (and basket `u_t` on rebalance days using `close_eligible`)
     to be executed at `open_{t+1}`.

Training (`PortfolioRiskEnv`) and evaluation share the exact same `settle_causal_day` kernel.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from quant.backtest.metrics import compute_cliff_diagnostics, compute_portfolio_metrics
from quant.config import DEFAULT_CONFIG, FEATURES_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from quant.data.preprocess import _detect_limit_ratio
from quant.models.rl_allocator import (
    REGIME_NAMES,
    CausalRollingSignalBinner,
    PortfolioRiskEnv,
    RLRepresentation,
    SignalConfidenceBinner,
    TabularRLAllocator,
    discretize_drawdown,
    encode_state,
    settle_causal_day,
)

RLPolicyType = Literal["q_learning", "sarsa", "rule", "const_30", "full_invest"]
EvaluationMode = Literal["walk_forward", "holdout"]

ALPHA_MODEL_COL_MAP: dict[str, str] = {
    "lightgbm": "alpha_score_lgbm",
    "gbdt": "alpha_score_gbdt",
    "ridge": "alpha_score_ridge",
    "elasticnet": "alpha_score_ridge",
}

META_MODEL_COL_MAP: dict[str, str] = {
    "rf": "meta_prob_rf",
    "lr": "meta_prob_lr",
    "svm": "meta_prob_svm",
}


@dataclass(frozen=True)
class BacktestParams:
    """User-configurable parameters exposed to the FastAPI real-time backtest endpoint."""

    alpha_model: str = "lightgbm"
    regime_model: str = "kmeans"
    meta_model: str = "rf"
    rl_policy: RLPolicyType = "q_learning"
    top_pct: float = 0.10
    prob_threshold: float = 0.50
    cost_bps: float = DEFAULT_CONFIG.single_side_cost_bps
    drawdown_penalty: float = DEFAULT_CONFIG.rl_drawdown_penalty
    enable_meta_labeling: bool = True
    panic_position_cap: float = DEFAULT_CONFIG.panic_position_cap
    # Research / training / evaluation controls
    evaluation_mode: EvaluationMode = "walk_forward"
    rebalance_freq: int = DEFAULT_CONFIG.forward_horizon
    hold_buffer_mult: float = 2.0
    const_position: float = 0.30
    enable_pre_oof_warmstart: bool = False
    wf_min_oof_train_days: int = 126
    wf_step_days: int = DEFAULT_CONFIG.test_window_days
    train_ratio: float = 0.60
    embargo_days: int = 1
    rl_episodes: int = 210
    rl_representation: RLRepresentation = "factored"
    rl_alpha: float = 0.05
    rl_gamma: float = 0.85
    rl_l2_reg: float = 0.02
    rl_q_init: float = 0.02
    rl_lr_decay: float = 0.01
    rl_n_seeds: int = 3
    random_state: int = 42
    eval_epsilon: float = 0.0
    eval_seed: int = 1001


def _resolve_column(df: pd.DataFrame, preferred: str, fallbacks: tuple[str, ...]) -> str:
    if preferred in df.columns:
        return preferred
    for col in fallbacks:
        if col in df.columns:
            return col
    raise KeyError(f"None of expected columns {[preferred, *fallbacks]} found in DataFrame.")


def build_proxy_regime_table(
    macro_df: pd.DataFrame,
    train_end_date: pd.Timestamp | str | None = None,
    panic_position_cap: float = 0.40,
) -> pd.DataFrame:
    """Build a strictly leak-free 3-state macro regime proxy from `macro_features.parquet`.

    Used ONLY as a fallback before Member 1's `artifacts/reports/regime_daily.parquet` is
    available. Standardization stats and tertile cutoffs are fit strictly on dates
    `<= train_end_date` to guarantee zero lookahead bias.
    """
    df = macro_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    feature_signs = {
        "rolling_vol_20d": 1.0,
        "drawdown_60d": -1.0,
        "trend_slope_20d": -1.0,
        "market_breadth_5d": -0.5,
    }
    available = {col: sign for col, sign in feature_signs.items() if col in df.columns}
    if not available:
        raise ValueError("macro_df must include at least one macro risk feature.")

    if train_end_date is not None:
        cutoff = pd.to_datetime(train_end_date)
        fit_mask = df["date"] <= cutoff
        if not fit_mask.any():
            fit_mask = pd.Series(True, index=df.index)
    else:
        fit_mask = pd.Series(True, index=df.index)

    stress = np.zeros(len(df), dtype=float)
    for col, sign in available.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        fit_vals = vals.loc[fit_mask]
        mu = float(fit_vals.mean()) if fit_vals.notna().any() else 0.0
        sd = float(fit_vals.std(ddof=0)) if fit_vals.notna().any() else 1.0
        if not np.isfinite(sd) or sd <= 1e-12:
            sd = 1.0
        z = (vals.fillna(mu) - mu) / sd
        stress += sign * z.to_numpy(dtype=float)

    fit_stress = stress[fit_mask.to_numpy()]
    q_low, q_high = np.quantile(fit_stress, [1.0 / 3.0, 2.0 / 3.0])

    regime_id = np.where(stress <= q_low, 0, np.where(stress <= q_high, 1, 2)).astype(int)
    pos_cap_map = {0: 1.0, 1: 0.7, 2: float(panic_position_cap)}

    return pd.DataFrame(
        {
            "date": df["date"],
            "regime_id": regime_id,
            "regime_label": [REGIME_NAMES[r] for r in regime_id],
            "position_cap": [pos_cap_map[r] for r in regime_id],
        }
    )


def load_regime_table(
    regime_model: str = "kmeans",
    regime_path: Path | None = None,
    macro_path: Path | None = None,
    train_end_date: pd.Timestamp | str | None = None,
    panic_position_cap: float = 0.40,
) -> tuple[pd.DataFrame, str]:
    """Load Member 1's unsupervised regime table if available, else build leak-free proxy."""
    if regime_path is not None:
        target_regime_path = regime_path
    else:
        method_file = REPORTS_DIR / f"regime_daily_{regime_model}.parquet"
        default_file = REPORTS_DIR / "regime_daily.parquet"
        target_regime_path = (
            method_file if regime_model != "kmeans" and method_file.exists() else default_file
        )
    if target_regime_path.exists():
        df = pd.read_parquet(target_regime_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

        method_col = f"regime_id_{regime_model}"
        id_col = method_col if method_col in df.columns else "regime_id"
        if id_col not in df.columns:
            raise KeyError(f"{target_regime_path} is missing `{id_col}` column.")

        raw_ids = pd.to_numeric(df[id_col], errors="coerce").fillna(1).astype(int)
        # Map DBSCAN noise (-1) conservatively to panic state (2); clip others to {0, 1, 2}.
        clean_ids = np.where(raw_ids < 0, 2, np.clip(raw_ids, 0, 2)).astype(int)
        df["regime_id"] = clean_ids
        if "regime_label" not in df.columns:
            df["regime_label"] = [REGIME_NAMES[r] for r in clean_ids]
        if "position_cap" not in df.columns:
            cap_map = {0: 1.0, 1: 0.7, 2: float(panic_position_cap)}
            df["position_cap"] = [cap_map[r] for r in clean_ids]
        return df[["date", "regime_id", "regime_label", "position_cap"]], "unsupervised"

    target_macro_path = macro_path or (FEATURES_DATA_DIR / "macro_features.parquet")
    if not target_macro_path.exists():
        raise FileNotFoundError(
            f"Neither {target_regime_path} nor {target_macro_path} exists to construct regimes."
        )
    macro_df = pd.read_parquet(target_macro_path)
    proxy_df = build_proxy_regime_table(
        macro_df, train_end_date=train_end_date, panic_position_cap=panic_position_cap
    )
    return proxy_df, "proxy"


def build_daily_portfolio_series(
    oof_scores: pd.DataFrame,
    market_panel: pd.DataFrame,
    params: BacktestParams,
) -> pd.DataFrame:
    """Aggregate stock-level OOF alpha/meta signals into a strictly causal daily portfolio series.

    Information-set separation:
    - Day T close selection uses ONLY day T close-observable fields (`tradestatus == 1` and
      `volume > 0`, never next-day volume or next-day open limit status).
    - Day T+1 open execution uses ONLY opening-auction fields (`tradestatus == 1`, `open > 0`,
      and opening limit-up/limit-down check against prior close; NO full-day volume peek).
    - Produces separated `overnight_ret` (`close_{t-1} -> open_t`) and `intraday_ret`
      (`open_t -> close_t`) so mark-to-market NAV at day T close NEVER touches `open_{T+1}`.
    """
    score_col = _resolve_column(
        oof_scores,
        ALPHA_MODEL_COL_MAP.get(params.alpha_model, "alpha_score_lgbm"),
        ("alpha_score_lgbm", "alpha_score_gbdt", "alpha_score_ridge", "alpha_score"),
    )
    meta_col = None
    if params.enable_meta_labeling:
        meta_col = _resolve_column(
            oof_scores,
            META_MODEL_COL_MAP.get(params.meta_model, "meta_win_prob"),
            ("meta_win_prob", "meta_prob_rf", "meta_prob_lr", "meta_prob_svm"),
        )

    keep_score_cols = ["date", "symbol", score_col]
    if meta_col is not None and meta_col not in keep_score_cols:
        keep_score_cols.append(meta_col)
    if "meta_win_prob" in oof_scores.columns and "meta_win_prob" not in keep_score_cols:
        keep_score_cols.append("meta_win_prob")

    scores = oof_scores[keep_score_cols].copy()
    scores["date"] = pd.to_datetime(scores["date"])

    panel = market_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    has_ohlc = {"open", "close"}.issubset(panel.columns)

    panel_keep = ["date", "symbol"]
    for col in (
        "open",
        "close",
        "pre_close",
        "volume",
        "tradestatus",
        "is_st",
        "is_tradable",
        "fwd_ret_1d",
    ):
        if col in panel.columns:
            panel_keep.append(col)

    merged = scores.merge(
        panel[panel_keep], on=["date", "symbol"], how="inner", validate="one_to_one"
    )
    merged = merged.sort_values(["date", "symbol"]).reset_index(drop=True)
    if merged.empty:
        raise ValueError("No aligned rows between oof_scores and market_panel.")

    dates = pd.DatetimeIndex(sorted(merged["date"].unique()))
    symbols = np.sort(merged["symbol"].unique())
    n_dates, n_syms = len(dates), len(symbols)

    date_idx = dates.get_indexer(merged["date"])
    sym_idx = np.searchsorted(symbols, merged["symbol"].to_numpy())

    score_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
    meta_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
    score_mat[date_idx, sym_idx] = merged[score_col].to_numpy(dtype=float)

    conf_col = meta_col if meta_col is not None else (
        "meta_win_prob" if "meta_win_prob" in merged.columns else score_col
    )
    meta_mat[date_idx, sym_idx] = merged[conf_col].to_numpy(dtype=float)

    close_elig_mat = np.zeros((n_dates, n_syms), dtype=bool)
    can_buy_open_mat = np.zeros((n_dates, n_syms), dtype=bool)
    can_sell_open_mat = np.zeros((n_dates, n_syms), dtype=bool)
    overnight_mat = np.zeros((n_dates, n_syms), dtype=float)
    intraday_mat = np.zeros((n_dates, n_syms), dtype=float)

    if has_ohlc:
        open_vals = pd.to_numeric(merged["open"], errors="coerce").to_numpy(dtype=float)
        close_vals = pd.to_numeric(merged["close"], errors="coerce").to_numpy(dtype=float)
        if "pre_close" in merged.columns:
            pre_close_vals = pd.to_numeric(merged["pre_close"], errors="coerce").to_numpy(
                dtype=float
            )
        else:
            pre_close_vals = np.full(len(merged), np.nan, dtype=float)
        vol_vals = (
            pd.to_numeric(merged["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "volume" in merged.columns
            else np.ones(len(merged), dtype=float)
        )
        ts_vals = (
            pd.to_numeric(merged["tradestatus"], errors="coerce").fillna(1).to_numpy(dtype=int)
            if "tradestatus" in merged.columns
            else np.ones(len(merged), dtype=int)
        )
        st_vals = (
            pd.to_numeric(merged["is_st"], errors="coerce").fillna(0).to_numpy(dtype=int)
            if "is_st" in merged.columns
            else np.zeros(len(merged), dtype=int)
        )

        open_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
        close_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
        pre_close_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
        vol_mat = np.zeros((n_dates, n_syms), dtype=float)
        ts_mat = np.zeros((n_dates, n_syms), dtype=int)
        st_mat = np.zeros((n_dates, n_syms), dtype=int)

        open_mat[date_idx, sym_idx] = open_vals
        close_mat[date_idx, sym_idx] = close_vals
        pre_close_mat[date_idx, sym_idx] = pre_close_vals
        vol_mat[date_idx, sym_idx] = vol_vals
        ts_mat[date_idx, sym_idx] = ts_vals
        st_mat[date_idx, sym_idx] = st_vals

        # Prev close from panel's own close_{t-1}, falling back to pre_close
        prev_close_mat = np.full((n_dates, n_syms), np.nan, dtype=float)
        prev_close_mat[0] = pre_close_mat[0]
        if n_dates > 1:
            prev_close_mat[1:] = np.where(
                np.isfinite(close_mat[:-1]) & (close_mat[:-1] > 0.0),
                close_mat[:-1],
                pre_close_mat[1:],
            )

        # Symbol-level board limit ratios (adjusted by ST flag per day)
        base_limits = np.array([_detect_limit_ratio(str(sym), False) for sym in symbols])
        limit_mat = np.where(st_mat == 1, 0.05, base_limits[None, :])

        valid_open = np.isfinite(open_mat) & (open_mat > 0.0)
        valid_close = np.isfinite(close_mat) & (close_mat > 0.0)
        valid_prev = np.isfinite(prev_close_mat) & (prev_close_mat > 0.0)

        open_ret = np.where(valid_open & valid_prev, open_mat / prev_close_mat - 1.0, 0.0)
        hit_up = open_ret >= (limit_mat - 0.003)
        hit_down = open_ret <= -(limit_mat - 0.003)

        # Day T close eligibility: ONLY T-day tradestatus & T-day volume
        close_elig_mat = (ts_mat == 1) & (vol_mat > 0.0) & valid_close
        # Day T open execution checks: ONLY T-day open tradestatus & open auction limit price
        can_buy_open_mat = (ts_mat == 1) & valid_open & (~hit_up)
        can_sell_open_mat = (ts_mat == 1) & valid_open & (~hit_down)

        overnight_mat = np.where(valid_open & valid_prev & (ts_mat == 1), open_ret, 0.0)
        intraday_mat = np.where(
            valid_open & valid_close & (ts_mat == 1), close_mat / open_mat - 1.0, 0.0
        )
    else:
        # Lightweight synthetic fallback (no OHLC columns): map day t-1 fwd_ret_1d onto day t
        trad_vals = (
            merged["is_tradable"].to_numpy(dtype=bool)
            if "is_tradable" in merged.columns
            else np.ones(len(merged), dtype=bool)
        )
        close_elig_mat[date_idx, sym_idx] = trad_vals
        can_buy_open_mat[date_idx, sym_idx] = trad_vals
        can_sell_open_mat[date_idx, sym_idx] = trad_vals
        if "fwd_ret_1d" in merged.columns:
            raw_fwd = np.full((n_dates, n_syms), 0.0, dtype=float)
            fv = pd.to_numeric(merged["fwd_ret_1d"], errors="coerce").to_numpy(dtype=float)
            raw_fwd[date_idx, sym_idx] = np.where(np.isfinite(fv), fv, 0.0)
            # Align realized return of decision made at t-1 close onto day t settlement
            if n_dates > 1:
                intraday_mat[1:] = raw_fwd[:-1]

    rebal_step = max(1, int(params.rebalance_freq))
    buffer_mult = max(1.0, float(params.hold_buffer_mult))

    port_overnight = np.zeros(n_dates, dtype=float)
    port_intraday = np.zeros(n_dates, dtype=float)
    underlying_turnover = np.zeros(n_dates, dtype=float)
    signal_conf = np.zeros(n_dates, dtype=float)
    n_selected = np.zeros(n_dates, dtype=int)

    held_u = np.zeros(n_syms, dtype=float)
    pending_u = np.zeros(n_syms, dtype=float)
    has_pending = False

    for t in range(n_dates):
        # 1. Morning of day t: overnight return accrues to holdings carried from day t-1 close
        port_overnight[t] = float(np.dot(held_u, overnight_mat[t]))

        # 2. Opening auction of day t: execute pending basket from day t-1 close
        if has_pending:
            new_u = held_u.copy()
            buy_want = pending_u > held_u + 1e-12
            sell_want = pending_u < held_u - 1e-12
            can_exec_buy = buy_want & can_buy_open_mat[t]
            can_exec_sell = sell_want & can_sell_open_mat[t]

            new_u[can_exec_sell] = pending_u[can_exec_sell]
            new_u[can_exec_buy] = pending_u[can_exec_buy]

            # If locked unsellable holdings cause gross weight > 1.0, scale down newly added buys
            total_w = float(np.sum(new_u))
            if total_w > 1.0 + 1e-12:
                buy_added = np.maximum(0.0, new_u - held_u)
                sum_added = float(np.sum(buy_added))
                if sum_added > 1e-12:
                    excess = total_w - 1.0
                    scale = max(0.0, 1.0 - excess / sum_added)
                    new_u = held_u + np.where(new_u > held_u, buy_added * scale, new_u - held_u)

            underlying_turnover[t] = 0.5 * float(np.sum(np.abs(new_u - held_u)))
            held_u = new_u
            has_pending = False

        # 3. Daytime of day t (`open_t -> close_t`): post-execution holdings earn intraday return
        port_intraday[t] = float(np.dot(held_u, intraday_mat[t]))

        # 4. Day t close (`15:00`): strictly T-close eligible ranking & signal confidence
        day_scores = score_mat[t]
        valid = np.isfinite(day_scores) & close_elig_mat[t]
        n_valid = int(np.sum(valid))

        if n_valid > 0:
            k_top = max(1, int(np.ceil(n_valid * params.top_pct)))
            k_buffer = max(k_top, int(np.ceil(n_valid * min(1.0, params.top_pct * buffer_mult))))
            valid_indices = np.flatnonzero(valid)
            sorted_valid = valid_indices[np.argsort(-day_scores[valid_indices], kind="mergesort")]
            top_indices = sorted_valid[:k_top]
            buffer_indices = sorted_valid[:k_buffer]

            top_conf = meta_mat[t, top_indices]
            finite_conf = top_conf[np.isfinite(top_conf)]
            signal_conf[t] = float(np.mean(finite_conf)) if len(finite_conf) > 0 else 0.0

            if params.enable_meta_labeling:
                top_passed = top_indices[
                    np.isfinite(top_conf) & (top_conf >= float(params.prob_threshold))
                ]
                buf_conf = meta_mat[t, buffer_indices]
                buffer_passed = buffer_indices[
                    np.isfinite(buf_conf) & (buf_conf >= float(params.prob_threshold))
                ]
            else:
                top_passed = top_indices
                buffer_passed = buffer_indices
        else:
            k_top = 0
            top_passed = np.array([], dtype=int)
            buffer_passed = np.array([], dtype=int)
            signal_conf[t] = np.nan

        if t % rebal_step == 0:
            if buffer_mult > 1.0 and np.any(held_u > 0.0) and len(buffer_passed) > 0:
                held_mask = held_u[buffer_passed] > 0.0
                retained = buffer_passed[held_mask][:k_top]
                retained_set = set(retained.tolist())
                additions = [idx for idx in top_passed.tolist() if idx not in retained_set]
                chosen = np.asarray((retained.tolist() + additions)[:k_top], dtype=int)
            else:
                chosen = top_passed

            target_u = np.zeros(n_syms, dtype=float)
            if len(chosen) > 0:
                target_u[chosen] = 1.0 / len(chosen)
            pending_u = target_u
            has_pending = True
            n_selected[t] = len(chosen)
        else:
            n_selected[t] = int(np.sum(held_u > 0.0))

    port_ret = (1.0 + port_overnight) * (1.0 + port_intraday) - 1.0

    return pd.DataFrame(
        {
            "date": dates,
            "overnight_ret": port_overnight,
            "intraday_ret": port_intraday,
            "portfolio_return": port_ret,
            "underlying_turnover": underlying_turnover,
            "signal_confidence": pd.Series(signal_conf).ffill().fillna(0.5).to_numpy(dtype=float),
            "n_selected": n_selected,
        }
    )


def _align_benchmark_returns(
    benchmark_df: pd.DataFrame, target_dates: pd.DatetimeIndex
) -> pd.Series:
    """Align close-to-close benchmark daily returns with mark-to-market strategy NAV dates."""
    bench = benchmark_df.copy()
    bench["date"] = pd.to_datetime(bench["date"])
    bench = bench.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    if "daily_ret" in bench.columns:
        bench["aligned_ret"] = pd.to_numeric(bench["daily_ret"], errors="coerce").fillna(0.0)
    elif "close" in bench.columns:
        bench["aligned_ret"] = (
            pd.to_numeric(bench["close"], errors="coerce").pct_change().fillna(0.0)
        )
    else:
        raise ValueError("benchmark_df must contain `daily_ret` or `close`.")

    series = bench.set_index("date")["aligned_ret"]
    return series.reindex(target_dates).fillna(0.0)


def _extract_benchmark_overnight_intraday(
    benchmark_df: pd.DataFrame, target_dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Extract causal overnight (`close_{t-1}->open_t`) & intraday (`open_t->close_t`) returns."""
    bench = benchmark_df.copy()
    bench["date"] = pd.to_datetime(bench["date"])
    bench = bench.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    if {"open", "close"}.issubset(bench.columns):
        op = pd.to_numeric(bench["open"], errors="coerce")
        cl = pd.to_numeric(bench["close"], errors="coerce")
        prev_cl = cl.shift(1)
        ov = (op / prev_cl - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        intra = (cl / op - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        bench["ov"] = ov
        bench["intra"] = intra
        idx = bench.set_index("date")
        return (
            idx["ov"].reindex(target_dates).fillna(0.0).to_numpy(dtype=float),
            idx["intra"].reindex(target_dates).fillna(0.0).to_numpy(dtype=float),
        )

    daily_ret = _align_benchmark_returns(benchmark_df, target_dates).to_numpy(dtype=float)
    return np.zeros(len(target_dates), dtype=float), daily_ret


def _make_causal_env(
    df: pd.DataFrame,
    signal_bins: np.ndarray,
    decision_step: int,
    params: BacktestParams,
    cliff_threshold: float,
    offset: int = 0,
) -> PortfolioRiskEnv | None:
    """Create a causal daily-settlement `PortfolioRiskEnv` starting at `offset`."""
    start = max(0, int(offset))
    if len(df) - start < 3:
        return None
    sub = df.iloc[start:]
    sub_sig = signal_bins[start:]
    return PortfolioRiskEnv(
        portfolio_returns=sub["portfolio_return"].to_numpy(dtype=float),
        regime_ids=sub["regime_id"].to_numpy(dtype=int),
        signal_bins=sub_sig,
        actions=DEFAULT_CONFIG.rl_actions,
        cost_bps=params.cost_bps,
        drawdown_penalty=params.drawdown_penalty,
        dd_thresholds=DEFAULT_CONFIG.rl_drawdown_bins,
        underlying_turnover=sub["underlying_turnover"].to_numpy(dtype=float),
        cliff_threshold=cliff_threshold,
        overnight_returns=sub["overnight_ret"].to_numpy(dtype=float),
        intraday_returns=sub["intraday_ret"].to_numpy(dtype=float),
        decision_step=decision_step,
    )


def _build_phase_shifted_envs(
    train_df: pd.DataFrame,
    train_signal_bins: np.ndarray,
    decision_step: int,
    params: BacktestParams,
    cliff_threshold: float = DEFAULT_CONFIG.rl_drawdown_bins[1],
    pre_df: pd.DataFrame | None = None,
    pre_signal_bins: np.ndarray | None = None,
) -> list[PortfolioRiskEnv]:
    """Build interleaved daily-settlement training trajectories (identical physics to test)."""
    n_phases = min(max(1, int(decision_step)), max(1, len(train_df) // 3))
    oof_envs: list[PortfolioRiskEnv] = []
    for phase in range(n_phases):
        env = _make_causal_env(
            train_df,
            train_signal_bins,
            decision_step=decision_step,
            params=params,
            cliff_threshold=cliff_threshold,
            offset=phase,
        )
        if env is not None:
            oof_envs.append(env)

    if pre_df is None or pre_df.empty or pre_signal_bins is None or len(pre_df) < 40:
        return oof_envs

    mid = len(pre_df) // 2
    sub_slices = (
        [
            (pre_df.iloc[:mid].reset_index(drop=True), pre_signal_bins[:mid]),
            (pre_df.iloc[mid:].reset_index(drop=True), pre_signal_bins[mid:]),
        ]
        if mid >= 40
        else [(pre_df.reset_index(drop=True), pre_signal_bins)]
    )
    bear_envs: list[PortfolioRiskEnv] = []
    for sub_df, sub_sig in sub_slices:
        env = _make_causal_env(
            sub_df,
            sub_sig,
            decision_step=decision_step,
            params=params,
            cliff_threshold=cliff_threshold,
            offset=0,
        )
        if env is not None:
            bear_envs.append(env)

    if not bear_envs:
        return oof_envs

    combined: list[PortfolioRiskEnv] = []
    stride = max(1, len(oof_envs) // len(bear_envs))
    bear_idx = 0
    for idx, env in enumerate(oof_envs):
        combined.append(env)
        if (idx + 1) % stride == 0 and bear_idx < len(bear_envs):
            combined.append(bear_envs[bear_idx])
            bear_idx += 1
    while bear_idx < len(bear_envs):
        combined.append(bear_envs[bear_idx])
        bear_idx += 1
    return combined


def _build_pre_oof_history_frame(
    oof_start_date: pd.Timestamp,
    benchmark_df: pd.DataFrame,
    regime_df: pd.DataFrame | None,
    macro_df: pd.DataFrame | None = None,
    macro_path: Path | None = None,
) -> pd.DataFrame | None:
    """Build strictly pre-OOF historical daily frame (bear/bull warm-start) with zero lookahead."""
    if regime_df is None or regime_df.empty:
        return None
    reg = regime_df.copy()
    reg["date"] = pd.to_datetime(reg["date"])
    reg = reg.loc[reg["date"] < oof_start_date].sort_values("date").reset_index(drop=True)
    if len(reg) > 120:
        reg = reg.iloc[60:].reset_index(drop=True)
    if len(reg) < 40:
        return None

    dates = pd.DatetimeIndex(reg["date"])
    ov_rets, in_rets = _extract_benchmark_overnight_intraday(benchmark_df, dates)
    port_rets = (1.0 + ov_rets) * (1.0 + in_rets) - 1.0

    sig_conf = np.full(len(reg), 0.5, dtype=float)
    macro = macro_df
    if macro is None:
        target_macro = macro_path or (FEATURES_DATA_DIR / "macro_features.parquet")
        if target_macro.exists():
            macro = pd.read_parquet(target_macro)
    if macro is not None and "market_breadth_5d" in macro.columns:
        m_df = macro[["date", "market_breadth_5d"]].copy()
        m_df["date"] = pd.to_datetime(m_df["date"])
        breadth = m_df.set_index("date")["market_breadth_5d"].reindex(dates)
        sig_conf = breadth.ffill().bfill().fillna(0.5).to_numpy(dtype=float)

    return pd.DataFrame(
        {
            "date": dates,
            "overnight_ret": ov_rets,
            "intraday_ret": in_rets,
            "portfolio_return": port_rets,
            "underlying_turnover": np.zeros(len(reg), dtype=float),
            "signal_confidence": sig_conf,
            "regime_id": reg["regime_id"].to_numpy(dtype=int),
            "position_cap": reg["position_cap"].to_numpy(dtype=float),
            "n_selected": np.full(len(reg), 30, dtype=int),
        }
    )


def _prepare_daily_frame(
    signals_df: pd.DataFrame,
    params: BacktestParams,
    market_panel: pd.DataFrame | None = None,
    regime_df: pd.DataFrame | None = None,
    regime_source: str | None = None,
    regime_path: Path | None = None,
    macro_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, str, int, int]:
    """Normalize input signals into daily causal frame and compute holdout split indices."""
    if "portfolio_return" in signals_df.columns:
        daily = signals_df.copy()
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        if "overnight_ret" not in daily.columns or "intraday_ret" not in daily.columns:
            daily["overnight_ret"] = 0.0
            daily["intraday_ret"] = pd.to_numeric(
                daily["portfolio_return"], errors="coerce"
            ).fillna(0.0)
        if "underlying_turnover" not in daily.columns:
            daily["underlying_turnover"] = 0.0
        if "signal_confidence" not in daily.columns:
            daily["signal_confidence"] = 0.5
        if "n_selected" not in daily.columns:
            daily["n_selected"] = 30
    else:
        if market_panel is None:
            if {"open", "close"}.issubset(signals_df.columns):
                market_panel = signals_df
            elif {"fwd_ret_1d", "is_tradable"}.issubset(signals_df.columns):
                market_panel = signals_df[["date", "symbol", "is_tradable", "fwd_ret_1d"]]
            else:
                panel_file = PROCESSED_DATA_DIR / "market_panel.parquet"
                market_panel = pd.read_parquet(
                    panel_file,
                    columns=[
                        "date",
                        "symbol",
                        "open",
                        "close",
                        "pre_close",
                        "volume",
                        "tradestatus",
                        "is_st",
                        "is_tradable",
                        "fwd_ret_1d",
                    ],
                )
        daily = build_daily_portfolio_series(signals_df, market_panel, params)

    n_total = len(daily)
    if n_total < 20:
        raise ValueError(f"At least 20 daily observations required for backtest; got {n_total}.")

    train_end_idx = max(10, int(round(n_total * params.train_ratio)))
    embargo = max(0, int(params.embargo_days))
    test_start_idx = min(n_total - 5, train_end_idx + embargo)
    if test_start_idx <= train_end_idx and embargo > 0:
        train_end_idx = max(10, test_start_idx - embargo)

    train_end_date = daily["date"].iloc[train_end_idx - 1]
    full_regime_df: pd.DataFrame | None = None

    if "regime_id" in daily.columns:
        resolved_source = regime_source or "provided"
        if "position_cap" not in daily.columns:
            cap_map = {0: 1.0, 1: 0.7, 2: float(params.panic_position_cap)}
            daily["position_cap"] = daily["regime_id"].map(cap_map).fillna(0.7)
        if regime_df is not None:
            full_regime_df = regime_df
    else:
        if regime_df is None:
            regime_df, resolved_source = load_regime_table(
                regime_model=params.regime_model,
                regime_path=regime_path,
                macro_path=macro_path,
                train_end_date=train_end_date,
                panic_position_cap=params.panic_position_cap,
            )
        else:
            resolved_source = regime_source or "provided"
        full_regime_df = regime_df
        reg = regime_df.copy()
        reg["date"] = pd.to_datetime(reg["date"])
        if resolved_source == "unsupervised":
            # Strictly align to the common OOF date intersection; never backfill future regimes.
            min_reg_date = reg["date"].min()
            daily = daily.loc[daily["date"] >= min_reg_date].reset_index(drop=True)
            daily = daily.merge(reg[["date", "regime_id", "position_cap"]], on="date", how="left")
            daily["regime_id"] = daily["regime_id"].ffill().fillna(1).astype(int)
            daily["position_cap"] = daily["position_cap"].ffill().fillna(0.7).astype(float)
            # Recompute holdout split indices on the aligned common OOF span
            n_aligned = len(daily)
            train_end_idx = max(10, int(round(n_aligned * params.train_ratio)))
            test_start_idx = min(n_aligned - 5, train_end_idx + embargo)
            if test_start_idx <= train_end_idx and embargo > 0:
                train_end_idx = max(10, test_start_idx - embargo)
        else:
            daily = daily.merge(reg[["date", "regime_id", "position_cap"]], on="date", how="left")
            daily["regime_id"] = daily["regime_id"].ffill().bfill().fillna(1).astype(int)
            daily["position_cap"] = daily["position_cap"].ffill().bfill().fillna(0.7).astype(float)

    return daily, full_regime_df, resolved_source, train_end_idx, test_start_idx


def _policy_target_weight(
    policy: RLPolicyType,
    regime_id: int,
    signal_bin: int,
    dd_close: float,
    params: BacktestParams,
    agent: TabularRLAllocator | None,
    eval_rng: np.random.Generator | None,
) -> float:
    """Compute target exposure at day T close using ONLY T-close observable state."""
    if policy in ("q_learning", "sarsa"):
        assert agent is not None
        dd_bin = discretize_drawdown(dd_close, DEFAULT_CONFIG.rl_drawdown_bins)
        state_id = encode_state(regime_id, signal_bin, dd_bin)
        _, weight = agent.predict_action(
            state_id, epsilon=float(params.eval_epsilon), rng=eval_rng
        )
        return weight
    if policy == "rule":
        if regime_id == 0:
            return 1.0
        if regime_id == 1:
            return 0.7
        return float(params.panic_position_cap)
    if policy == "const_30":
        return float(np.clip(params.const_position, 0.0, 1.0))
    if policy == "full_invest":
        return 1.0
    raise ValueError(f"Unsupported rl_policy: {policy}")


def run_vectorized_backtest(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    params: BacktestParams,
    *,
    market_panel: pd.DataFrame | None = None,
    regime_df: pd.DataFrame | None = None,
    regime_source: str | None = None,
    regime_path: Path | None = None,
    macro_path: Path | None = None,
    preloaded_agent: TabularRLAllocator | None = None,
    preloaded_binner: SignalConfidenceBinner | CausalRollingSignalBinner | None = None,
    return_artifacts: bool = False,
) -> dict:
    """Run strictly causal vectorized portfolio backtest (< 1.5s target) enforcing:
    - T-day close decision -> T+1 open execution (ZERO overnight or next-volume lookahead)
    - Identical `settle_causal_day` physics in both RL training and OOS evaluation
    - Rolling Walk-Forward (default) or single Holdout evaluation
    - Ablation across `q_learning`, `sarsa`, `rule` (same cadence), `const_30`, `full_invest`
    """
    t0 = time.perf_counter()

    daily, full_regime_df, resolved_regime_source, train_end_idx, test_start_idx = (
        _prepare_daily_frame(
            signals_df=signals_df,
            params=params,
            market_panel=market_panel,
            regime_df=regime_df,
            regime_source=regime_source,
            regime_path=regime_path,
            macro_path=macro_path,
        )
    )

    if preloaded_binner is not None:
        binner = preloaded_binner
    else:
        binner = CausalRollingSignalBinner(window=60, min_periods=10)
    all_signal_bins = binner.transform(daily["signal_confidence"].to_numpy(dtype=float))

    decision_step = max(1, int(params.rebalance_freq))
    cliff_thr = float(DEFAULT_CONFIG.rl_drawdown_bins[1])
    cost_rate = float(params.cost_bps) / 10000.0
    eval_rng = np.random.default_rng(params.eval_seed) if params.eval_epsilon > 0.0 else None

    macro_df: pd.DataFrame | None = None
    target_macro = macro_path or (FEATURES_DATA_DIR / "macro_features.parquet")
    if target_macro.exists():
        macro_df = pd.read_parquet(target_macro)

    use_walk_forward = params.evaluation_mode == "walk_forward" and preloaded_agent is None

    n_total = len(daily)
    if use_walk_forward:
        embargo = max(0, int(params.embargo_days))
        min_init = min(int(params.wf_min_oof_train_days), max(20, int(n_total * 0.40)))
        step_days = max(10, int(params.wf_step_days))
        first_test_idx = min(n_total - 5, max(1, min_init + embargo))
        folds: list[tuple[int, int, int]] = []
        cursor = first_test_idx
        while cursor < n_total:
            end_idx = min(n_total, cursor + step_days)
            tr_end = max(10, cursor - embargo)
            folds.append((tr_end, cursor, end_idx))
            cursor = end_idx
    else:
        first_test_idx = max(1, test_start_idx)
        folds = [(train_end_idx, first_test_idx, n_total)]

    test_df = daily.iloc[first_test_idx:].reset_index(drop=True)
    test_dates = pd.DatetimeIndex(test_df["date"])
    bench_series = _align_benchmark_returns(benchmark_df, test_dates)

    # Causal state carried continuously across OOS days/folds:
    # `pending_weight` is ALWAYS decided at day (i-1) close, then executed at day i open!
    nav = 1.0
    peak_nav = 1.0
    curr_dd = 0.0
    held_weight = 0.0
    pending_weight = 0.0

    net_rets: list[float] = []
    navs: list[float] = []
    dds: list[float] = []
    weights: list[float] = []
    turnovers: list[float] = []

    agent: TabularRLAllocator | None = preloaded_agent
    wf_folds_meta: list[dict] = []
    pre_oof_days = 0
    train_start_str = str(daily["date"].iloc[0].date())
    last_train_end_str = str(daily["date"].iloc[folds[-1][0] - 1].date())
    ov_arr = daily["overnight_ret"].to_numpy(dtype=float)
    in_arr = daily["intraday_ret"].to_numpy(dtype=float)
    st_arr = daily["underlying_turnover"].to_numpy(dtype=float)

    for f_idx, (f_tr_end, f_te_start, f_te_end) in enumerate(folds):
        f_tr_end_date = daily["date"].iloc[f_tr_end - 1]
        if resolved_regime_source == "proxy" and macro_df is not None:
            fold_reg_tbl = build_proxy_regime_table(
                macro_df,
                train_end_date=f_tr_end_date,
                panic_position_cap=params.panic_position_cap,
            )
            reg_map = fold_reg_tbl.set_index("date")["regime_id"]
            fold_reg_arr = (
                daily["date"].map(reg_map).ffill().bfill().fillna(1).astype(int).to_numpy()
            )
        else:
            fold_reg_tbl = full_regime_df
            fold_reg_arr = daily["regime_id"].to_numpy(dtype=int)

        if params.rl_policy in ("q_learning", "sarsa") and preloaded_agent is None:
            f_tr_df = daily.iloc[:f_tr_end].copy().reset_index(drop=True)
            f_tr_df["regime_id"] = fold_reg_arr[:f_tr_end]

            pre_df: pd.DataFrame | None = None
            pre_sig_bins: np.ndarray | None = None
            if params.enable_pre_oof_warmstart and fold_reg_tbl is not None:
                cand_pre = _build_pre_oof_history_frame(
                    oof_start_date=f_tr_df["date"].iloc[0],
                    benchmark_df=benchmark_df,
                    regime_df=fold_reg_tbl,
                    macro_df=macro_df,
                    macro_path=macro_path,
                )
                if cand_pre is not None and not cand_pre.empty:
                    pre_df = cand_pre
                    pre_sig_bins = CausalRollingSignalBinner(
                        window=60, min_periods=10
                    ).transform(pre_df["signal_confidence"].to_numpy(dtype=float))
                    pre_oof_days = len(pre_df)
                    train_start_str = str(pre_df["date"].iloc[0].date())

            fold_envs = _build_phase_shifted_envs(
                f_tr_df,
                all_signal_bins[:f_tr_end],
                decision_step=decision_step,
                params=params,
                cliff_threshold=cliff_thr,
                pre_df=pre_df,
                pre_signal_bins=pre_sig_bins,
            )
            agent = TabularRLAllocator(
                algorithm=params.rl_policy,
                actions=DEFAULT_CONFIG.rl_actions,
                alpha=params.rl_alpha,
                gamma=params.rl_gamma,
                epsilon_start=0.35,
                epsilon_end=0.05,
                episodes=params.rl_episodes,
                random_state=params.random_state + f_idx,
                n_seeds=params.rl_n_seeds,
                representation=params.rl_representation,
                l2_reg=params.rl_l2_reg,
                q_init=params.rl_q_init,
                lr_decay=params.rl_lr_decay,
            ).fit(fold_envs)

        # Before entering day `f_te_start` open, decide at `f_te_start - 1` close if on schedule
        if f_idx == 0:
            dec_idx = f_te_start - 1
            pending_weight = _policy_target_weight(
                policy=params.rl_policy,
                regime_id=int(fold_reg_arr[dec_idx]),
                signal_bin=int(all_signal_bins[dec_idx]),
                dd_close=curr_dd,
                params=params,
                agent=agent,
                eval_rng=eval_rng,
            )

        fold_rets: list[float] = []
        fold_dds: list[float] = []
        for i in range(f_te_start, f_te_end):
            # Step 1: Settle day i (`close_{i-1} -> open_i execution -> close_i`)
            nav, peak_nav, curr_dd, day_ret, day_turn, _, held_weight = settle_causal_day(
                nav=nav,
                peak_nav=peak_nav,
                prev_dd=curr_dd,
                held_weight=held_weight,
                target_weight=pending_weight,
                overnight_ret=float(ov_arr[i]),
                intraday_ret=float(in_arr[i]),
                stock_turnover=float(st_arr[i]),
                cost_rate=cost_rate,
                drawdown_penalty=params.drawdown_penalty,
                cliff_threshold=cliff_thr,
            )
            net_rets.append(day_ret)
            navs.append(nav)
            dds.append(curr_dd)
            weights.append(held_weight)
            turnovers.append(day_turn)
            fold_rets.append(day_ret)
            fold_dds.append(curr_dd)

            # Step 2: At day i close (`15:00`), observe ONLY day i close state and schedule
            # `pending_weight` for execution at day (i+1) open (same cadence for RL and rule)
            days_elapsed = (i - first_test_idx) + 1
            if days_elapsed % decision_step == 0:
                pending_weight = _policy_target_weight(
                    policy=params.rl_policy,
                    regime_id=int(fold_reg_arr[i]),
                    signal_bin=int(all_signal_bins[i]),
                    dd_close=curr_dd,
                    params=params,
                    agent=agent,
                    eval_rng=eval_rng,
                )

        f_dates = pd.DatetimeIndex(daily["date"].iloc[f_te_start:f_te_end])
        f_metrics = compute_portfolio_metrics(
            pd.Series(fold_rets, index=f_dates),
            bench_series.reindex(f_dates).fillna(0.0),
        )
        f_cliff = compute_cliff_diagnostics(fold_dds, cliff_threshold=cliff_thr)
        wf_folds_meta.append(
            {
                "fold": f_idx,
                "train_end": str(f_tr_end_date.date()),
                "test_start": str(daily["date"].iloc[f_te_start].date()),
                "test_end": str(daily["date"].iloc[f_te_end - 1].date()),
                "test_days": f_te_end - f_te_start,
                "annual_return": f_metrics.get("annual_return", 0.0),
                "max_drawdown": f_metrics.get("max_drawdown", 0.0),
                "cliff_breach_count": f_cliff["breach_count"],
                "cliff_days": f_cliff["cliff_days"],
            }
        )

    strat_series = pd.Series(net_rets, index=test_dates)
    turnover_series = pd.Series(turnovers, index=test_dates)
    pos_series = pd.Series(weights, index=test_dates)

    metrics = compute_portfolio_metrics(
        strategy_returns=strat_series,
        benchmark_returns=bench_series,
        daily_turnover=turnover_series,
        positions=pos_series,
    )
    cliff_diag = compute_cliff_diagnostics(dds, cliff_threshold=cliff_thr)

    strat_nav = pd.Series(navs, index=test_dates)
    bench_nav = (1.0 + bench_series).cumprod()
    excess_nav = strat_nav / bench_nav.replace(0.0, np.nan)
    drawdown_curve = -np.asarray(dds, dtype=float)

    curves = {
        "dates": [d.strftime("%Y-%m-%d") for d in test_dates],
        "strategy_nav": [round(float(v), 6) for v in strat_nav.to_numpy()],
        "benchmark_nav": [round(float(v), 6) for v in bench_nav.to_numpy()],
        "excess_nav": [round(float(v), 6) for v in excess_nav.fillna(1.0).to_numpy()],
        "drawdown": [round(float(v), 6) for v in drawdown_curve],
        "position_ratio": [round(float(v), 4) for v in weights],
    }

    is_rl = params.rl_policy in ("q_learning", "sarsa")
    q_table_heatmap = agent.export_q_table_heatmap() if is_rl and agent is not None else []
    episode_rewards = agent.export_episode_rewards() if is_rl and agent is not None else []
    state_coverage = agent.state_coverage_summary() if is_rl and agent is not None else None

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    result = {
        "rl_policy": params.rl_policy,
        "elapsed_ms": elapsed_ms,
        "metrics": metrics,
        "cliff_diagnostics": cliff_diag,
        "curves": curves,
        "q_table_heatmap": q_table_heatmap,
        "episode_rewards": episode_rewards,
        "metadata": {
            "evaluation_mode": "walk_forward" if use_walk_forward else "holdout",
            "rl_representation": params.rl_representation,
            "regime_source": resolved_regime_source,
            "eval_epsilon": float(params.eval_epsilon),
            "train_start": train_start_str,
            "train_end": last_train_end_str,
            "oof_train_start": str(daily["date"].iloc[0].date()),
            "pre_oof_warmstart_days": pre_oof_days,
            "test_start": str(test_df["date"].iloc[0].date()),
            "test_end": str(test_df["date"].iloc[-1].date()),
            "train_days": folds[-1][0] + pre_oof_days,
            "test_days": len(test_df),
            "wf_folds": wf_folds_meta,
            "signal_thresholds": list(binner.thresholds) if binner.thresholds else None,
            "state_coverage": state_coverage,
        },
    }
    if return_artifacts:
        result["_agent"] = agent
        result["_binner"] = binner
        result["_daily"] = daily
    return result


def run_ablation_suite(
    signals_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    base_params: BacktestParams | None = None,
    *,
    market_panel: pd.DataFrame | None = None,
    regime_df: pd.DataFrame | None = None,
    regime_path: Path | None = None,
    macro_path: Path | None = None,
    policies: tuple[RLPolicyType, ...] = (
        "q_learning",
        "sarsa",
        "rule",
        "const_30",
        "full_invest",
    ),
) -> dict:
    """Run ablation policies (`q_learning`, `sarsa`, `rule`, `const_30`, `full_invest`) on OOS."""
    params = base_params or BacktestParams()
    daily, full_regime_df, resolved_source, _, _ = _prepare_daily_frame(
        signals_df=signals_df,
        params=params,
        market_panel=market_panel,
        regime_df=regime_df,
        regime_path=regime_path,
        macro_path=macro_path,
    )

    runs: dict[str, dict] = {}
    agents: dict[str, TabularRLAllocator] = {}
    binner: SignalConfidenceBinner | CausalRollingSignalBinner | None = None

    for policy in policies:
        p = BacktestParams(**{**params.__dict__, "rl_policy": policy})
        res = run_vectorized_backtest(
            signals_df=daily,
            benchmark_df=benchmark_df,
            params=p,
            regime_df=full_regime_df,
            regime_source=resolved_source,
            macro_path=macro_path,
            return_artifacts=True,
        )
        if res.get("_agent") is not None:
            agents[policy] = res.pop("_agent")
        else:
            res.pop("_agent", None)
        binner = res.pop("_binner", binner)
        res.pop("_daily", None)
        runs[policy] = res

    return {
        "regime_source": resolved_source,
        "regime_df": full_regime_df,
        "runs": runs,
        "agents": agents,
        "binner": binner,
        "daily": daily,
    }
