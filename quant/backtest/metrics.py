"""Standard quantitative portfolio evaluation metrics.

Owner: Member 3 (分类 + 回测与 SHAP)
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_portfolio_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    daily_turnover: pd.Series | None = None,
    positions: pd.Series | None = None,
    risk_free_rate: float = 0.02,
) -> dict[str, float]:
    """Compute Annual Return, Excess Return, Sharpe, Sortino, Max Drawdown, Calmar, Turnover."""
    strat = strategy_returns.dropna()
    bench = benchmark_returns.reindex(strat.index).fillna(0.0)
    if len(strat) == 0:
        return {}

    nav = (1.0 + strat).cumprod()
    bench_nav = (1.0 + bench).cumprod()

    years = len(strat) / TRADING_DAYS_PER_YEAR
    annual_return = float(nav.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    benchmark_return = float(bench_nav.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0

    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_daily = strat - daily_rf
    vol = float(strat.std(ddof=0) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float(excess_daily.mean() * TRADING_DAYS_PER_YEAR / vol) if vol > 0 else 0.0

    downside = excess_daily[excess_daily < 0]
    downside_vol = (
        float(np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR))
        if len(downside) > 0
        else 0.0
    )
    sortino = (
        float(excess_daily.mean() * TRADING_DAYS_PER_YEAR / downside_vol)
        if downside_vol > 0
        else 0.0
    )

    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    max_drawdown = float(abs(drawdown.min()))
    calmar = float(annual_return / max_drawdown) if max_drawdown > 0 else 0.0
    annual_turnover = (
        float(daily_turnover.mean() * TRADING_DAYS_PER_YEAR)
        if daily_turnover is not None and len(daily_turnover) > 0
        else 0.0
    )
    avg_position = (
        float(positions.mean()) if positions is not None and len(positions) > 0 else 1.0
    )

    return {
        "annual_return": round(annual_return, 4),
        "benchmark_return": round(benchmark_return, 4),
        "excess_return": round(annual_return - benchmark_return, 4),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_drawdown, 4),
        "calmar": round(calmar, 4),
        "annual_turnover": round(annual_turnover, 4),
        "avg_position": round(avg_position, 4),
    }


def compute_cliff_diagnostics(
    drawdown_magnitude: np.ndarray | pd.Series,
    cliff_threshold: float = 0.08,
) -> dict[str, int | float | bool]:
    """Compute drawdown-cliff breach counts and dwell time (default >= 8% danger cliff).

    `drawdown_magnitude` accepts either positive magnitudes (0.08) or negative curves (-0.08).
    """
    dd = np.abs(np.asarray(drawdown_magnitude, dtype=float))
    if len(dd) == 0:
        return {
            "cliff_threshold": float(cliff_threshold),
            "ever_breached": False,
            "breach_count": 0,
            "cliff_days": 0,
            "cliff_day_ratio": 0.0,
            "first_breach_day": -1,
        }
    in_cliff = dd >= float(cliff_threshold)
    prev_in = np.concatenate(([False], in_cliff[:-1]))
    entries = in_cliff & (~prev_in)
    breach_indices = np.flatnonzero(entries)
    cliff_days = int(np.sum(in_cliff))
    return {
        "cliff_threshold": float(cliff_threshold),
        "ever_breached": bool(cliff_days > 0),
        "breach_count": int(len(breach_indices)),
        "cliff_days": cliff_days,
        "cliff_day_ratio": round(cliff_days / len(dd), 4),
        "first_breach_day": int(breach_indices[0]) if len(breach_indices) > 0 else -1,
    }
