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

    return {
        "annual_return": round(annual_return, 4),
        "benchmark_return": round(benchmark_return, 4),
        "excess_return": round(annual_return - benchmark_return, 4),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_drawdown, 4),
        "calmar": round(calmar, 4),
        "annual_turnover": round(annual_turnover, 4),
    }
