"""Deterministic presentation data, not market data or a model evaluation."""

from datetime import date, timedelta
from math import sin, sqrt
from statistics import mean, pstdev

from backend.schemas import QTableRow


def demo_series(policy: str) -> tuple[dict[str, float], dict[str, list[float | str]]]:
    dates: list[float | str] = []
    benchmark = [1.0]
    strategy = [1.0]
    excess = [1.0]
    drawdown = [0.0]
    positions = [1.0 if policy == "full_invest" else 0.7]
    returns: list[float] = []
    peak = 1.0
    tilt = {"q_learning": 0.0010, "sarsa": 0.0008, "rule": 0.0005, "full_invest": 0.0003}

    for offset in range(154):
        point = date(2025, 6, 2) + timedelta(days=offset)
        if point.weekday() >= 5:
            continue
        index = len(dates)
        dates.append(point.isoformat())
        if index == 0:
            continue
        pulse = sin(index / 7.0) + 0.7 * sin(index / 18.0) + 0.5 * sin(index * 1.9)
        market = 0.00045 + 0.0049 * pulse
        exposure = (
            1.0
            if policy == "full_invest"
            else 0.3
            if pulse < -0.85
            else 1.0
            if pulse > 0.55
            else 0.7
        )
        daily_return = market * exposure + tilt[policy] + 0.003 * sin(index * 2.9)
        positions.append(exposure)
        returns.append(daily_return)
        benchmark.append(benchmark[-1] * (1 + market))
        strategy.append(strategy[-1] * (1 + daily_return))
        excess.append(strategy[-1] / benchmark[-1])
        peak = max(peak, strategy[-1])
        drawdown.append(strategy[-1] / peak - 1)

    factor = 252 / len(returns)
    annual_return = strategy[-1] ** factor - 1
    benchmark_return = benchmark[-1] ** factor - 1
    max_drawdown = -min(drawdown)
    metrics = {
        "annual_return": annual_return,
        "benchmark_return": benchmark_return,
        "excess_return": annual_return - benchmark_return,
        "sharpe": mean(returns) / pstdev(returns) * sqrt(252),
        "sortino": mean(returns) / sqrt(mean(min(value, 0) ** 2 for value in returns)) * sqrt(252),
        "max_drawdown": max_drawdown,
        "calmar": annual_return / max_drawdown,
        "annual_turnover": sum(abs(b - a) for a, b in zip(positions, positions[1:], strict=False))
        * factor,
        "avg_position": mean(positions),
    }
    return {key: round(value, 6) for key, value in metrics.items()}, {
        "dates": dates,
        "strategy_nav": [round(value, 6) for value in strategy],
        "benchmark_nav": [round(value, 6) for value in benchmark],
        "excess_nav": [round(value, 6) for value in excess],
        "drawdown": [round(value, 6) for value in drawdown],
        "position_ratio": positions,
    }
def demo_q_table(policy: str) -> list[QTableRow]:
    """Provide all 27 synthetic states for the mock heatmap."""
    regimes = ("低波慢牛", "高波震荡", "恐慌下跌")
    signals = ("弱信号", "中信号", "强信号")
    drawdowns = ("安全", "警戒", "危险")
    actions = (0.0, 0.3, 0.7, 1.0)
    rows = []
    for regime_id, regime in enumerate(regimes):
        for signal_bin, signal in enumerate(signals):
            for dd_bin, drawdown in enumerate(drawdowns):
                target = (2 + signal_bin - regime_id - dd_bin) / 3
                if policy == "sarsa":
                    target -= 0.13
                q_values = [
                    round(0.16 * target - 0.18 * (weight - target) ** 2, 4) for weight in actions
                ]
                rows.append(
                    QTableRow(
                        state_id=len(rows),
                        state_label=f"{regime} | {signal} | {drawdown}",
                        regime_id=regime_id,
                        signal_bin=signal_bin,
                        dd_bin=dd_bin,
                        best_action=actions[q_values.index(max(q_values))],
                        q_values=q_values,
                    )
                )
    return rows
