import json
import time

from fastapi import APIRouter

from backend.db import BacktestRecord, SessionLocal
from backend.schemas import (
    BacktestRequest,
    BacktestResponse,
    EpisodeRewardPoint,
    QTableRow,
)

router = APIRouter(prefix="/backtest")


@router.post("/run", response_model=BacktestResponse)
def run_backtest(req: BacktestRequest) -> BacktestResponse:
    """Run RL / Rule / Full-Invest vectorized backtest and persist to SQLite (Week 1 mock)."""
    t0 = time.perf_counter()

    # TODO (Member 4): Wire Member 3's quant.backtest.engine & TabularRLAllocator.
    policy_profiles = {
        "q_learning": (0.176, 1.72, 0.092, 0.72),
        "sarsa": (0.152, 1.68, 0.074, 0.61),
        "rule": (0.148, 1.41, 0.118, 0.76),
        "full_invest": (0.135, 1.08, 0.184, 1.00),
    }
    ann_ret, sharpe, max_dd, avg_pos = policy_profiles[req.rl_policy]
    metrics = {
        "annual_return": ann_ret,
        "benchmark_return": 0.042,
        "excess_return": round(ann_ret - 0.042, 4),
        "sharpe": sharpe,
        "sortino": round(sharpe * 1.32, 3),
        "max_drawdown": max_dd,
        "calmar": round(ann_ret / max_dd, 3),
        "annual_turnover": 4.25 if req.rl_policy in ("q_learning", "sarsa") else 5.10,
        "avg_position": avg_pos,
    }
    curves = {
        "dates": ["2026-11-26", "2026-11-28", "2026-12-01", "2026-12-02"],
        "strategy_nav": [1.0, 1.012, 1.009, 1.024],
        "benchmark_nav": [1.0, 1.003, 0.996, 1.001],
        "excess_nav": [1.0, 1.009, 1.013, 1.023],
        "drawdown": [0.0, 0.0, -0.003, 0.0],
        "position_ratio": [1.0, 0.7, 0.3 if req.rl_policy != "full_invest" else 1.0, 0.7],
    }
    q_table_heatmap = [
        QTableRow(
            state_id=2,
            state_label="低波慢牛 | 强信号 | 安全(<3%)",
            regime_id=0,
            signal_bin=2,
            dd_bin=0,
            best_action=1.0,
            q_values=[0.01, 0.04, 0.09, 0.14],
        ),
        QTableRow(
            state_id=20,
            state_label="恐慌下跌 | 弱信号 | 危险(>8%)",
            regime_id=2,
            signal_bin=0,
            dd_bin=2,
            best_action=0.0 if req.rl_policy == "sarsa" else 0.3,
            q_values=[0.05, 0.03, -0.04, -0.11],
        ),
    ]
    episode_rewards = [
        EpisodeRewardPoint(episode=1, reward=-0.12),
        EpisodeRewardPoint(episode=50, reward=0.08),
        EpisodeRewardPoint(episode=100, reward=0.19),
        EpisodeRewardPoint(episode=150, reward=0.22),
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    with SessionLocal() as db:
        rec = BacktestRecord(
            params_json=req.model_dump_json(),
            metrics_json=json.dumps(metrics),
            elapsed_ms=elapsed_ms,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        run_id = rec.id

    return BacktestResponse(
        run_id=run_id,
        elapsed_ms=elapsed_ms,
        rl_policy=req.rl_policy,
        metrics=metrics,
        curves=curves,
        q_table_heatmap=q_table_heatmap,
        episode_rewards=episode_rewards,
    )


@router.get("/history")
def list_backtest_history(limit: int = 20) -> list[dict]:
    """List recent backtest records stored in SQLite for ablation comparison."""
    with SessionLocal() as db:
        rows = (
            db.query(BacktestRecord)
            .order_by(BacktestRecord.id.desc())
            .limit(min(limit, 100))
            .all()
        )
        return [
            {
                "run_id": r.id,
                "created_at": r.created_at.isoformat(),
                "elapsed_ms": r.elapsed_ms,
                "params": json.loads(r.params_json),
                "metrics": json.loads(r.metrics_json),
            }
            for r in rows
        ]
