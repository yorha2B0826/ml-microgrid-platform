import json
import time
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from backend.db import BacktestRecord, BacktestSnapshot, SessionLocal
from backend.mock_backtest import demo_q_table, demo_series
from backend.schemas import (
    BacktestHistoryItem,
    BacktestRequest,
    BacktestResponse,
    EpisodeRewardPoint,
)

router = APIRouter(prefix="/backtest")


@router.post("/run", response_model=BacktestResponse)
def run_backtest(req: BacktestRequest) -> BacktestResponse:
    """Run RL / Rule / Full-Invest vectorized backtest and persist to SQLite (Week 1 mock)."""
    t0 = time.perf_counter()

    # TODO (Member 4): Wire Member 3's quant.backtest.engine & TabularRLAllocator.
    metrics, curves = demo_series(req.rl_policy)
    is_rl = req.rl_policy in ("q_learning", "sarsa")
    q_table_heatmap = demo_q_table(req.rl_policy) if is_rl else []
    episode_rewards = [
        EpisodeRewardPoint(episode=1, reward=-0.12),
        EpisodeRewardPoint(episode=50, reward=0.08),
        EpisodeRewardPoint(episode=100, reward=0.19),
        EpisodeRewardPoint(episode=150, reward=0.22),
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    created_at = datetime.now(UTC)
    with SessionLocal() as db:
        rec = BacktestRecord(
            created_at=created_at,
            params_json=req.model_dump_json(),
            metrics_json=json.dumps(metrics),
            elapsed_ms=elapsed_ms,
        )
        db.add(rec)
        db.flush()
        result = BacktestResponse(
            run_id=rec.id,
            created_at=created_at,
            params=req,
            elapsed_ms=elapsed_ms,
            rl_policy=req.rl_policy,
            mode="mock",
            metrics=metrics,
            curves=curves,
            q_table_heatmap=q_table_heatmap,
            episode_rewards=episode_rewards if is_rl else [],
        )
        snapshot = BacktestSnapshot(
            run_id=rec.id, mode=result.mode, result_json=result.model_dump_json()
        )
        db.add(snapshot)
        db.commit()
    return result


@router.get("/history", response_model=list[BacktestHistoryItem])
def list_backtest_history(
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[BacktestHistoryItem]:
    """List recent runs without reading their curve payloads."""
    statement = (
        select(BacktestRecord, BacktestSnapshot.mode)
        .outerjoin(BacktestSnapshot, BacktestSnapshot.run_id == BacktestRecord.id)
        .order_by(BacktestRecord.id.desc())
        .limit(limit)
    )
    with SessionLocal() as db:
        return [
            BacktestHistoryItem(
                run_id=record.id,
                created_at=record.created_at.replace(tzinfo=UTC)
                if record.created_at.tzinfo is None
                else record.created_at,
                elapsed_ms=record.elapsed_ms,
                params=BacktestRequest.model_validate_json(record.params_json),
                metrics=json.loads(record.metrics_json),
                has_snapshot=mode is not None,
                mode=mode,
            )
            for record, mode in db.execute(statement)
        ]


@router.get("/history/{run_id}", response_model=BacktestResponse)
def get_backtest_snapshot(run_id: int) -> BacktestResponse:
    """Restore the original result without recomputing a backtest."""
    with SessionLocal() as db:
        snapshot = db.get(BacktestSnapshot, run_id)
        if snapshot is None:
            if db.get(BacktestRecord, run_id) is not None:
                raise HTTPException(404, detail="snapshot_unavailable")
            raise HTTPException(404, detail="run_not_found")
        return BacktestResponse.model_validate_json(snapshot.result_json)
