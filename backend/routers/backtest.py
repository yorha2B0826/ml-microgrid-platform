import json
import time

from fastapi import APIRouter

from backend.db import BacktestRecord, SessionLocal
from backend.schemas import BacktestRequest, BacktestResponse

router = APIRouter(prefix="/backtest")


@router.post("/run", response_model=BacktestResponse)
def run_backtest(req: BacktestRequest) -> BacktestResponse:
    """Execute parameterized vectorized backtest and log result to SQLite (Week 1 mock)."""
    t0 = time.perf_counter()

    # TODO (Member C): Wire quant.backtest.engine.run_vectorized_backtest with preloaded signals.
    sharpe = 1.65 if (req.enable_regime_control and req.enable_meta_labeling) else 1.12
    max_dd = 0.098 if req.enable_regime_control else 0.184
    metrics = {
        "annual_return": 0.168,
        "benchmark_return": 0.042,
        "excess_return": 0.126,
        "sharpe": sharpe,
        "sortino": round(sharpe * 1.32, 3),
        "max_drawdown": max_dd,
        "calmar": round(0.168 / max_dd, 3),
        "annual_turnover": 4.85,
        "pr_auc": 0.642,
        "brier_score": 0.189,
    }
    curves = {
        "dates": ["2025-11-24", "2025-11-26", "2025-11-28", "2025-12-01"],
        "strategy_nav": [1.0, 1.012, 1.008, 1.024],
        "benchmark_nav": [1.0, 1.003, 0.996, 1.001],
        "excess_nav": [1.0, 1.009, 1.012, 1.023],
        "drawdown": [0.0, 0.0, -0.004, 0.0],
        "position_ratio": [1.0, 0.85, 0.40 if req.enable_regime_control else 1.0, 0.75],
    }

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

    return BacktestResponse(run_id=run_id, elapsed_ms=elapsed_ms, metrics=metrics, curves=curves)


@router.get("/history")
def list_backtest_history(limit: int = 20) -> list[dict]:
    """List recent backtest records stored in SQLite."""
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
