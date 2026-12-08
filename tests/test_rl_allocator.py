"""Unit tests for 27-state Portfolio Risk-Control MDP (Q-Learning & SARSA) and FastAPI routes."""

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from quant.models.rl_allocator import (
    PortfolioRiskEnv,
    TabularRLAllocator,
    decode_state,
    encode_state,
)


def test_state_encoding_roundtrip() -> None:
    for r in range(3):
        for s in range(3):
            for d in range(3):
                sid = encode_state(r, s, d)
                assert 0 <= sid < 27
                assert decode_state(sid) == (r, s, d)


def test_rl_learns_bull_vs_panic_exposure() -> None:
    rng = np.random.default_rng(7)
    n_days = 400
    # Alternating blocks of low-vol bull (regime=0, strong=2) and panic bear (regime=2, weak=0)
    regimes = np.array([0 if (i // 40) % 2 == 0 else 2 for i in range(n_days)])
    signals = np.where(regimes == 0, 2, 0)
    returns = np.where(
        regimes == 0,
        rng.normal(0.004, 0.006, size=n_days),
        rng.normal(-0.008, 0.015, size=n_days),
    )

    for algo in ("q_learning", "sarsa"):
        env = PortfolioRiskEnv(
            portfolio_returns=returns,
            regime_ids=regimes,
            signal_bins=signals,
            cost_bps=15.0,
            drawdown_penalty=2.5,
        )
        agent = TabularRLAllocator(algorithm=algo, episodes=120, random_state=42).fit(env)
        rollout = agent.rollout_greedy(env)

        bull_weight = rollout["weights"][regimes == 0].mean()
        panic_weight = rollout["weights"][regimes == 2].mean()
        assert bull_weight > panic_weight + 0.3
        assert rollout["nav"][-1] > 1.0
        assert len(agent.export_q_table_heatmap()) == 27


def test_factored_rl_learns_bull_vs_panic_exposure() -> None:
    rng = np.random.default_rng(11)
    n_days = 400
    regimes = np.array([0 if (i // 40) % 2 == 0 else 2 for i in range(n_days)])
    signals = np.where(regimes == 0, 2, 0)
    returns = np.where(
        regimes == 0,
        rng.normal(0.004, 0.006, size=n_days),
        rng.normal(-0.008, 0.015, size=n_days),
    )

    for algo in ("q_learning", "sarsa"):
        env = PortfolioRiskEnv(
            portfolio_returns=returns,
            regime_ids=regimes,
            signal_bins=signals,
            cost_bps=15.0,
            drawdown_penalty=2.5,
        )
        agent = TabularRLAllocator(
            algorithm=algo,
            alpha=0.05,
            gamma=0.85,
            episodes=120,
            random_state=42,
            representation="factored",
            l2_reg=0.02,
            q_init=0.02,
        ).fit(env)
        rollout = agent.rollout_greedy(env)

        bull_weight = rollout["weights"][regimes == 0].mean()
        panic_weight = rollout["weights"][regimes == 2].mean()
        assert bull_weight > panic_weight + 0.3
        assert rollout["nav"][-1] > 1.0
        assert len(agent.export_q_table_heatmap()) == 27


def test_fastapi_three_paradigm_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        r_regime = client.get("/api/v1/regime/overview", params={"method": "dbscan"})
        assert r_regime.status_code == 200
        assert len(r_regime.json()["elbow_curve"]) >= 3

        r_factors = client.get(
            "/api/v1/factors/analysis", params={"model": "gbdt", "meta_model": "svm"}
        )
        assert r_factors.status_code == 200
        assert len(r_factors.json()["permutation_importance"]) >= 1
        assert len(r_factors.json()["calibration_curve"]) >= 1

        r_bt = client.post("/api/v1/backtest/run", json={"rl_policy": "sarsa"})
        assert r_bt.status_code == 200
        assert r_bt.json()["rl_policy"] == "sarsa"
        assert len(r_bt.json()["q_table_heatmap"]) >= 1

        r_diag = client.get("/api/v1/diagnose/sh.600519", params={"rl_policy": "q_learning"})
        assert r_diag.status_code == 200
        assert "rl_decision" in r_diag.json()
