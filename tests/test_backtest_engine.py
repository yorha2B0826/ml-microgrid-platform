"""Unit and integration tests for Member 3: RL Allocator enhancements & Vectorized Backtest."""

from pathlib import Path

import numpy as np
import pandas as pd

from backend.schemas import EpisodeRewardPoint, QTableRow
from quant.backtest.engine import (
    BacktestParams,
    build_daily_portfolio_series,
    build_proxy_regime_table,
    load_regime_table,
    run_ablation_suite,
    run_vectorized_backtest,
)
from quant.backtest.metrics import compute_cliff_diagnostics
from quant.models.rl_allocator import (
    CausalRollingSignalBinner,
    PortfolioRiskEnv,
    SignalConfidenceBinner,
    TabularRLAllocator,
    encode_state,
)


def _make_synthetic_panel(n_days: int = 240, n_stocks: int = 20, seed: int = 123):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    symbols = [f"sh.600{i:03d}" for i in range(n_stocks)]

    # Alternating bull / choppy / panic market blocks
    regime_cycle = np.array([(i // 30) % 3 for i in range(n_days)], dtype=int)
    regime_drift = np.where(regime_cycle == 0, 0.003, np.where(regime_cycle == 1, 0.0, -0.005))

    rows_score = []
    rows_panel = []
    bench_rets = []
    for t, dt in enumerate(dates):
        mkt = regime_drift[t] + rng.normal(0.0, 0.008)
        bench_rets.append(mkt)
        scores = rng.normal(0.0, 1.0, size=n_stocks)
        probs = np.clip(0.55 + 0.12 * (1 - regime_cycle[t]) + 0.05 * scores, 0.05, 0.95)
        for s_idx, sym in enumerate(symbols):
            tradable = not (t % 17 == 0 and s_idx == 0)
            stock_ret = mkt + 0.0015 * scores[s_idx] + rng.normal(0.0, 0.01)
            if t == n_days - 1:
                stock_ret = np.nan
            rows_score.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "alpha_score_lgbm": float(scores[s_idx]),
                    "alpha_score_gbdt": float(scores[s_idx] * 0.9),
                    "alpha_score_ridge": float(scores[s_idx] * 0.7),
                    "meta_win_prob": float(probs[s_idx]),
                    "meta_prob_rf": float(probs[s_idx]),
                    "meta_prob_lr": float(probs[s_idx]),
                    "meta_prob_svm": float(probs[s_idx]),
                }
            )
            rows_panel.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "is_tradable": tradable,
                    "fwd_ret_1d": stock_ret,
                }
            )

    oof_df = pd.DataFrame(rows_score)
    panel_df = pd.DataFrame(rows_panel)
    bench_df = pd.DataFrame({"date": dates, "daily_ret": bench_rets})
    macro_df = pd.DataFrame(
        {
            "date": dates,
            "rolling_vol_20d": np.select(
                [regime_cycle == 2, regime_cycle == 1], [0.30, 0.18], default=0.10
            ),
            "drawdown_60d": np.select(
                [regime_cycle == 2, regime_cycle == 1], [-0.15, -0.05], default=-0.01
            ),
            "trend_slope_20d": np.select(
                [regime_cycle == 2, regime_cycle == 1], [-0.8, 0.0], default=0.8
            ),
            "market_breadth_5d": np.select(
                [regime_cycle == 2, regime_cycle == 1], [0.25, 0.48], default=0.70
            ),
        }
    )
    return oof_df, panel_df, bench_df, macro_df


def test_signal_binner_leak_free_and_monotonic() -> None:
    train_vals = np.linspace(0.3, 0.8, 120)
    binner = SignalConfidenceBinner().fit(train_vals)
    assert binner.thresholds is not None
    low, high = binner.thresholds
    assert low < high
    assert binner.transform_one(0.1) == 0
    assert binner.transform_one(0.55) == 1
    assert binner.transform_one(0.95) == 2
    assert binner.transform_one(float("nan")) == 0

    # CausalRollingSignalBinner must have strictly zero lookahead
    rng = np.random.default_rng(9)
    series = rng.normal(0.5, 0.1, size=120)
    rolling = CausalRollingSignalBinner(window=30, min_periods=5)
    base_bins = rolling.transform(series)
    perturbed = series.copy()
    perturbed[70:] += 5.0
    after_bins = rolling.transform(perturbed)
    assert np.array_equal(base_bins[:70], after_bins[:70])


def test_proxy_regime_is_strictly_causal_on_train_cutoff() -> None:
    _, _, _, macro_df = _make_synthetic_panel(n_days=180)
    cutoff = macro_df["date"].iloc[100]

    base = build_proxy_regime_table(macro_df, train_end_date=cutoff)
    perturbed = macro_df.copy()
    # Mutate future test-period macro values dramatically; training cutoffs must not change.
    perturbed.loc[perturbed["date"] > cutoff, "rolling_vol_20d"] = 9.99
    perturbed.loc[perturbed["date"] > cutoff, "drawdown_60d"] = -0.99
    after = build_proxy_regime_table(perturbed, train_end_date=cutoff)

    in_sample_mask = base["date"] <= cutoff
    assert np.array_equal(
        base.loc[in_sample_mask, "regime_id"].to_numpy(),
        after.loc[in_sample_mask, "regime_id"].to_numpy(),
    )


def test_load_regime_table_prefers_unsupervised_and_maps_dbscan_noise(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", periods=5)
    regime_file = tmp_path / "regime_daily.parquet"
    pd.DataFrame(
        {
            "date": dates,
            "regime_id": [0, 1, 2, -1, 0],
            "regime_label": ["低波慢牛", "高波震荡", "恐慌下跌", "噪声", "低波慢牛"],
            "position_cap": [1.0, 0.7, 0.4, 0.4, 1.0],
        }
    ).to_parquet(regime_file, index=False)

    df, source = load_regime_table(regime_path=regime_file)
    assert source == "unsupervised"
    # DBSCAN noise (-1) should map conservatively to panic (2)
    assert df["regime_id"].tolist() == [0, 1, 2, 2, 0]


def test_rl_allocator_save_load_diagnose_and_unvisited_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_days = 150
    regimes = np.zeros(n_days, dtype=int)  # Only regime 0 visited during training
    signals = np.full(n_days, 2, dtype=int)
    returns = rng.normal(0.004, 0.004, size=n_days)

    env = PortfolioRiskEnv(portfolio_returns=returns, regime_ids=regimes, signal_bins=signals)
    agent = TabularRLAllocator(algorithm="q_learning", episodes=80, n_seeds=2, random_state=42)
    agent.fit(env)

    cov = agent.state_coverage_summary()
    assert cov["total_states"] == 27
    assert cov["visited_states"] >= 1

    # Unvisited state (regime=0, signal=1, dd=0) inherits from visited regime=0 rather than 0.0
    diag = agent.diagnose_state(regime_id=0, signal_bin=1, drawdown=0.01, n_selected_stocks=20)
    assert diag["policy"] == "q_learning"
    assert diag["target_gross_position"] > 0.0
    assert len(diag["q_values"]) == 4

    bundle_path = tmp_path / "rl_q_learning.joblib"
    agent.save(bundle_path, metadata={"regime_source": "proxy"})
    loaded, meta = TabularRLAllocator.load(bundle_path)
    assert meta["regime_source"] == "proxy"
    assert np.allclose(loaded.q_table, agent.q_table)


def test_vectorized_backtest_all_policies_schema_and_speed(tmp_path: Path) -> None:
    oof_df, panel_df, bench_df, macro_df = _make_synthetic_panel(n_days=220, n_stocks=25)
    macro_file = tmp_path / "macro_features.parquet"
    macro_df.to_parquet(macro_file, index=False)

    daily = build_daily_portfolio_series(oof_df, panel_df, BacktestParams(rebalance_freq=5))
    # Causal settlement retains all 220 dates with finite close-to-close returns
    assert len(daily) == 220
    assert np.isfinite(daily["portfolio_return"]).all()

    ablation = run_ablation_suite(
        signals_df=oof_df,
        benchmark_df=bench_df,
        base_params=BacktestParams(rl_episodes=60, rl_n_seeds=2, rebalance_freq=5),
        market_panel=panel_df,
        regime_path=tmp_path / "nonexistent_regime.parquet",
        macro_path=macro_file,
    )
    assert ablation["regime_source"] == "proxy"

    for policy in ("q_learning", "sarsa", "rule", "const_30", "full_invest"):
        res = ablation["runs"][policy]
        assert res["elapsed_ms"] < 1500.0
        assert set(res["metrics"].keys()) >= {
            "annual_return",
            "benchmark_return",
            "excess_return",
            "sharpe",
            "sortino",
            "max_drawdown",
            "calmar",
            "annual_turnover",
            "avg_position",
        }
        assert "breach_count" in res["cliff_diagnostics"]
        assert "cliff_days" in res["cliff_diagnostics"]
        curves = res["curves"]
        n_pts = len(curves["dates"])
        assert n_pts > 20
        for key in ("strategy_nav", "benchmark_nav", "excess_nav", "drawdown", "position_ratio"):
            assert len(curves[key]) == n_pts
        assert all(d <= 1e-12 for d in curves["drawdown"])

        if policy in ("q_learning", "sarsa"):
            assert len(res["q_table_heatmap"]) == 27
            # Validate strict Pydantic schema compatibility with Member 4's FastAPI backend
            for row in res["q_table_heatmap"]:
                QTableRow(**row)
            assert len(res["episode_rewards"]) == 60
            EpisodeRewardPoint(**res["episode_rewards"][0])
        else:
            assert res["q_table_heatmap"] == []
            assert res["episode_rewards"] == []

    # Constant 30% baseline must hold exact 0.30 exposure every day
    assert all(
        np.isclose(w, 0.30) for w in ablation["runs"]["const_30"]["curves"]["position_ratio"]
    )

    # Higher trading costs must reduce or equal final OOS net NAV for deterministic full_invest
    low_cost = run_vectorized_backtest(
        signals_df=ablation["daily"],
        benchmark_df=bench_df,
        params=BacktestParams(rl_policy="full_invest", cost_bps=0.0),
    )
    high_cost = run_vectorized_backtest(
        signals_df=ablation["daily"],
        benchmark_df=bench_df,
        params=BacktestParams(rl_policy="full_invest", cost_bps=50.0),
    )
    assert low_cost["curves"]["strategy_nav"][-1] >= high_cost["curves"]["strategy_nav"][-1]


def test_turnover_buffer_reduces_churn_and_multi_phase_fit() -> None:
    oof_df, panel_df, _, _ = _make_synthetic_panel(n_days=160, n_stocks=30)
    no_buf = build_daily_portfolio_series(
        oof_df, panel_df, BacktestParams(rebalance_freq=5, hold_buffer_mult=1.0, prob_threshold=0.0)
    )
    with_buf = build_daily_portfolio_series(
        oof_df, panel_df, BacktestParams(rebalance_freq=5, hold_buffer_mult=2.5, prob_threshold=0.0)
    )
    assert with_buf["underlying_turnover"].sum() < no_buf["underlying_turnover"].sum()

    rng = np.random.default_rng(11)
    envs = [
        PortfolioRiskEnv(
            portfolio_returns=rng.normal(0.002, 0.01, size=40),
            regime_ids=rng.integers(0, 3, size=40),
            signal_bins=rng.integers(0, 3, size=40),
        )
        for _ in range(5)
    ]
    agent = TabularRLAllocator(algorithm="sarsa", episodes=50, n_seeds=2).fit(envs)
    assert len(agent.episode_rewards) == 50
    assert agent.state_coverage_summary()["visited_states"] > 0


def test_pre_oof_warmstart_is_strictly_prior_to_test(tmp_path: Path) -> None:
    oof_df, panel_df, bench_df, macro_df = _make_synthetic_panel(n_days=280, n_stocks=20)
    # Keep OOF starting at day 100 while benchmark & macro cover all 280 days (days 0..99 pre-OOF)
    cutoff_oof = macro_df["date"].iloc[100]
    oof_late = oof_df.loc[oof_df["date"] >= cutoff_oof].reset_index(drop=True)
    panel_late = panel_df.loc[panel_df["date"] >= cutoff_oof].reset_index(drop=True)
    macro_file = tmp_path / "macro_features.parquet"
    macro_df.to_parquet(macro_file, index=False)

    res = run_vectorized_backtest(
        signals_df=oof_late,
        benchmark_df=bench_df,
        params=BacktestParams(
            rl_policy="sarsa",
            rl_episodes=50,
            rl_n_seeds=2,
            enable_pre_oof_warmstart=True,
        ),
        market_panel=panel_late,
        regime_path=tmp_path / "missing_regime.parquet",
        macro_path=macro_file,
    )
    meta = res["metadata"]
    assert meta["pre_oof_warmstart_days"] > 0
    assert meta["train_start"] < meta["oof_train_start"]
    assert meta["evaluation_mode"] == "walk_forward"
    assert len(meta["wf_folds"]) >= 2
    for fold in meta["wf_folds"]:
        assert fold["train_end"] < fold["test_start"]


def test_walk_forward_strict_no_future_leakage(tmp_path: Path) -> None:
    oof_df, panel_df, bench_df, macro_df = _make_synthetic_panel(n_days=220, n_stocks=20)
    macro_file = tmp_path / "macro_features.parquet"
    macro_df.to_parquet(macro_file, index=False)

    params = BacktestParams(
        rl_policy="sarsa",
        evaluation_mode="walk_forward",
        wf_min_oof_train_days=80,
        wf_step_days=40,
        rl_episodes=40,
        rl_n_seeds=2,
        enable_pre_oof_warmstart=False,
    )
    base = run_vectorized_backtest(
        signals_df=oof_df,
        benchmark_df=bench_df,
        params=params,
        market_panel=panel_df,
        regime_path=tmp_path / "missing_regime.parquet",
        macro_path=macro_file,
    )
    first_fold_days = base["metadata"]["wf_folds"][0]["test_days"]
    cutoff_date = pd.Timestamp(base["metadata"]["wf_folds"][0]["test_end"])

    # Corrupt future test returns and macro features strictly after fold 0 ends;
    # fold 0's out-of-sample positions & NAV must remain bit-for-bit identical.
    panel_mut = panel_df.copy()
    panel_mut.loc[panel_mut["date"] > cutoff_date, "fwd_ret_1d"] = -0.35
    macro_mut = macro_df.copy()
    macro_mut.loc[macro_mut["date"] > cutoff_date, "rolling_vol_20d"] = 5.0
    macro_mut_file = tmp_path / "macro_mut.parquet"
    macro_mut.to_parquet(macro_mut_file, index=False)

    after = run_vectorized_backtest(
        signals_df=oof_df,
        benchmark_df=bench_df,
        params=params,
        market_panel=panel_mut,
        regime_path=tmp_path / "missing_regime.parquet",
        macro_path=macro_mut_file,
    )
    assert (
        base["curves"]["position_ratio"][:first_fold_days]
        == after["curves"]["position_ratio"][:first_fold_days]
    )
    assert (
        base["curves"]["strategy_nav"][:first_fold_days]
        == after["curves"]["strategy_nav"][:first_fold_days]
    )


def test_close_decision_invariant_to_next_open_and_next_volume() -> None:
    """Verify day T close decision NEVER peeks at open_{T+1} gap or volume_{T+1}."""
    dates = pd.bdate_range("2024-01-02", periods=30)
    symbols = ["sh.600000", "sh.600001", "sh.600002", "sh.600003"]
    rows_score, rows_panel = [], []
    for dt in dates:
        for s_idx, sym in enumerate(symbols):
            rows_score.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "alpha_score_lgbm": float(4 - s_idx),
                    "meta_win_prob": 0.70,
                    "meta_prob_rf": 0.70,
                }
            )
            rows_panel.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "open": 10.0,
                    "close": 10.0,
                    "pre_close": 10.0,
                    "volume": 1000.0,
                    "tradestatus": 1,
                    "is_st": 0,
                }
            )
    oof_df = pd.DataFrame(rows_score)
    panel_base = pd.DataFrame(rows_panel)
    bench_df = pd.DataFrame({"date": dates, "daily_ret": np.zeros(len(dates))})
    regime_df = pd.DataFrame(
        {"date": dates, "regime_id": np.zeros(len(dates), dtype=int), "position_cap": 1.0}
    )

    # Craft a frozen agent whose action flips from 1.0 (dd_bin=0) to 0.0 (dd_bin>=1)
    agent = TabularRLAllocator(algorithm="q_learning")
    agent.state_visit_counts[:] = 10
    for r in range(3):
        for s in range(3):
            agent.q_table[encode_state(r, s, 0)] = [0.0, 0.1, 0.2, 1.0]
            agent.q_table[encode_state(r, s, 1)] = [1.0, 0.0, 0.0, 0.0]
            agent.q_table[encode_state(r, s, 2)] = [1.0, 0.0, 0.0, 0.0]

    params = BacktestParams(
        rl_policy="q_learning",
        evaluation_mode="holdout",
        train_ratio=0.5,
        embargo_days=1,
        rebalance_freq=1,
        enable_meta_labeling=False,
        enable_pre_oof_warmstart=False,
    )
    # Test starts at index 16 (dates[16]); mutate open and volume at dates[17] ONLY.
    # The decision made at dates[16] close (executed at dates[17] open) MUST stay 1.0.
    panel_mut = panel_base.copy()
    crash_date = dates[17]
    panel_mut.loc[panel_mut["date"] == crash_date, "open"] = 7.0
    panel_mut.loc[panel_mut["date"] == crash_date, "close"] = 7.0
    panel_mut.loc[panel_mut["date"] == crash_date, "volume"] = 0.0

    daily_base = build_daily_portfolio_series(oof_df, panel_base, params)
    daily_mut = build_daily_portfolio_series(oof_df, panel_mut, params)
    # Day 16 selection & intraday must be completely unaffected by day 17 open/volume
    assert daily_base.loc[16, "n_selected"] == daily_mut.loc[16, "n_selected"]
    assert np.isclose(daily_base.loc[16, "intraday_ret"], daily_mut.loc[16, "intraday_ret"])

    res_base = run_vectorized_backtest(
        oof_df,
        bench_df,
        params,
        market_panel=panel_base,
        regime_df=regime_df,
        preloaded_agent=agent,
    )
    res_mut = run_vectorized_backtest(
        oof_df,
        bench_df,
        params,
        market_panel=panel_mut,
        regime_df=regime_df,
        preloaded_agent=agent,
    )
    # Index 1 in OOS corresponds to execution on dates[17] (decided at dates[16] close)
    assert res_base["curves"]["position_ratio"][1] == 1.0
    assert res_mut["curves"]["position_ratio"][1] == 1.0


def test_train_env_and_backtest_daily_settlement_exact_match() -> None:
    """Verify training `PortfolioRiskEnv` and OOS backtest share identical daily settlement."""
    rng = np.random.default_rng(77)
    n_days = 60
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    ov = rng.normal(0.0, 0.004, size=n_days)
    intra = rng.normal(0.001, 0.008, size=n_days)
    st = np.where(np.arange(n_days) % 5 == 0, 0.35, 0.0)
    regs = rng.integers(0, 3, size=n_days)
    sigs = rng.uniform(0.3, 0.7, size=n_days)

    daily = pd.DataFrame(
        {
            "date": dates,
            "overnight_ret": ov,
            "intraday_ret": intra,
            "portfolio_return": (1.0 + ov) * (1.0 + intra) - 1.0,
            "underlying_turnover": st,
            "signal_confidence": sigs,
            "regime_id": regs,
            "position_cap": 1.0,
            "n_selected": 30,
        }
    )
    bench = pd.DataFrame({"date": dates, "daily_ret": np.zeros(n_days)})
    binner = CausalRollingSignalBinner(window=20, min_periods=5)
    sig_bins = binner.transform(sigs)

    agent = TabularRLAllocator(algorithm="sarsa")
    agent.state_visit_counts[:] = 10
    agent.q_table = rng.normal(0.0, 1.0, size=(27, 4))

    params = BacktestParams(
        rl_policy="sarsa",
        evaluation_mode="holdout",
        train_ratio=0.5,
        embargo_days=1,
        rebalance_freq=5,
        cost_bps=15.0,
        drawdown_penalty=2.0,
        enable_pre_oof_warmstart=False,
    )
    bt = run_vectorized_backtest(
        daily, bench, params, preloaded_agent=agent, preloaded_binner=binner
    )

    # Mirror exact OOS span starting at decision day (test_start - 1) inside PortfolioRiskEnv
    test_start = int(round(n_days * params.train_ratio)) + params.embargo_days
    sub = daily.iloc[test_start - 1 :].reset_index(drop=True)
    env = PortfolioRiskEnv(
        portfolio_returns=sub["portfolio_return"].to_numpy(),
        regime_ids=sub["regime_id"].to_numpy(),
        signal_bins=sig_bins[test_start - 1 :],
        cost_bps=params.cost_bps,
        drawdown_penalty=params.drawdown_penalty,
        underlying_turnover=sub["underlying_turnover"].to_numpy(),
        cliff_threshold=0.08,
        overnight_returns=sub["overnight_ret"].to_numpy(),
        intraday_returns=sub["intraday_ret"].to_numpy(),
        decision_step=params.rebalance_freq,
    )
    state = env.reset()
    done = False
    while not done:
        a_idx, _ = agent.predict_action(state)
        state, _, done, _ = env.step(a_idx)

    assert np.isclose(bt["curves"]["strategy_nav"][-1], env.nav, atol=1e-6)
    assert np.isclose(abs(bt["curves"]["drawdown"][-1]), env.prev_dd, atol=1e-6)


def test_cliff_diagnostics_and_eval_epsilon_reproducibility(tmp_path: Path) -> None:
    dd = np.array([0.0, 0.05, 0.09, 0.11, 0.06, 0.085, 0.07])
    diag = compute_cliff_diagnostics(dd, cliff_threshold=0.08)
    assert diag["ever_breached"] is True
    assert diag["breach_count"] == 2
    assert diag["cliff_days"] == 3
    assert diag["first_breach_day"] == 2

    oof_df, panel_df, bench_df, macro_df = _make_synthetic_panel(n_days=200, n_stocks=20)
    macro_file = tmp_path / "macro_features.parquet"
    macro_df.to_parquet(macro_file, index=False)
    p0 = BacktestParams(
        rl_policy="sarsa", rl_episodes=40, rl_n_seeds=1, eval_epsilon=0.0, eval_seed=99
    )
    p1 = BacktestParams(
        rl_policy="sarsa", rl_episodes=40, rl_n_seeds=1, eval_epsilon=0.25, eval_seed=99
    )
    r0 = run_vectorized_backtest(
        oof_df, bench_df, p0, market_panel=panel_df,
        regime_path=tmp_path / "none.parquet", macro_path=macro_file,
    )
    r1a = run_vectorized_backtest(
        oof_df, bench_df, p1, market_panel=panel_df,
        regime_path=tmp_path / "none.parquet", macro_path=macro_file,
    )
    r1b = run_vectorized_backtest(
        oof_df, bench_df, p1, market_panel=panel_df,
        regime_path=tmp_path / "none.parquet", macro_path=macro_file,
    )
    assert r1a["curves"]["position_ratio"] == r1b["curves"]["position_ratio"]
    assert r1a["curves"]["position_ratio"] != r0["curves"]["position_ratio"]
