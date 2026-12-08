"""Train Member 3 RL models (Q-Learning & SARSA), run ablations, and export artifacts.

Includes:
- 5-way OOS ablation: Q-Learning, SARSA, same-cadence Rule, Const-30% exposure, Full-Invest
- Pre-OOF historical warm-start ON vs OFF ablation
- Assignment-8 exploration ablation: frozen policy under eps=0.0 vs eps=0.10 across paired
  random seeds & rolling folds, tracking >=8% drawdown-cliff breach counts and dwell days.

Run from repository root:
    uv run --locked --with matplotlib python -m scripts.train_rl
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from quant.backtest.engine import BacktestParams, run_ablation_suite, run_vectorized_backtest
from quant.config import (
    DEFAULT_CONFIG,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from quant.models.rl_allocator import REGIME_NAMES, SIGNAL_NAMES

ABLATION_POLICIES = ("q_learning", "sarsa", "rule", "const_30", "full_invest")


def _replace_file(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as staged:
        temp = Path(staged.name)
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _write_json(data: dict, path: Path) -> None:
    _replace_file(
        path,
        lambda temp: temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        ),
    )


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


def _run_exploration_ablation(
    daily: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    regime_df: pd.DataFrame | None,
    regime_source: str,
    base_params: BacktestParams,
    seeds: tuple[int, ...] = (42, 139, 236, 333, 430),
    eval_epsilons: tuple[float, ...] = (0.0, 0.10),
) -> dict:
    """Assignment-8 style paired-seed exploration ablation (eps=0 vs fixed small eps)."""
    summary: dict[str, dict] = {}
    for algo in ("q_learning", "sarsa"):
        summary[algo] = {}
        for eps in eval_epsilons:
            seed_runs: list[dict] = []
            fold_rets_all: list[float] = []
            fold_dds_all: list[float] = []
            fold_breaches_all: list[float] = []

            for seed in seeds:
                p = BacktestParams(
                    **{
                        **base_params.__dict__,
                        "rl_policy": algo,
                        "rl_n_seeds": 1,
                        "random_state": seed,
                        "eval_epsilon": eps,
                        "eval_seed": seed + 5000,
                    }
                )
                res = run_vectorized_backtest(
                    signals_df=daily,
                    benchmark_df=benchmark_df,
                    params=p,
                    regime_df=regime_df,
                    regime_source=regime_source,
                )
                m = res["metrics"]
                c = res["cliff_diagnostics"]
                seed_runs.append(
                    {
                        "seed": seed,
                        "annual_return": m["annual_return"],
                        "sharpe": m["sharpe"],
                        "max_drawdown": m["max_drawdown"],
                        "calmar": m["calmar"],
                        "avg_position": m["avg_position"],
                        "breach_count": c["breach_count"],
                        "cliff_days": c["cliff_days"],
                        "ever_breached": c["ever_breached"],
                    }
                )
                for fold in res["metadata"]["wf_folds"]:
                    fold_rets_all.append(float(fold["annual_return"]))
                    fold_dds_all.append(float(fold["max_drawdown"]))
                    fold_breaches_all.append(float(fold["cliff_breach_count"]))

            key = f"eps_{eps:.2f}"
            summary[algo][key] = {
                "eval_epsilon": eps,
                "n_seeds": len(seeds),
                "seed_metrics": {
                    "annual_return": _mean_std([r["annual_return"] for r in seed_runs]),
                    "sharpe": _mean_std([r["sharpe"] for r in seed_runs]),
                    "max_drawdown": _mean_std([r["max_drawdown"] for r in seed_runs]),
                    "calmar": _mean_std([r["calmar"] for r in seed_runs]),
                    "avg_position": _mean_std([r["avg_position"] for r in seed_runs]),
                    "breach_count": _mean_std([r["breach_count"] for r in seed_runs]),
                    "cliff_days": _mean_std([r["cliff_days"] for r in seed_runs]),
                    "ever_breached_rate": round(
                        float(np.mean([1.0 if r["ever_breached"] else 0.0 for r in seed_runs])), 4
                    ),
                },
                "fold_dispersion": {
                    "fold_annual_return": _mean_std(fold_rets_all),
                    "fold_max_drawdown": _mean_std(fold_dds_all),
                    "fold_breach_count": _mean_std(fold_breaches_all),
                },
                "per_seed": seed_runs,
            }
    return summary


def _draw_figures(
    ablation: dict, sweep: list[dict], exploration: dict, output_dir: Path
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    runs = ablation["runs"]

    def save(fig, name: str) -> None:
        fig.tight_layout()
        target = output_dir / f"{name}.png"
        _replace_file(target, lambda p: fig.savefig(p, dpi=175))
        plt.close(fig)
        saved.append(str(target))

    colors = {
        "q_learning": "#245fe5",
        "sarsa": "#0f9d58",
        "rule": "#f4b400",
        "const_30": "#9c27b0",
        "full_invest": "#db4437",
        "benchmark": "#7688a8",
    }
    labels = {
        "q_learning": "Q-Learning (Off-Policy)",
        "sarsa": "SARSA (On-Policy)",
        "rule": "Rule Cap (5d)",
        "const_30": "Const 30% Exposure",
        "full_invest": "Full Invest",
    }

    # 1. NAV & Drawdown comparison (all 5 policies)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    dates = pd.to_datetime(runs["q_learning"]["curves"]["dates"])
    axes[0].plot(
        dates,
        runs["q_learning"]["curves"]["benchmark_nav"],
        label="HS300 Benchmark",
        color=colors["benchmark"],
        linestyle="--",
        linewidth=1.3,
    )
    for key in ABLATION_POLICIES:
        axes[0].plot(
            dates,
            runs[key]["curves"]["strategy_nav"],
            label=labels[key],
            color=colors[key],
            linewidth=1.4,
        )
        axes[1].plot(
            dates,
            np.array(runs[key]["curves"]["drawdown"]) * 100.0,
            label=labels[key],
            color=colors[key],
            linewidth=1.2,
        )
    axes[1].axhline(-8.0, color="#b71c1c", linestyle=":", linewidth=1.0, label="8% Cliff")
    axes[0].set(title="Out-of-Sample NAV Comparison (5-Way Ablation)", ylabel="Net Asset Value")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].set(title="Out-of-Sample Drawdown (%)", ylabel="Drawdown (%)")
    axes[1].grid(alpha=0.25)
    axes[1].tick_params(axis="x", labelrotation=25)
    save(fig, "ablation_nav_drawdown")

    # 2. Dynamic position ratio
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for key in ("q_learning", "sarsa", "rule", "const_30"):
        ax.step(
            dates,
            runs[key]["curves"]["position_ratio"],
            where="post",
            label=labels[key],
            color=colors[key],
            linewidth=1.25,
            alpha=0.9,
        )
    ax.set(
        title="Out-of-Sample Dynamic Gross Position Exposure",
        ylabel="Target Gross Position",
        ylim=(-0.05, 1.10),
    )
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.25)
    ax.tick_params(axis="x", labelrotation=25)
    save(fig, "dynamic_position_ratio")

    # 3. 27x4 Q-Table comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    y_labels = [
        f"R{r}-S{s}-D{d}"
        for r in range(len(REGIME_NAMES))
        for s in range(len(SIGNAL_NAMES))
        for d in range(3)
    ]
    action_labels = [str(w) for w in DEFAULT_CONFIG.rl_actions]
    for ax, key in zip(axes, ("q_learning", "sarsa"), strict=True):
        mat = np.array([row["q_values"] for row in runs[key]["q_table_heatmap"]], dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(action_labels)))
        ax.set_xticklabels(action_labels)
        ax.set_yticks(range(27))
        ax.set_yticklabels(y_labels, fontsize=7)
        ax.set(title=f"{labels[key]} Q-Table (27x4)", xlabel="Target Exposure Action")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "q_table_comparison")

    # 4. Convergence & lambda sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for key in ("q_learning", "sarsa"):
        pts = runs[key]["episode_rewards"]
        axes[0].plot(
            [p["episode"] for p in pts],
            [p["reward"] for p in pts],
            label=labels[key],
            color=colors[key],
            linewidth=1.3,
        )
    axes[0].set(
        title="In-Sample Training Convergence (Latest Fold)",
        xlabel="Episode",
        ylabel="Reward",
    )
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    lambdas = [row["drawdown_penalty"] for row in sweep]
    axes[1].plot(
        lambdas,
        [row["q_learning"]["max_drawdown"] * 100 for row in sweep],
        "o-",
        color=colors["q_learning"],
        label="Q-Learning MaxDD (%)",
    )
    axes[1].plot(
        lambdas,
        [row["sarsa"]["max_drawdown"] * 100 for row in sweep],
        "s-",
        color=colors["sarsa"],
        label="SARSA MaxDD (%)",
    )
    axes[1].set(
        title="Drawdown Penalty Sensitivity (OOS MaxDD)",
        xlabel="Drawdown Penalty (lambda)",
        ylabel="Max Drawdown (%)",
    )
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    save(fig, "episode_convergence_and_sensitivity")

    # 5. Assignment-8 exploration ablation (eps=0.00 vs eps=0.10)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(2)
    width = 0.34
    for idx, algo in enumerate(("q_learning", "sarsa")):
        offset = -width / 2 if idx == 0 else width / 2
        dd_means = [
            exploration[algo][k]["seed_metrics"]["max_drawdown"]["mean"] * 100
            for k in ("eps_0.00", "eps_0.10")
        ]
        dd_stds = [
            exploration[algo][k]["seed_metrics"]["max_drawdown"]["std"] * 100
            for k in ("eps_0.00", "eps_0.10")
        ]
        cd_means = [
            exploration[algo][k]["seed_metrics"]["cliff_days"]["mean"]
            for k in ("eps_0.00", "eps_0.10")
        ]
        cd_stds = [
            exploration[algo][k]["seed_metrics"]["cliff_days"]["std"]
            for k in ("eps_0.00", "eps_0.10")
        ]
        axes[0].bar(
            x + offset,
            dd_means,
            width,
            yerr=dd_stds,
            capsize=4,
            label=labels[algo],
            color=colors[algo],
        )
        axes[1].bar(
            x + offset,
            cd_means,
            width,
            yerr=cd_stds,
            capsize=4,
            label=labels[algo],
            color=colors[algo],
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Greedy (eps=0.00)", "Exploring (eps=0.10)"])
    axes[0].set(title="OOS Max Drawdown (Mean +/- Std across Seeds)", ylabel="MaxDD (%)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Greedy (eps=0.00)", "Exploring (eps=0.10)"])
    axes[1].set(title="Days Spent in >=8% Drawdown Cliff", ylabel="Trading Days")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    save(fig, "exploration_cliff_ablation")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-model", default="lightgbm", choices=["lightgbm", "gbdt", "ridge"])
    parser.add_argument("--meta-model", default="rf", choices=["rf", "lr", "svm"])
    parser.add_argument(
        "--regime-model", default="kmeans", choices=["kmeans", "hierarchical", "dbscan", "gmm"]
    )
    parser.add_argument(
        "--eval-mode",
        default="walk_forward",
        choices=["walk_forward", "holdout"],
        help="Evaluation protocol: rolling walk_forward (default) or single holdout.",
    )
    parser.add_argument("--top-pct", type=float, default=0.10)
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.38,
        help="Meta-labeling probability threshold (aligned with calibrated base rate ~0.41).",
    )
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_CONFIG.single_side_cost_bps)
    parser.add_argument(
        "--drawdown-penalty", type=float, default=DEFAULT_CONFIG.rl_drawdown_penalty
    )
    parser.add_argument("--rebalance-freq", type=int, default=DEFAULT_CONFIG.forward_horizon)
    parser.add_argument(
        "--hold-buffer-mult",
        type=float,
        default=2.0,
        help="Turnover buffer multiplier: keep held stocks within top_pct * mult.",
    )
    parser.add_argument("--episodes", type=int, default=210)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument(
        "--representation",
        default="factored",
        choices=["factored", "tabular"],
        help="RL value representation: factored coarse-coding Ridge-TD (default) or raw tabular.",
    )
    parser.add_argument("--no-meta", action="store_true", help="Disable meta-labeling filter.")
    parser.add_argument(
        "--pre-oof",
        action="store_true",
        help="Enable optional pre-OOF 2022-2023 index warm-start trajectories.",
    )
    args = parser.parse_args()

    t0 = perf_counter()
    oof_path = REPORTS_DIR / "alpha_oof_scores.parquet"
    if not oof_path.exists():
        raise FileNotFoundError(
            f"Missing {oof_path}. Run Member 2's supervised pipeline first:\n"
            "    uv run --locked --with matplotlib python -m scripts.train_supervised"
        )

    oof_scores = pd.read_parquet(oof_path)
    market_panel = pd.read_parquet(
        PROCESSED_DATA_DIR / "market_panel.parquet",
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
    benchmark_df = pd.read_parquet(PROCESSED_DATA_DIR / "index_daily.parquet")

    base_params = BacktestParams(
        alpha_model=args.alpha_model,
        regime_model=args.regime_model,
        meta_model=args.meta_model,
        top_pct=args.top_pct,
        prob_threshold=args.prob_threshold,
        cost_bps=args.cost_bps,
        drawdown_penalty=args.drawdown_penalty,
        evaluation_mode=args.eval_mode,
        enable_meta_labeling=not args.no_meta,
        enable_pre_oof_warmstart=args.pre_oof,
        rebalance_freq=args.rebalance_freq,
        hold_buffer_mult=args.hold_buffer_mult,
        rl_episodes=args.episodes,
        rl_representation=args.representation,
        rl_n_seeds=args.n_seeds,
    )

    ablation = run_ablation_suite(
        signals_df=oof_scores,
        benchmark_df=benchmark_df,
        base_params=base_params,
        market_panel=market_panel,
        policies=ABLATION_POLICIES,
    )

    daily = ablation["daily"]
    binner = ablation["binner"]
    regime_source = ablation["regime_source"]
    regime_df = ablation.get("regime_df")

    for algo in ("q_learning", "sarsa"):
        agent = ablation["agents"][algo]
        run_meta = ablation["runs"][algo]["metadata"]
        model_path = MODELS_DIR / f"rl_{algo}.joblib"
        agent.save(
            model_path,
            metadata={
                "algorithm": algo,
                "regime_source": regime_source,
                "params": base_params.__dict__,
                "signal_thresholds": (
                    list(binner.thresholds) if binner and binner.thresholds else None
                ),
                "train_start": run_meta["train_start"],
                "train_end": run_meta["train_end"],
                "test_start": run_meta["test_start"],
                "test_end": run_meta["test_end"],
                "state_coverage": run_meta["state_coverage"],
            },
        )

    # Pre-OOF warmstart ON vs OFF ablation (same rolling windows & costs)
    warmstart_ablation: dict[str, dict] = {}
    for flag_label, flag_val in (("warmstart_on", True), ("warmstart_off", False)):
        warmstart_ablation[flag_label] = {}
        for algo in ("q_learning", "sarsa"):
            p = BacktestParams(
                **{
                    **base_params.__dict__,
                    "rl_policy": algo,
                    "enable_pre_oof_warmstart": flag_val,
                }
            )
            res = run_vectorized_backtest(
                signals_df=daily,
                benchmark_df=benchmark_df,
                params=p,
                regime_df=regime_df,
                regime_source=regime_source,
            )
            warmstart_ablation[flag_label][algo] = {
                "metrics": res["metrics"],
                "cliff_diagnostics": res["cliff_diagnostics"],
            }

    # Sensitivity sweep over drawdown penalty lambda
    sweep_rows: list[dict] = []
    for lam in (0.5, 1.0, 2.0, 4.0, 6.0):
        row: dict = {"drawdown_penalty": lam}
        for algo in ("q_learning", "sarsa"):
            p = BacktestParams(
                **{**base_params.__dict__, "rl_policy": algo, "drawdown_penalty": lam}
            )
            res = run_vectorized_backtest(
                signals_df=daily,
                benchmark_df=benchmark_df,
                params=p,
                regime_df=regime_df,
                regime_source=regime_source,
            )
            row[algo] = res["metrics"]
            row[f"{algo}_cliff"] = res["cliff_diagnostics"]
        sweep_rows.append(row)

    # Assignment-8 exploration ablation (eps=0.0 vs eps=0.10 across paired seeds & folds)
    exploration_ablation = _run_exploration_ablation(
        daily=daily,
        benchmark_df=benchmark_df,
        regime_df=regime_df,
        regime_source=regime_source,
        base_params=base_params,
    )

    last_row = daily.iloc[-1]
    last_sig_bin = binner.transform_one(float(last_row["signal_confidence"])) if binner else 1
    diagnose_examples = {
        algo: ablation["agents"][algo].diagnose_state(
            regime_id=int(last_row["regime_id"]),
            signal_bin=last_sig_bin,
            drawdown=abs(float(ablation["runs"][algo]["curves"]["drawdown"][-1])),
            n_selected_stocks=max(1, int(last_row["n_selected"])),
        )
        for algo in ("q_learning", "sarsa")
    }

    figures = _draw_figures(
        ablation, sweep_rows, exploration_ablation, REPORTS_DIR / "rl_figures"
    )

    report = {
        "regime_source": regime_source,
        "params": base_params.__dict__,
        "split": {
            "evaluation_mode": ablation["runs"]["q_learning"]["metadata"]["evaluation_mode"],
            "train_start": ablation["runs"]["q_learning"]["metadata"]["train_start"],
            "train_end": ablation["runs"]["q_learning"]["metadata"]["train_end"],
            "test_start": ablation["runs"]["q_learning"]["metadata"]["test_start"],
            "test_end": ablation["runs"]["q_learning"]["metadata"]["test_end"],
            "train_days": ablation["runs"]["q_learning"]["metadata"]["train_days"],
            "test_days": ablation["runs"]["q_learning"]["metadata"]["test_days"],
            "wf_folds": ablation["runs"]["q_learning"]["metadata"]["wf_folds"],
        },
        "ablation_summary": {
            policy: {
                **ablation["runs"][policy]["metrics"],
                "cliff_breach_count": ablation["runs"][policy]["cliff_diagnostics"][
                    "breach_count"
                ],
                "cliff_days": ablation["runs"][policy]["cliff_diagnostics"]["cliff_days"],
            }
            for policy in ABLATION_POLICIES
        },
        "warmstart_ablation": warmstart_ablation,
        "exploration_ablation": exploration_ablation,
        "runs": ablation["runs"],
        "lambda_sensitivity": sweep_rows,
        "diagnose_examples": diagnose_examples,
        "figures": figures,
        "elapsed_seconds": round(perf_counter() - t0, 2),
    }
    report_path = REPORTS_DIR / "rl_ablation_report.json"
    _write_json(report, report_path)

    print(
        f"\n[RL Training & Ablation Complete] regime_source={regime_source} "
        f"({report['elapsed_seconds']}s)"
    )
    n_folds = len(report["split"]["wf_folds"])
    print(
        f"Mode: {report['split']['evaluation_mode']} ({n_folds} folds) | "
        f"Train: {report['split']['train_start']}..{report['split']['train_end']} "
        f"({report['split']['train_days']}d) | "
        f"OOS Test: {report['split']['test_start']}..{report['split']['test_end']} "
        f"({report['split']['test_days']}d)"
    )
    header = (
        f"{'Policy':<13} {'AnnRet':>8} {'Excess':>8} {'Sharpe':>7} {'Sortino':>8} "
        f"{'MaxDD':>7} {'Calmar':>7} {'Turn':>6} {'Pos':>5} {'Brch8':>5} {'Day8':>5}"
    )
    print(header)
    print("-" * len(header))
    for policy in ABLATION_POLICIES:
        m = report["ablation_summary"][policy]
        print(
            f"{policy:<13} {m['annual_return']:>8.2%} {m['excess_return']:>8.2%} "
            f"{m['sharpe']:>7.3f} {m['sortino']:>8.3f} {m['max_drawdown']:>7.2%} "
            f"{m['calmar']:>7.3f} {m['annual_turnover']:>6.2f} {m['avg_position']:>5.2f} "
            f"{m['cliff_breach_count']:>5d} {m['cliff_days']:>5d}"
        )

    print("\n[Pre-OOF Warmstart Ablation]")
    for flag_label in ("warmstart_on", "warmstart_off"):
        for algo in ("q_learning", "sarsa"):
            m = warmstart_ablation[flag_label][algo]["metrics"]
            c = warmstart_ablation[flag_label][algo]["cliff_diagnostics"]
            print(
                f"  {flag_label:<13} {algo:<11} AnnRet={m['annual_return']:>7.2%} "
                f"Sharpe={m['sharpe']:>6.3f} MaxDD={m['max_drawdown']:>6.2%} "
                f"Calmar={m['calmar']:>6.3f} Pos={m['avg_position']:.2f} "
                f"Brch8={c['breach_count']} Day8={c['cliff_days']}"
            )

    print("\n[Assignment-8 Exploration Ablation (5 Paired Seeds x Rolling Folds)]")
    for algo in ("q_learning", "sarsa"):
        for eps_key in ("eps_0.00", "eps_0.10"):
            sm = exploration_ablation[algo][eps_key]["seed_metrics"]
            fd = exploration_ablation[algo][eps_key]["fold_dispersion"]
            print(
                f"  {algo:<11} {eps_key} | "
                f"Ret={sm['annual_return']['mean']:>6.2%}+/-{sm['annual_return']['std']:.2%} "
                f"Sh={sm['sharpe']['mean']:>5.2f}+/-{sm['sharpe']['std']:.2f} "
                f"DD={sm['max_drawdown']['mean']:>5.2%}+/-{sm['max_drawdown']['std']:.2%} "
                f"Brch8={sm['breach_count']['mean']:.1f}+/-{sm['breach_count']['std']:.1f} "
                f"Day8={sm['cliff_days']['mean']:.1f}+/-{sm['cliff_days']['std']:.1f} | "
                f"FoldDD={fd['fold_max_drawdown']['mean']:.2%}+/-"
                f"{fd['fold_max_drawdown']['std']:.2%}"
            )

    print(
        f"\nSaved models: {MODELS_DIR / 'rl_q_learning.joblib'}, "
        f"{MODELS_DIR / 'rl_sarsa.joblib'}"
    )
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
