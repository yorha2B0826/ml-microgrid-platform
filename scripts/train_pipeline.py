"""Train modules individually or build the complete ACN platform.

Usage:
- 数据校验：uv run --locked python -m scripts.fetch_data
- 成员 1（无监督）：uv run --locked python -m scripts.train_pipeline --stage profiles
- 成员 2（监督）：  uv run --locked python -m scripts.train_pipeline --stage supervised
- 成员 3（强化学习）：uv run --locked python -m scripts.train_pipeline --stage rl
- 全流程串联：     uv run --locked python -m scripts.train_pipeline --stage all
"""

import argparse
import csv
from datetime import UTC, datetime

from threadpoolctl import threadpool_limits

from charging.artifacts import model, save_model, save_report
from charging.backtest.engine import ACTIONS, FAST_KW, PORT_KW, SITE_KW, STEP, episodes, evaluate
from charging.backtest.oracle import energy_upper_bound
from charging.config import FEATURES, RAW_DATA, SEED
from charging.data.source import DIGEST, END, SOURCE, START, TEST_FROM, VALID_FROM, read_data
from charging.models.profiles import train_profiles
from charging.models.rl import empirical_value_iteration, train_td
from charging.models.supervised import fit_arrival, policy_inputs, prequential_policy_input, run_supervised
from charging.validation.time import split


def build_dataset_report(data, raw):
    periods = {"train": (START, VALID_FROM), "validation": (VALID_FROM, TEST_FROM), "test": (TEST_FROM, END)}
    return {
        "raw": raw,
        "source": SOURCE,
        "sha256": DIGEST,
        "seed": SEED,
        "generated_at": datetime.now(UTC).isoformat(),
        "splits": {
            name: {
                "start": begin.isoformat(),
                "end_exclusive": stop.isoformat(),
                "sessions": len(data[name]),
                "fast": sum(s.fast_charge for s in data[name]),
                "declared": sum(s.declared_hours > 0 for s in data[name]),
            }
            for name, (begin, stop) in periods.items()
        },
    }


def profile_stage(data):
    """Member 1 stage: Unsupervised session profiling."""
    models, metrics = train_profiles(data, SEED)
    save_model("profiles", models)
    save_report("profiles", metrics)
    print("Profile holdout:", metrics["kmeans"], metrics["dbscan"], flush=True)


def supervised_stage(data):
    """Member 2 stage: Supervised short-stay classification & demand regression."""
    models, metrics, test_predictions = run_supervised(data, SEED)
    save_model("supervised", models)
    save_report("prediction", metrics)
    FEATURES.mkdir(parents=True, exist_ok=True)
    with (FEATURES / "test_session_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "date",
                "device_type",
                "actual_short",
                "short_score",
                "actual_kwh",
                "predicted_kwh",
                "actual_hours",
                "predicted_hours",
            ]
        )
        for row, forecast in zip(data["test"], test_predictions, strict=True):
            writer.writerow(
                [
                    row.date,
                    "DC" if row.fast_charge else "AC",
                    int(row.duration <= 2),
                    f"{forecast[2]:.6f}",
                    round(row.energy, 4),
                    round(forecast[0], 4),
                    round(row.duration, 4),
                    round(forecast[1], 4),
                ]
            )
    print("Holdout frozen / same history / optimized:", metrics["test"], flush=True)


def rl_stage(data, runs):
    """Member 3 stage: Tabular RL dispatch & constrained replay evaluation."""
    train, validation, test = [data[key] for key in ("train", "validation", "test")]
    historical, historical_predictions = prequential_policy_input(train, SEED)
    initial_arrival = fit_arrival(train, SEED)
    batches = {
        "train": episodes(historical, START, VALID_FROM, historical_predictions),
        "validation": episodes(validation, VALID_FROM, TEST_FROM, policy_inputs(validation, initial_arrival)),
        "test": episodes(test, TEST_FROM, END, policy_inputs(test, model("supervised"))),
    }
    vi, residuals, visited = empirical_value_iteration(batches["train"], SEED)
    policies = {"FIFO": 0, "EDF": 1, "LLF": 2, "价值迭代": vi}
    td = {}
    for name in ("SARSA", "Q-learning"):
        policies[name], td[name] = train_td(batches["train"], batches["validation"], name, SEED, runs)

    scores = {}
    val = {}
    for name, policy in policies.items():
        totals, weeks = evaluate(batches["test"], policy)
        scores[name] = {"total": totals, "episodes": weeks}
        val[name], _ = evaluate(batches["validation"], policy)
        print(
            f"{name} holdout: completion={totals['completion_energy']:.4%}, "
            f"unmet={totals['shortfall']:.2f} kWh, peak={totals['peak']:.1f} kW",
            flush=True,
        )
    deployed = max(val, key=lambda name: val[name]["reward"])
    upper = sum(energy_upper_bound(week) for week in batches["test"])
    report = {
        "strategies": scores,
        "validation": val,
        "recommended": deployed,
        "td": td,
        "vi_residuals": residuals,
        "vi_state_actions": visited,
        "site_kw": SITE_KW,
        "port_kw": PORT_KW,
        "fast_kw": FAST_KW,
        "step_hours": STEP,
        "action_names": ACTIONS,
        "oracle_kwh": upper,
        "counts": {
            k: {"episodes": len(v), "sessions": sum(len(ep.sessions) for ep in v)} for k, v in batches.items()
        },
    }
    save_model("dispatch", policies)
    save_report("dispatch", report)


def train(stage="all", runs=350):
    sessions, raw = read_data(RAW_DATA)
    data = split(sessions)
    report = build_dataset_report(data, raw)
    save_report("dataset", report)
    with threadpool_limits(limits=1):
        if stage in ("all", "profiles"):
            profile_stage(data)
        if stage in ("all", "supervised"):
            supervised_stage(data)
        if stage in ("all", "rl"):
            rl_stage(data, runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=("all", "dataset", "profiles", "supervised", "rl"))
    parser.add_argument("--episodes", type=int, default=350)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    train(args.stage, args.episodes)


if __name__ == "__main__":
    main()
