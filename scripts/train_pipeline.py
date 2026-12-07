"""CLI entrypoint for leak-free 3-paradigm training & artifact export (Members 1, 2, 3)."""

import argparse

import pandas as pd

from quant.config import DEFAULT_CONFIG, FEATURES_DATA_DIR
from quant.models.regime import FEATURE_COLUMNS
from scripts import train_regime, train_rl, train_supervised


def _aligned_regime_train_days() -> int:
    """Compute Stage 1 training days so unsupervised OOF aligns with Stage 2 OOF start date."""
    macro = pd.read_parquet(FEATURES_DATA_DIR / "macro_features.parquet")
    complete = macro[FEATURE_COLUMNS].notna().all(axis=1)
    warmup_days = int(complete.idxmax())
    # Align to Stage 2 outer_splits first test date: train_window_days + embargo_days - warmup_days
    return max(60, DEFAULT_CONFIG.train_window_days + DEFAULT_CONFIG.embargo_days - warmup_days)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "regime", "supervised", "rl"],
        default="all",
        help="Run all 3 paradigms or an individual stage.",
    )
    args = parser.parse_args()

    if args.stage in ("all", "regime"):
        aligned_days = _aligned_regime_train_days()
        print(
            f"=== Stage 1: Unsupervised Market Regime (Member 1, train_days={aligned_days}) ===",
            flush=True,
        )
        train_regime.train_regime(aligned_days)

    if args.stage in ("all", "supervised"):
        print("=== Stage 2: Supervised Alpha & Meta-Labeling (Member 2) ===", flush=True)
        train_supervised.main()

    if args.stage in ("all", "rl"):
        print("=== Stage 3: Reinforcement Learning & Ablation (Member 3) ===", flush=True)
        train_rl.main()


if __name__ == "__main__":
    main()
