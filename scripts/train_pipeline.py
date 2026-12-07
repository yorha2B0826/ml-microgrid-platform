"""CLI entrypoint for leak-free 3-paradigm training & artifact export (Members 1, 2, 3)."""

import argparse

from scripts import train_rl, train_supervised


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "supervised", "rl"],
        default="all",
        help="Run available pipeline stages (unsupervised stage will run once Member 1 merges).",
    )
    args = parser.parse_args()

    if args.stage in ("all", "supervised"):
        print("=== Stage 2: Supervised Learning (Member 2) ===", flush=True)
        train_supervised.main()

    if args.stage in ("all", "rl"):
        print("=== Stage 3: Reinforcement Learning & Ablation (Member 3) ===", flush=True)
        train_rl.main()


if __name__ == "__main__":
    main()
