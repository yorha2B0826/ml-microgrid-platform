"""CLI entrypoint for leak-free 3-paradigm training & artifact export (Members 1, 2, 3)."""


def main() -> None:
    print(
        "TODO: Run 3-paradigm pipeline:\n"
        "  1. Unsupervised (Member 1): PCA + K-Means/Hierarchical/DBSCAN -> regime_daily.parquet\n"
        "  2. Supervised   (Member 2): Walk-Forward Ridge/GBDT/LGBM + Meta -> alpha_oof_scores\n"
        "  3. RL           (Member 3): 27-state Drawdown MDP Q-Learning & SARSA -> rl_*.joblib"
    )


if __name__ == "__main__":
    main()
