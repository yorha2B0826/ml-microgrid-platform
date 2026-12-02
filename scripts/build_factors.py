"""CLI entrypoint to compute macro features and 22 neutralized alpha factors (Member 1 & 2)."""

import time

import pandas as pd

from quant.config import FEATURES_DATA_DIR, PROCESSED_DATA_DIR
from quant.factors.alpha_factors import ALPHA_FACTOR_COLS, compute_alpha_factors
from quant.factors.market_features import compute_macro_features
from quant.factors.neutralize import neutralize_cross_section


def main() -> None:
    t0 = time.time()
    panel_path = PROCESSED_DATA_DIR / "market_panel.parquet"
    idx_path = PROCESSED_DATA_DIR / "index_daily.parquet"
    if not panel_path.exists() or not idx_path.exists():
        raise FileNotFoundError(
            "Processed market Parquet files not found. "
            "Run `uv run python scripts/fetch_data.py` first."
        )

    panel_df = pd.read_parquet(panel_path)
    idx_df = pd.read_parquet(idx_path)
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[build_factors] Step 1/3: Computing macro market features for Regime Clustering...")
    macro_df = compute_macro_features(idx_df, panel_df)
    macro_path = FEATURES_DATA_DIR / "macro_features.parquet"
    macro_df.to_parquet(macro_path, index=False)
    print(f"  -> Saved {macro_path} ({len(macro_df):,} rows, {len(macro_df.columns)} cols)")

    print(
        f"[build_factors] Step 2/3: Computing {len(ALPHA_FACTOR_COLS)} "
        "raw price-volume alpha factors..."
    )
    raw_factors_df = compute_alpha_factors(panel_df, idx_df)
    raw_factors_path = FEATURES_DATA_DIR / "factors_raw.parquet"
    raw_factors_df.to_parquet(raw_factors_path, index=False)
    print(
        f"  -> Saved {raw_factors_path} ({len(raw_factors_df):,} rows, "
        f"{len(ALPHA_FACTOR_COLS)} factors)"
    )

    print(
        "[build_factors] Step 3/3: Running daily cross-sectional MAD -> Z-Score -> "
        "Industry/Size OLS neutralization..."
    )
    neutral_df = neutralize_cross_section(raw_factors_df, ALPHA_FACTOR_COLS)
    neutral_path = FEATURES_DATA_DIR / "factors_neutral.parquet"
    neutral_df.to_parquet(neutral_path, index=False)

    # Quick data-quality sanity check on mature period (after 60-day warmup)
    mature_dates = sorted(neutral_df["date"].unique())[65:-10]
    mature = neutral_df[neutral_df["date"].isin(mature_dates)]
    avg_non_null = mature[ALPHA_FACTOR_COLS].notna().mean().mean() * 100.0
    print(
        f"  -> Saved {neutral_path} ({len(neutral_df):,} rows)\n"
        f"[build_factors] Done in {time.time() - t0:.1f}s! "
        f"Mature-period factor coverage: {avg_non_null:.2f}%"
    )


if __name__ == "__main__":
    main()
