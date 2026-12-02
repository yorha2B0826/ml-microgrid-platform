"""CLI entrypoint to fetch CSI 300 market bars & index and persist Parquet files (Member 1)."""

import argparse
import time

import pandas as pd

from quant.config import DEFAULT_CONFIG, PROCESSED_DATA_DIR, RAW_DATA_DIR
from quant.data.fetcher import fetch_daily_bars, fetch_hs300_constituents_and_index
from quant.data.preprocess import clean_market_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch HS300 market data and build Parquet panel.")
    parser.add_argument("--start-date", default=DEFAULT_CONFIG.start_date)
    parser.add_argument("--end-date", default=DEFAULT_CONFIG.end_date)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Re-download even if cache exists.")
    args = parser.parse_args()

    t0 = time.time()
    print(
        "[fetch_data] Step 1/3: Fetching HS300 constituents & index "
        f"({args.start_date}..{args.end_date})..."
    )
    cons_df, idx_df = fetch_hs300_constituents_and_index(
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=RAW_DATA_DIR,
        force=args.force,
    )
    print(
        f"[fetch_data] Constituents={len(cons_df)}, "
        f"Industries={cons_df['industry'].nunique()}, "
        f"Index days={len(idx_df)} ({idx_df['date'].min().date()}..{idx_df['date'].max().date()})"
    )

    print("[fetch_data] Step 2/3: Downloading constituent daily OHLCV bars...")
    raw_stocks_path = fetch_daily_bars(
        constituents_df=cons_df,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=RAW_DATA_DIR,
        max_workers=args.workers,
        force=args.force,
    )

    print("[fetch_data] Step 3/3: Cleaning market panel & aligning T+1 execution prices...")
    raw_df = pd.read_parquet(raw_stocks_path)
    panel_df = clean_market_panel(raw_df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel_path = PROCESSED_DATA_DIR / "market_panel.parquet"
    idx_out_path = PROCESSED_DATA_DIR / "index_daily.parquet"

    idx_clean = idx_df.copy()
    idx_clean["daily_ret"] = idx_clean["close"].pct_change()
    idx_clean.to_parquet(idx_out_path, index=False)
    panel_df.to_parquet(panel_path, index=False)

    print(
        f"[fetch_data] Done in {time.time() - t0:.1f}s!\n"
        f"  -> {panel_path} ({len(panel_df):,} rows, {panel_df['symbol'].nunique()} symbols, "
        f"{panel_df['date'].nunique()} trading days)\n"
        f"  -> {idx_out_path} ({len(idx_clean):,} rows)"
    )


if __name__ == "__main__":
    main()
