"""Market data fetchers (Baostock + AkShare) with local Parquet caching.

Owner: Member 1 (数据底座 + 聚类)

Data sourcing strategy:
1. Constituents & official CSRC industry classification: Baostock (`query_hs300_stocks`,
   `query_stock_industry`), cached to `data/raw/hs300_constituents.parquet`.
2. Benchmark index (`sh.000300` CSI 300): Baostock daily bars, cached to
   `data/raw/index_hs300_raw.parquet`.
3. Constituent stock daily bars (5 years, ~360k rows): AkShare EastMoney (`stock_zh_a_hist_em`)
   fetching both back-adjusted (`hfq`, strictly positive & return-invariant) and raw close
   (for exact VWAP scaling), with automatic fallback to Tencent (`stock_zh_a_hist_tx`) on
   transient errors, cached to `data/raw/stocks_raw.parquet`.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import baostock as bs
import pandas as pd

from quant.config import DEFAULT_CONFIG, RAW_DATA_DIR


def _bs_result_to_df(rs) -> pd.DataFrame:
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def _normalize_industry(raw_ind: str) -> str:
    """Group CSRC industry strings cleanly (e.g. 'C15酒、饮料...' -> 'C15酒、饮料...')."""
    if not raw_ind or not isinstance(raw_ind, str):
        return "Unknown"
    cleaned = raw_ind.strip()
    return cleaned if cleaned else "Unknown"


def fetch_hs300_constituents_and_index(
    start_date: str = DEFAULT_CONFIG.start_date,
    end_date: str = DEFAULT_CONFIG.end_date,
    output_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch CSI 300 constituents + industry mapping and CSI 300 index daily bars via Baostock."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cons_path = output_dir / "hs300_constituents.parquet"
    idx_path = output_dir / "index_hs300_raw.parquet"

    if not force and cons_path.exists() and idx_path.exists():
        return pd.read_parquet(cons_path), pd.read_parquet(idx_path)

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {lg.error_msg}")

    try:
        rs_cons = bs.query_hs300_stocks()
        cons_df = _bs_result_to_df(rs_cons)
        cons_df = cons_df.rename(columns={"code": "symbol", "code_name": "name"})
        cons_df = cons_df[["symbol", "name"]].drop_duplicates(subset=["symbol"])

        rs_ind = bs.query_stock_industry()
        ind_df = _bs_result_to_df(rs_ind)
        ind_df = ind_df.rename(columns={"code": "symbol"})
        ind_df = ind_df[["symbol", "industry"]].drop_duplicates(subset=["symbol"])
        ind_df["industry"] = ind_df["industry"].map(_normalize_industry)

        cons_df = cons_df.merge(ind_df, on="symbol", how="left")
        cons_df["industry"] = cons_df["industry"].fillna("Unknown")

        # Collapse rare industries (< 3 stocks in HS300) into broad CSRC sector letter
        # so cross-sectional OLS neutralization remains well-conditioned.
        ind_counts = cons_df["industry"].value_counts()
        rare_inds = set(ind_counts[ind_counts < 3].index)
        cons_df["industry_detail"] = cons_df["industry"]
        cons_df["industry"] = cons_df["industry"].apply(
            lambda x: f"Sector_{x[0]}" if (x in rare_inds and x != "Unknown") else x
        )

        rs_idx = bs.query_history_k_data_plus(
            "sh.000300",
            "date,open,high,low,close,volume,amount",
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="3",
        )
        idx_df = _bs_result_to_df(rs_idx)
        idx_df["date"] = pd.to_datetime(idx_df["date"])
        for col in ("open", "high", "low", "close", "volume", "amount"):
            idx_df[col] = pd.to_numeric(idx_df[col], errors="coerce")
        idx_df = idx_df.sort_values("date").reset_index(drop=True)
    finally:
        bs.logout()

    cons_df.to_parquet(cons_path, index=False)
    idx_df.to_parquet(idx_path, index=False)
    return cons_df, idx_df


def _fetch_single_stock_em(
    symbol: str,
    name: str,
    industry: str,
    start_yyyymmdd: str,
    end_yyyymmdd: str,
) -> pd.DataFrame:
    """Fetch back-adjusted OHLCV + raw close for one stock via EastMoney, fallback to Tencent."""
    plain_code = symbol.split(".")[-1]
    tx_code = symbol.replace(".", "")

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            df_hfq = ak.stock_zh_a_hist_em(
                symbol=plain_code,
                period="daily",
                start_date=start_yyyymmdd,
                end_date=end_yyyymmdd,
                adjust="hfq",
            )
            df_raw = ak.stock_zh_a_hist_em(
                symbol=plain_code,
                period="daily",
                start_date=start_yyyymmdd,
                end_date=end_yyyymmdd,
                adjust="",
            )
            if df_hfq is None or df_hfq.empty:
                raise ValueError("Empty EastMoney hfq response")

            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(df_hfq["日期"]),
                    "symbol": symbol,
                    "name": name,
                    "industry": industry,
                    "open": pd.to_numeric(df_hfq["开盘"], errors="coerce"),
                    "high": pd.to_numeric(df_hfq["最高"], errors="coerce"),
                    "low": pd.to_numeric(df_hfq["最低"], errors="coerce"),
                    "close": pd.to_numeric(df_hfq["收盘"], errors="coerce"),
                    # EastMoney volume is in lots (100 shares); convert to shares
                    "volume": pd.to_numeric(df_hfq["成交量"], errors="coerce") * 100.0,
                    "amount": pd.to_numeric(df_hfq["成交额"], errors="coerce"),
                    "turnover": pd.to_numeric(df_hfq["换手率"], errors="coerce"),
                }
            )
            if df_raw is not None and not df_raw.empty:
                raw_map = pd.DataFrame(
                    {
                        "date": pd.to_datetime(df_raw["日期"]),
                        "raw_close": pd.to_numeric(df_raw["收盘"], errors="coerce"),
                    }
                )
                df = df.merge(raw_map, on="date", how="left")
            else:
                df["raw_close"] = pd.NA

            df["pre_close"] = df["close"].shift(1)
            df["tradestatus"] = (df["volume"] > 0).astype(int)
            df["is_st"] = int("ST" in name.upper())
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))

    # Fallback: Tencent endpoint
    try:
        df_hfq = ak.stock_zh_a_hist_tx(
            symbol=tx_code,
            start_date=start_yyyymmdd,
            end_date=end_yyyymmdd,
            adjust="hfq",
        )
        df_raw = ak.stock_zh_a_hist_tx(
            symbol=tx_code,
            start_date=start_yyyymmdd,
            end_date=end_yyyymmdd,
            adjust="",
        )
        if df_hfq is None or df_hfq.empty:
            raise ValueError("Empty Tencent hfq response")

        df = pd.DataFrame(
            {
                "date": pd.to_datetime(df_hfq["date"]),
                "symbol": symbol,
                "name": name,
                "industry": industry,
                "open": pd.to_numeric(df_hfq["open"], errors="coerce"),
                "high": pd.to_numeric(df_hfq["high"], errors="coerce"),
                "low": pd.to_numeric(df_hfq["low"], errors="coerce"),
                "close": pd.to_numeric(df_hfq["close"], errors="coerce"),
                "volume": pd.to_numeric(df_hfq["volume"], errors="coerce"),
                "amount": pd.to_numeric(df_hfq["amount"], errors="coerce"),
                # Tencent turnover is ratio (0.0032 = 0.32%); convert to percentage
                "turnover": pd.to_numeric(df_hfq["turnover"], errors="coerce") * 100.0,
            }
        )
        if df_raw is not None and not df_raw.empty:
            raw_map = pd.DataFrame(
                {
                    "date": pd.to_datetime(df_raw["date"]),
                    "raw_close": pd.to_numeric(df_raw["close"], errors="coerce"),
                }
            )
            df = df.merge(raw_map, on="date", how="left")
        else:
            df["raw_close"] = pd.NA

        df["pre_close"] = df["close"].shift(1)
        df["tradestatus"] = (df["volume"] > 0).astype(int)
        df["is_st"] = int("ST" in name.upper())
        return df
    except Exception as tx_exc:
        raise RuntimeError(f"Failed {symbol}: EM={last_err}; TX={tx_exc}") from tx_exc


def fetch_daily_bars(
    constituents_df: pd.DataFrame,
    start_date: str = DEFAULT_CONFIG.start_date,
    end_date: str = DEFAULT_CONFIG.end_date,
    output_dir: Path = RAW_DATA_DIR,
    max_workers: int = 6,
    force: bool = False,
) -> Path:
    """Download daily OHLCV bars for all constituents and save to `data/raw/stocks_raw.parquet`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "stocks_raw.parquet"
    if not force and out_path.exists():
        print(f"[fetch_daily_bars] Using existing cache: {out_path}")
        return out_path

    start_yyyymmdd = start_date.replace("-", "")
    end_yyyymmdd = end_date.replace("-", "")

    tasks = list(
        constituents_df[["symbol", "name", "industry"]].itertuples(index=False, name=None)
    )
    total = len(tasks)
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _fetch_single_stock_em, sym, name, ind, start_yyyymmdd, end_yyyymmdd
            ): sym
            for sym, name, ind in tasks
        }
        completed = 0
        for fut in as_completed(future_map):
            sym = future_map[fut]
            completed += 1
            try:
                frames.append(fut.result())
            except Exception as exc:
                failed.append(f"{sym}: {exc}")
            if completed % 50 == 0 or completed == total:
                elapsed = time.time() - t0
                print(
                    f"[fetch_daily_bars] {completed}/{total} done "
                    f"(ok={len(frames)}, failed={len(failed)}, elapsed={elapsed:.1f}s)"
                )

    if not frames:
        raise RuntimeError("No stock data fetched successfully.")

    all_df = pd.concat(frames, axis=0, ignore_index=True)
    all_df = all_df.sort_values(["date", "symbol"]).reset_index(drop=True)
    all_df.to_parquet(out_path, index=False)

    if failed:
        print(f"[fetch_daily_bars] Warning: {len(failed)} symbols failed. First 3: {failed[:3]}")
    print(f"[fetch_daily_bars] Saved {len(all_df):,} rows to {out_path}")
    return out_path
