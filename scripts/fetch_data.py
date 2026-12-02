"""CLI entrypoint to fetch raw market bars and cache as Parquet (Member A)."""

from quant.config import DEFAULT_CONFIG


def main() -> None:
    print(
        f"[fetch_data] Universe={DEFAULT_CONFIG.universe} "
        f"Range={DEFAULT_CONFIG.start_date}..{DEFAULT_CONFIG.end_date}"
    )
    print("TODO (Member A): Wire quant.data.fetcher and quant.data.preprocess here.")


if __name__ == "__main__":
    main()
