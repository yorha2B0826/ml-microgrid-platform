"""从 Open Power System Data (OPSD 2020-10-06) 官方下载并提取干净的丹麦西部 (DK_1) 小时级数据集。"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from pathlib import Path

from microgrid.config import DATA_DIR, EXPECTED_SHA256_PREFIX, OPSD_SOURCE_URL, RAW_DATA

SOURCE_COLS = [
    "utc_timestamp",
    "cet_cest_timestamp",
    "DK_1_load_actual_entsoe_transparency",
    "DK_1_load_forecast_entsoe_transparency",
    "DK_1_solar_generation_actual",
    "DK_1_wind_generation_actual",
    "DK_1_price_day_ahead",
]


def fetch_and_extract(raw_cache: Path | None = None, output_path: Path = RAW_DATA) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_file = raw_cache or (DATA_DIR / "raw" / "opsd_time_series_60min_singleindex.csv")
    if not cache_file.exists():
        print(f"Downloading official OPSD dataset from {OPSD_SOURCE_URL} ...")
        urllib.request.urlretrieve(OPSD_SOURCE_URL, cache_file)

    rows = []
    with cache_file.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if all(r.get(c, "") != "" for c in SOURCE_COLS):
                rows.append([
                    r["utc_timestamp"],
                    r["cet_cest_timestamp"],
                    float(r["DK_1_load_actual_entsoe_transparency"]),
                    float(r["DK_1_load_forecast_entsoe_transparency"]),
                    float(r["DK_1_solar_generation_actual"]),
                    float(r["DK_1_wind_generation_actual"]),
                    float(r["DK_1_price_day_ahead"]),
                ])

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "utc_timestamp",
            "local_timestamp",
            "load_mw",
            "load_forecast_mw",
            "solar_mw",
            "wind_mw",
            "price_eur_mwh",
        ])
        writer.writerows(rows)

    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    print(f"Extracted {len(rows)} complete hourly rows -> {output_path} (sha256={digest[:16]}...)")
    if not digest.startswith(EXPECTED_SHA256_PREFIX):
        print(f"Warning: digest prefix {digest[:16]} differs from reference {EXPECTED_SHA256_PREFIX}")
    return output_path


if __name__ == "__main__":
    fetch_and_extract()
