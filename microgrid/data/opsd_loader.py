"""OPSD DK_1 真实小时级电力系统数据集加载、SHA-256 校验与时间切分统计（基础公共模块，已就绪）。"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from microgrid.config import (
    DATASET_LICENSE,
    DATASET_REGION,
    OPSD_SOURCE_URL,
    RAW_DATA,
    TEST_YEAR,
    TRAIN_END_YEAR,
    VAL_YEAR,
)


@dataclass
class GridDataset:
    """丹麦西部（DK_1）完整小时级电网实测数据。"""

    utc_timestamps: list[str]
    local_timestamps: list[str]
    dates: list[str]
    years: np.ndarray
    months: np.ndarray
    hours: np.ndarray
    weekdays: np.ndarray
    load_mw: np.ndarray
    load_forecast_mw: np.ndarray
    solar_mw: np.ndarray
    wind_mw: np.ndarray
    price_eur_mwh: np.ndarray
    net_load_mw: np.ndarray
    renewable_mw: np.ndarray
    renewable_ratio: np.ndarray
    sha256: str
    source_path: Path

    @property
    def n_hours(self) -> int:
        return len(self.local_timestamps)

    def summary(self) -> dict:
        def _split_info(mask: np.ndarray) -> dict:
            idxs = np.where(mask)[0]
            return {
                "start": self.local_timestamps[int(idxs[0])][:10],
                "end": self.local_timestamps[int(idxs[-1])][:10],
                "hours": len(idxs),
                "negative_price_hours": int(np.sum(self.price_eur_mwh[mask] < 0.0)),
                "mean_price_eur_mwh": round(float(np.mean(self.price_eur_mwh[mask])), 2),
                "mean_load_mw": round(float(np.mean(self.load_mw[mask])), 1),
                "renewable_share": round(float(np.mean(self.renewable_ratio[mask])), 4),
            }

        return {
            "source_url": OPSD_SOURCE_URL,
            "region": DATASET_REGION,
            "license": DATASET_LICENSE,
            "sha256": self.sha256,
            "total_hours": self.n_hours,
            "start_local": self.local_timestamps[0],
            "end_local": self.local_timestamps[-1],
            "negative_price_hours": int(np.sum(self.price_eur_mwh < 0.0)),
            "price_range_eur_mwh": [
                round(float(np.min(self.price_eur_mwh)), 2),
                round(float(np.max(self.price_eur_mwh)), 2),
            ],
            "splits": {
                "train": _split_info(self.years <= TRAIN_END_YEAR),
                "validation": _split_info(self.years == VAL_YEAR),
                "test": _split_info(self.years == TEST_YEAR),
            },
        }


def load_opsd_dk1(path: Path | None = None) -> GridDataset:
    """加载并解析 data/raw/opsd_dk1_hourly.csv。"""
    csv_path = path or RAW_DATA
    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到数据集文件 {csv_path}，请先运行 `python -m scripts.fetch_data` 下载。"
        )

    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    utc_ts: list[str] = []
    local_ts: list[str] = []
    dates: list[str] = []
    years: list[int] = []
    months: list[int] = []
    hours: list[int] = []
    weekdays: list[int] = []
    load_vals: list[float] = []
    load_fc_vals: list[float] = []
    solar_vals: list[float] = []
    wind_vals: list[float] = []
    price_vals: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lts = row["local_timestamp"]
            d_str = lts[:10]
            utc_ts.append(row["utc_timestamp"])
            local_ts.append(lts)
            dates.append(d_str)
            years.append(int(lts[:4]))
            months.append(int(lts[5:7]))
            hours.append(int(lts[11:13]))
            weekdays.append(datetime.strptime(d_str, "%Y-%m-%d").weekday())
            load_vals.append(float(row["load_mw"]))
            load_fc_vals.append(float(row["load_forecast_mw"]))
            solar_vals.append(float(row["solar_mw"]))
            wind_vals.append(float(row["wind_mw"]))
            price_vals.append(float(row["price_eur_mwh"]))

    load_arr = np.asarray(load_vals, dtype=float)
    load_fc_arr = np.asarray(load_fc_vals, dtype=float)
    solar_arr = np.asarray(solar_vals, dtype=float)
    wind_arr = np.asarray(wind_vals, dtype=float)
    price_arr = np.asarray(price_vals, dtype=float)
    ren_arr = solar_arr + wind_arr
    net_load_arr = load_arr - ren_arr
    ren_ratio_arr = ren_arr / np.maximum(load_arr, 1.0)

    return GridDataset(
        utc_timestamps=utc_ts,
        local_timestamps=local_ts,
        dates=dates,
        years=np.asarray(years, dtype=int),
        months=np.asarray(months, dtype=int),
        hours=np.asarray(hours, dtype=int),
        weekdays=np.asarray(weekdays, dtype=int),
        load_mw=load_arr,
        load_forecast_mw=load_fc_arr,
        solar_mw=solar_arr,
        wind_mw=wind_arr,
        price_eur_mwh=price_arr,
        net_load_mw=net_load_arr,
        renewable_mw=ren_arr,
        renewable_ratio=ren_ratio_arr,
        sha256=sha256,
        source_path=csv_path,
    )
