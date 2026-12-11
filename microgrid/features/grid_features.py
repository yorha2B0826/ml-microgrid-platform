"""无监督日负荷形态特征与监督学习严格因果特征构造模块（公共特征骨架，已就绪）。

注意防泄漏原则：
1. 日负荷聚类特征仅使用当日纯连续物理负荷曲线比值，不引入星期/节假日标签；
2. 监督学习特征仅允许使用 t 及之前的历史实测值 + ENTSO-E 日前公布的负荷预测；
3. 成员 1 产出的日运行态标签向后平移一天（prev_day_regime）后再供成员 2 使用。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from microgrid.data.opsd_loader import GridDataset

DAILY_FEATURE_NAMES = [
    "day_night_ramp_ratio",
    "day_evening_diff_ratio",
    "daytime_load_share",
]

SUPERVISED_FEATURE_NAMES = [
    "target_hour",
    "hour_sin",
    "hour_cos",
    "target_weekday",
    "is_weekend",
    "month_sin",
    "month_cos",
    "prev_day_regime",
    "price_lag1",
    "price_lag2",
    "price_lag3",
    "price_lag24",
    "price_lag25",
    "price_lag168",
    "price_roll24_mean",
    "price_roll24_std",
    "price_roll168_q75",
    "price_dev_roll24",
    "price_diff_1h",
    "load_lag1",
    "load_forecast_target",
    "load_forecast_ramp",
    "wind_lag1",
    "wind_diff_1h",
    "wind_lag24",
    "solar_lag1",
    "solar_lag24",
    "net_load_lag1",
    "renewable_ratio_lag1",
]


@dataclass
class DailyProfileTable:
    day_keys: list[str]
    day_years: np.ndarray
    day_groups: dict[str, list[int]]
    features: np.ndarray


@dataclass
class SupervisedFeatureTable:
    X: np.ndarray
    y_price: np.ndarray
    y_net_load: np.ndarray
    y_high_price: np.ndarray
    target_indices: np.ndarray
    target_years: np.ndarray


@dataclass
class MultiHorizonFeatureTable:
    X: np.ndarray
    y_mean_6h: np.ndarray
    y_mean_24h: np.ndarray
    decision_indices: np.ndarray
    decision_years: np.ndarray


def build_daily_profiles(ds: GridDataset) -> DailyProfileTable:
    """按自然日聚合完整 24 小时数据，提取纯物理连续日负荷爬坡/峰谷比值特征。"""
    day_groups: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(ds.dates):
        day_groups[d].append(idx)

    day_keys = sorted(d for d, idxs in day_groups.items() if len(idxs) == 24)
    day_years = np.asarray([int(d[:4]) for d in day_keys], dtype=int)

    feats = []
    for d in day_keys:
        idxs = day_groups[d]
        l_d = ds.load_mw[idxs]
        lm = max(float(np.mean(l_d)), 1.0)
        feats.append([
            (float(np.mean(l_d[8:15])) - float(np.mean(l_d[1:6]))) / lm,
            (float(np.mean(l_d[8:15])) - float(np.mean(l_d[18:22]))) / lm,
            float(np.mean(l_d[8:16])) / lm,
        ])

    return DailyProfileTable(
        day_keys=day_keys,
        day_years=day_years,
        day_groups=dict(day_groups),
        features=np.asarray(feats, dtype=float),
    )


def build_supervised_features(
    ds: GridDataset,
    prev_day_regime: np.ndarray | None = None,
) -> SupervisedFeatureTable:
    """构造严格因果的 t -> t+1 监督学习特征矩阵。"""
    regime = prev_day_regime if prev_day_regime is not None else np.zeros(ds.n_hours, dtype=int)
    price = ds.price_eur_mwh
    load = ds.load_mw
    load_fc = ds.load_forecast_mw
    wind = ds.wind_mw
    solar = ds.solar_mw
    net_load = ds.net_load_mw
    ren_ratio = ds.renewable_ratio

    x_rows: list[list[float]] = []
    y_price: list[float] = []
    y_net_load: list[float] = []
    y_high: list[int] = []
    target_idx: list[int] = []

    for t in range(168, ds.n_hours - 1):
        p_win24 = price[t - 23 : t + 1]
        p_win168 = price[t - 167 : t + 1]
        p_q75 = float(np.percentile(p_win168, 75))
        p_m24 = float(np.mean(p_win24))
        p_s24 = float(np.std(p_win24))

        h_next = int(ds.hours[t + 1])
        wd_next = int(ds.weekdays[t + 1])
        m_next = int(ds.months[t + 1])
        ph = h_next * np.pi / 12.0
        mph = m_next * np.pi / 6.0

        x_rows.append([
            float(h_next),
            float(np.sin(ph)),
            float(np.cos(ph)),
            float(wd_next),
            float(wd_next >= 5),
            float(np.sin(mph)),
            float(np.cos(mph)),
            float(regime[t]),
            float(price[t]),
            float(price[t - 1]),
            float(price[t - 2]),
            float(price[t - 23]),
            float(price[t - 24]),
            float(price[t - 167]),
            p_m24,
            p_s24,
            p_q75,
            float(price[t] - p_m24),
            float(price[t] - price[t - 1]),
            float(load[t]),
            float(load_fc[t + 1]),
            float(load_fc[t + 1] - load[t]),
            float(wind[t]),
            float(wind[t] - wind[t - 1]),
            float(wind[t - 23]),
            float(solar[t]),
            float(solar[t - 23]),
            float(net_load[t]),
            float(ren_ratio[t]),
        ])
        y_price.append(float(price[t + 1]))
        y_net_load.append(float(net_load[t + 1]))
        y_high.append(int(price[t + 1] >= p_q75))
        target_idx.append(t + 1)

    idx_arr = np.asarray(target_idx, dtype=int)
    return SupervisedFeatureTable(
        X=np.asarray(x_rows, dtype=float),
        y_price=np.asarray(y_price, dtype=float),
        y_net_load=np.asarray(y_net_load, dtype=float),
        y_high_price=np.asarray(y_high, dtype=int),
        target_indices=idx_arr,
        target_years=ds.years[idx_arr],
    )


def build_multi_horizon_features(
    ds: GridDataset,
    prev_day_regime: np.ndarray | None = None,
) -> MultiHorizonFeatureTable:
    """构造决策时刻 t 的严格因果特征，供成员 2 预测未来 6h / 24h 平均电价并输出给成员 3。"""
    regime = prev_day_regime if prev_day_regime is not None else np.zeros(ds.n_hours, dtype=int)
    price = ds.price_eur_mwh
    load = ds.load_mw
    load_fc = ds.load_forecast_mw
    wind = ds.wind_mw
    solar = ds.solar_mw
    net_load = ds.net_load_mw
    ren_ratio = ds.renewable_ratio

    x_rows: list[list[float]] = []
    y_m6: list[float] = []
    y_m24: list[float] = []
    dec_idx: list[int] = []

    for t in range(168, ds.n_hours - 25):
        p_win24 = price[t - 23 : t + 1]
        p_win168 = price[t - 167 : t + 1]
        h = int(ds.hours[t])
        wd = int(ds.weekdays[t])
        mo = int(ds.months[t])
        ph = h * np.pi / 12.0
        mph = mo * np.pi / 6.0
        lfc6 = load_fc[t + 1 : t + 7]
        lfc24 = load_fc[t + 1 : t + 25]

        x_rows.append([
            float(h),
            float(np.sin(ph)),
            float(np.cos(ph)),
            float(wd),
            float(wd >= 5),
            float(np.sin(mph)),
            float(np.cos(mph)),
            float(regime[t]),
            float(price[t]),
            float(price[t - 1]),
            float(price[t - 2]),
            float(price[t - 23]),
            float(price[t - 24]),
            float(price[t - 167]),
            float(np.mean(p_win24)),
            float(np.std(p_win24)),
            float(np.percentile(p_win168, 25)),
            float(np.percentile(p_win168, 75)),
            float(price[t] - np.mean(p_win24)),
            float(price[t] - price[t - 1]),
            float(load[t]),
            float(load_fc[t + 1]),
            float(np.mean(lfc6)),
            float(np.mean(lfc24)),
            float(np.max(lfc24)),
            float(np.min(lfc24)),
            float(load[t] - np.mean(lfc24)),
            float(wind[t]),
            float(wind[t] - wind[t - 1]),
            float(wind[t - 23]),
            float(solar[t]),
            float(solar[t - 23]),
            float(net_load[t]),
            float(ren_ratio[t]),
        ])
        y_m6.append(float(np.mean(price[t + 1 : t + 7])))
        y_m24.append(float(np.mean(price[t + 1 : t + 25])))
        dec_idx.append(t)

    idx_arr = np.asarray(dec_idx, dtype=int)
    return MultiHorizonFeatureTable(
        X=np.asarray(x_rows, dtype=float),
        y_mean_6h=np.asarray(y_m6, dtype=float),
        y_mean_24h=np.asarray(y_m24, dtype=float),
        decision_indices=idx_arr,
        decision_years=ds.years[idx_arr],
    )
