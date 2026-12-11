# 前后端与模型工件接口契约（API_SPEC）

所有后端接口统一挂载于 `/api` 前缀下，当 `artifacts/reports/*.json` 尚未生成时，后端自动返回同结构的 Mock 占位数据（带 `"is_mock": true` 标记）。

## 1. `GET /api/health`
返回服务健康状态及三大范式模型就绪情况：
```json
{
  "status": "ok",
  "dataset_region": "DK_1 (Denmark West / Nord Pool)",
  "models_ready": { "profiles": false, "prediction": false, "dispatch": false }
}
```

## 2. `GET /api/dataset`
始终返回 `data/raw/opsd_dk1_hourly.csv` 的真实统计：
- `source_url`, `region`, `license`, `sha256`, `total_hours`, `start_local`, `end_local`, `negative_price_hours`, `price_range_eur_mwh`
- `splits`: `{ train, validation, test }`，每项含 `start`, `end`, `hours`, `negative_price_hours`, `mean_price_eur_mwh`, `mean_load_mw`, `renewable_share`

## 3. `GET /api/profiles`（成员 1 产出 `artifacts/reports/profiles.json`）
- `pca`: `{ explained_variance_ratio: number[], total_explained_variance: number }`
- `kmeans`: `{ selected_k, sweep, val: { silhouette, davies_bouldin, calinski_harabasz }, test: { ... } }`
- `dbscan`: `{ selected_eps, selected_min_samples, val: { silhouette, coverage, n_clusters }, test: { ..., noise_days } }`
- `cluster_profiles_test`: 各簇测试集业务画像数组
- `scatter_test`: 测试集 272 个完整日的 PCA 二维散点数组

## 4. `GET /api/prediction`（成员 2 产出 `artifacts/reports/prediction.json`）
- `high_price_classification`: `{ selected_model, selected_threshold, models: [{ model, val_auc, val_ap, val_f1, test_auc, test_ap, test_f1, test_brier }] }`
- `price_regression`: `{ selected_model, models: [{ model, val_mae_eur_mwh, val_r2, test_mae_eur_mwh, test_rmse_eur_mwh, test_r2 }] }`
- `net_load_regression`: `{ selected_model, models: [{ model, val_mae_mw, val_r2, test_mae_mw, test_rmse_mw, test_r2 }] }`
- `sample_week_price_forecast`: 测试集典型一周真实电价与预测电价序列

## 5. `GET /api/dispatch`（成员 3 产出 `artifacts/reports/dispatch.json`）
- `recommended_algorithm`: 推荐强化学习策略名称
- `recommended_gain_vs_fixed_tou_pct`, `recommended_gain_vs_threshold_pct`
- `lp_oracle_upper_bound`: `{ val_net_profit_eur, test_net_profit_eur }`
- `strategies`: 规则基线与三种 RL 算法在 `val` 与 `test` 上的收益、上限捕获率、等效循环数及单循环收益
- `sample_week_trajectory`: 测试集典型高价差周 168h 电价、SOC 与充放电动作轨迹

## 6. `POST /api/dispatch/simulate`
实时单小时储能调度决策接口：
- 请求体：`{ soc_mwh, hour, price_now_eur_mwh, roll_mean_24h_eur_mwh, pred_mean_6h_eur_mwh, pred_mean_24h_eur_mwh, algorithm? }`
- 响应体：`{ is_mock, algorithm, state_id, action_id, action_name, power_mw }`
