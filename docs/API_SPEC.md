# OpenAPI 接口契约（成员 C & 成员 D 对齐文档）

所有业务接口均挂载在 `/api/v1` 前缀下，FastAPI 自动生成交互文档地址：`http://localhost:8000/docs`。

## 1. 健康检查
- `GET /api/v1/health`
- 返回服务状态、已加载模型清单、数据覆盖日期范围。

## 2. 市场状态看板（聚类）
- `GET /api/v1/regime/overview`
- Query 参数：
  - `method`: `gmm` | `kmeans` | `hierarchical`（默认 `gmm`）
  - `start_date`: `YYYY-MM-DD`（可选）
  - `end_date`: `YYYY-MM-DD`（可选）
- 响应字段：
  - `metrics`: `{ silhouette_score, avg_persistence_days, regime_return_variance }`
  - `timeline`: `[{ date, open, high, low, close, volume, regime_id, regime_label, position_cap }]`
  - `scatter_2d`: `[{ date, x, y, regime_id, regime_label }]`（PCA / t-SNE 降维散点）

## 3. 多因子投研页（回归）
- `GET /api/v1/factors/analysis`
- Query 参数：
  - `model`: `lightgbm` | `ridge` | `elasticnet`（默认 `lightgbm`）
  - `horizon`: 预测周期天数（默认 `5`）
- 响应字段：
  - `summary`: `{ mean_ic, mean_rank_ic, icir, rank_icir }`
  - `ic_series`: `[{ date, ic, rank_ic }]`
  - `quantile_nav`: `{ dates: [...], q1: [...], q2: [...], q3: [...], q4: [...], q5: [...], long_short: [...] }`
  - `feature_importance`: `[{ factor, importance }]`

## 4. 策略回测与风控对比页（分类 + 闭环）
- `POST /api/v1/backtest/run`
- Request Body：
  ```json
  {
    "alpha_model": "lightgbm",
    "regime_model": "gmm",
    "meta_model": "rf",
    "top_pct": 0.10,
    "take_profit_k": 2.0,
    "stop_loss_k": 1.5,
    "max_holding_days": 10,
    "prob_threshold": 0.55,
    "cost_bps": 15.0,
    "enable_regime_control": true,
    "enable_meta_labeling": true,
    "panic_position_cap": 0.40
  }
  ```
- 响应字段：
  - `run_id`: 回测任务 ID（持久化至 SQLite）
  - `elapsed_ms`: 接口执行耗时（目标 < 1500ms）
  - `metrics`: `{ annual_return, benchmark_return, excess_return, sharpe, sortino, max_drawdown, calmar, annual_turnover, pr_auc, brier_score }`
  - `curves`: `{ dates, strategy_nav, benchmark_nav, excess_nav, drawdown, position_ratio }`

- `GET /api/v1/backtest/history`
  - 返回最近的回测参数与指标记录列表，支持前端做消融实验对比。

## 5. 单股信号诊断页（实时推理 + SHAP）
- `GET /api/v1/diagnose/{symbol}?trade_date=YYYY-MM-DD`
- 响应字段：
  - `symbol`, `name`, `trade_date`
  - `regime`: `{ regime_id, regime_label, position_cap }`
  - `alpha`: `{ score, rank_pct, selected }`
  - `meta`: `{ win_prob, passed_filter, suggested_weight }`
  - `shap_waterfall`: `{ base_value, features: [{ name, value, shap_value }] }`
