# OpenAPI 接口契约（成员 4 前后端与模型组对齐文档）

所有业务接口挂载在 `/api/v1` 前缀下，FastAPI 自动生成交互文档地址：`http://localhost:8000/docs`。

## 1. 健康检查
- `GET /api/v1/health`
- 返回服务状态、运行模式（`mock` / `live`）及已预加载的三类模型清单。

## 2. 无监督：市场状态看板（聚类 + PCA）
- `GET /api/v1/regime/overview`
- Query 参数：
  - `method`: `kmeans` | `hierarchical` | `dbscan` | `gmm`（默认 `kmeans`）
  - `start_date`: `YYYY-MM-DD`（可选）
  - `end_date`: `YYYY-MM-DD`（可选）
- 响应字段：
  - `metrics`: `{ silhouette_score, avg_persistence_days, noise_ratio, panic_state_return_var }`
  - `elbow_curve`: `[{ k, sse, silhouette }]`（SSE 肘部法则与轮廓系数随 K 变化）
  - `timeline`: `[{ date, open, high, low, close, volume, regime_id, regime_label, position_cap }]`
  - `scatter_2d`: `[{ date, x, y, regime_id, regime_label }]`（PCA 二维投影坐标）

## 3. 监督学习：多因子选股与信号评估页（回归 + 分类）
- `GET /api/v1/factors/analysis`
- Query 参数：
  - `model`: `lightgbm` | `gbdt` | `ridge` | `elasticnet`（默认 `lightgbm`）
  - `meta_model`: `rf` | `lr` | `svm`（默认 `rf`）
  - `horizon`: 预测周期天数（默认 `5`）
- 响应字段：
  - `summary`: `{ mean_ic, mean_rank_ic, icir, rank_icir, pr_auc, roc_auc, brier_score }`
  - `ic_series`: `[{ date, ic, rank_ic }]`
  - `quantile_nav`: `{ dates, q1, q2, q3, q4, q5, long_short }`
  - `feature_importance`: `[{ factor, importance }]`（树模型/线性系数重要性）
  - `permutation_importance`: `[{ factor, mean_drop, std_drop }]`（置换特征重要性，对应课程第 2 讲）
  - `calibration_curve`: `[{ prob_pred, prob_true, count }]`（分类概率校准曲线）

## 4. 强化学习：动态仓位决策与回测对比页（MDP + Q-Learning / SARSA）
- `POST /api/v1/backtest/run`
- Request Body：
  ```json
  {
    "alpha_model": "lightgbm",
    "regime_model": "kmeans",
    "meta_model": "rf",
    "rl_policy": "q_learning",
    "top_pct": 0.10,
    "prob_threshold": 0.50,
    "cost_bps": 15.0,
    "drawdown_penalty": 2.0,
    "enable_meta_labeling": true,
    "panic_position_cap": 0.40
  }
  ```
  - `rl_policy`: `q_learning` | `sarsa` | `rule` | `full_invest`
- 响应字段：
  - `run_id`: 回测任务 ID（持久化至 SQLite）
  - `created_at`: UTC 运行时间；`params`: 保存的完整请求参数
  - `rl_policy`: 实际使用的仓位策略；`mode`: `mock` 或 `live`（当前为 `mock`）
  - `elapsed_ms`: 接口执行耗时（目标 < 1500ms）
  - `metrics`: `{ annual_return, benchmark_return, excess_return, sharpe, sortino, max_drawdown, calmar, annual_turnover, avg_position }`
  - `curves`: `{ dates, strategy_nav, benchmark_nav, excess_nav, drawdown, position_ratio }`
  - `q_table_heatmap`: `[{ state_label, regime_id, signal_bin, dd_bin, best_action, q_values }]`（27×4 Q-Table 热力图数据）
  - `episode_rewards`: `[{ episode, reward }]`（RL 训练收敛曲线）

- `GET /api/v1/backtest/history`
  - 返回最近的回测参数与指标记录列表，按运行编号倒序；`limit` 默认 20，可取 1–100。
  - 列表不含曲线；`has_snapshot` 表示能否恢复，旧记录的 `mode` 为 `null`。
- `GET /api/v1/backtest/history/{run_id}`
  - 返回运行时保存的完整响应，包括曲线、Q-Table 与训练奖励，不重新运行。
  - 缺少快照的旧记录返回 `404 snapshot_unavailable`；不存在的编号返回 `404 run_not_found`。

## 5. 三模型联合诊断页（实时推理）
- `GET /api/v1/diagnose/{symbol}?trade_date=YYYY-MM-DD&rl_policy=q_learning`
- 响应字段：
  - `symbol`, `name`, `trade_date`
  - `regime`: `{ regime_id, regime_label, pca_x, pca_y }`（无监督输出）
  - `alpha`: `{ score, rank_pct, selected }`（监督回归输出）
  - `meta`: `{ win_prob, passed_filter }`（监督分类输出）
  - `rl_decision`: `{ policy, state_label, target_gross_position, suggested_stock_weight, q_values }`（强化学习查表输出）
  - `shap_waterfall`: `{ base_value, features: [{ name, value, shap_value }] }`
