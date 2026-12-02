# 团队协作与两周里程碑指南 (12/2 – 12/15)

## 1. 四人分工原则（三模型各一人 + 一人全栈）

- **成员 1**：数据底座 + 聚类模型（市场状态识别）
- **成员 2**：因子工程 + 回归模型（截面多因子 Alpha 预测）
- **成员 3**：分类模型（Triple-Barrier + Meta-Labeling）+ 向量化回测引擎 + SHAP 归因
- **成员 4**：全栈工程（FastAPI 后端 + SQLite + Vue 3 / ECharts 前端 + Docker 部署与演示视频）

## 2. Git 分支与提交规范

- 主分支：`main`（保持随时可运行，禁止直接 force push）
- 功能分支命名：`feat/m<1|2|3|4>-<topic>`，例如：
  - `feat/m1-regime-clustering`
  - `feat/m2-alpha-lgbm`
  - `feat/m3-meta-labeling-backtest`
  - `feat/m4-dashboard-echarts`
- Commit Message 遵循 Conventional Commits：
  - `feat(data): cache HS300 daily OHLCV and index bars to Parquet`
  - `feat(factors): add 20+ neutralized price-volume alpha factors`
  - `feat(models): add purged walk-forward meta-labeling classifier`
  - `feat(frontend): add ECharts regime K-line overlay`

## 3. 模块间数据与产物契约（实现真正并行开发）

### 3.1 成员 1 → 全体（基础行情 Parquet）
- `data/processed/market_panel.parquet`
  - 列：`date, symbol, name, industry, open, high, low, close, pre_close, volume, amount, turnover, vwap, market_cap, log_market_cap, daily_ret, next_open, next_vwap, is_tradable`
  - 说明：复权后日频面板，已对齐 $T+1$ 成交参考价 (`next_open`, `next_vwap`) 并标记停牌/涨跌停不可交易日 (`is_tradable`)。
- `data/processed/index_daily.parquet`
  - 列：`date, open, high, low, close, volume, amount, daily_ret`（沪深 300 指数 `sh.000300`）
- `data/features/macro_features.parquet`
  - 列：`date, rolling_vol_20d, rolling_vol_60d, trend_slope_20d, trend_slope_60d, amount_pct_60d, market_breadth, drawdown_60d, index_ret_20d`
- 聚类输出（供成员 3、4 读取）：`artifacts/reports/regime_daily.parquet`
  - 列：`date, regime_id, regime_label, position_cap, pca_x, pca_y`

### 3.2 成员 2 → 成员 3 & 4（中性化因子与 Alpha 得分）
- `data/features/factors_raw.parquet` & `data/features/factors_neutral.parquet`
  - 主键：`date, symbol`
  - 辅助列：`industry, log_market_cap, is_tradable, realized_vol_20d, fwd_ret_1d, fwd_ret_5d, fwd_excess_ret_5d, fwd_ret_10d`
  - 因子列（20+ 个中性化量价因子）：动量/反转、波动率/特质波动率、Amihud 非流动性、换手率异动、VWAP 偏离、量价相关性、日内振幅与影线结构等。
- 回归输出（供成员 3、4 读取）：`artifacts/reports/alpha_oof_scores.parquet`
  - 列：`date, symbol, alpha_score_ridge, alpha_score_elasticnet, alpha_score_lgbm, alpha_rank_pct`

### 3.3 成员 3 → 成员 4（Meta-Labeling、回测函数与 SHAP）
- 模型权重：`artifacts/models/{regime_*.joblib, alpha_*.joblib, meta_*.joblib}`
- 接口函数：封装 `run_vectorized_backtest(signals_df, benchmark_df, params)` 与 `diagnose_single_stock(symbol, trade_date)`，保证单次回测 < 1.5s。

### 3.4 成员 4（OpenAPI 契约）
- 严格遵循 `docs/API_SPEC.md`。第 1 周直接基于 `backend/routers/` 中内置的 Mock 响应完成全部 4 个 ECharts 页面，第 2 周无缝切换为真实推理与回测函数。

## 4. 两周检查点

- **12/3（Day 2）**：基础行情与 20+ 中性化因子 Parquet 落盘完成，成员 1/2/3 同步进入各自模型开发；成员 4 启动前端 4 页面骨架。
- **12/8（Day 7 / 第 1 周截止）**：成员 1 交付聚类状态表；成员 2 交付 Ridge + LightGBM 样本外 Alpha 得分与 IC 分析；成员 3 跑通三重障碍 + Meta-Labeling 与向量化回测；成员 4 完成 4 个 ECharts 页面（Mock 数据）。
- **12/12（Day 11）**：三类模型接入 FastAPI，前后端全链路联调通过；成员 3 完成消融实验（开关风控对比）。
- **12/15（Day 14 / 结课提交）**：Docker 一键运行验证、录制 3～5 分钟演示视频、定稿答辩 PPT。
