# 团队协作与两周里程碑指南 (12/2 – 12/15)

## 1. Git 分支与提交规范

- 主分支：`main`（保持随时可运行，禁止直接 force push）
- 功能分支命名：`feat/<member>-<topic>`，例如：
  - `feat/a-factor-pipeline`
  - `feat/b-triple-barrier-backtest`
  - `feat/c-fastapi-endpoints`
  - `feat/d-echarts-dashboard`
- Commit Message 遵循 Conventional Commits：
  - `feat(factors): implement Amihud illiquidity and neutralization`
  - `feat(models): add purged walk-forward validation for meta-labeling`
  - `fix(backtest): align execution price to T+1 open`
  - `docs(api): update backtest response schema`

## 2. 并行开发契约（降低耦合）

1. **成员 A ↔ 成员 B 数据接口约定**：
   - `data/processed/market_panel.parquet`：包含 `date, symbol, open, high, low, close, volume, amount, vwap, market_cap, industry, is_tradable`
   - `data/processed/index_daily.parquet`：基准指数（如沪深 300）日频行情
   - `data/features/factors_neutral.parquet`：`date, symbol` + 20+ 中性化因子列 + `fwd_ret_5d`, `fwd_excess_ret_5d`
   - `data/features/macro_features.parquet`：`date` + `rolling_vol_20d, trend_slope_20d, amount_pct_60d, market_breadth`
2. **成员 B ↔ 成员 C 模型产物约定**：
   - 模型导出至 `artifacts/models/`（如 `regime_gmm.joblib`, `alpha_lgbm.joblib`, `meta_rf.joblib`）
   - 预计算面板与信号缓存至 `artifacts/reports/` 供 FastAPI 启动时预加载，保证参数化回测 1～2 秒内返回。
3. **成员 C ↔ 成员 D API 契约**：
   - 严格遵循 `docs/API_SPEC.md`。第 1 周由成员 C 提供符合 Schema 的 Mock 响应，成员 D 即可同步完成全部 4 个 ECharts 页面。

## 3. 两周检查点

- **12/4（Day 3）**：成员 A 完成行情 Parquet 缓存；成员 C 启动 Mock API；成员 D 完成基础布局与路由。
- **12/8（Day 7 / 第 1 周截止）**：成员 A 交付中性化因子库；成员 B 跑通三类模型闭环与无泄露回测；成员 D 完成 4 个页面图表组件。
- **12/12（Day 11）**：前后端对接真实模型与回测引擎完成全链路联调；成员 B 完成消融实验对比数据。
- **12/15（Day 14 / 结课提交）**：Docker 一键运行验证、录制 3～5 分钟演示视频、定稿答辩 PPT。
