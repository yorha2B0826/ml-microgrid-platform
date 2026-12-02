# 团队协作与两周里程碑指南 (12/2 – 12/15)

## 1. 四人分工原则（三大机器学习范式各一人 + 一人全栈）

- **成员 1**：数据底座 + **无监督学习**（PCA 降维 + K-Means / 层次聚类 / DBSCAN 市场状态识别）
- **成员 2**：22 个中性化因子 + **监督学习**（Ridge/GBDT/LightGBM 回归选股 + LR/SVM/RF 胜率分类 + 置换特征重要性/校准曲线/SHAP）
- **成员 3**：**强化学习**（27 状态组合风控 MDP + Q-Learning / SARSA 动态仓位决策）+ 向量化回测引擎 + 四组消融实验
- **成员 4**：**全栈工程**（FastAPI 后端 + SQLite + Vue 3 / ECharts 4 页面 + Docker 部署与演示视频）

## 2. Git 分支与提交规范

- 主分支：`main`（保持随时可运行，禁止直接 force push）
- 功能分支命名：`feat/m<1|2|3|4>-<topic>`，例如：
  - `feat/m1-unsupervised-regime`
  - `feat/m2-supervised-alpha-meta`
  - `feat/m3-rl-allocator-backtest`
  - `feat/m4-fullstack-dashboard`
- Commit Message 遵循 Conventional Commits：
  - `feat(regime): add PCA + K-Means/Hierarchical/DBSCAN market regime detection`
  - `feat(supervised): add Ridge/GBDT/LGBM walk-forward regression and calibration`
  - `feat(rl): implement 27-state drawdown MDP with Q-Learning and SARSA`
  - `feat(frontend): add Q-Table strategy heatmap and calibration ECharts views`

## 3. 模块间数据与产物契约（实现真正并行开发）

### 3.1 成员 1 → 全体（已落盘基础行情 + 无监督产物）
- **已落盘**：
  - `data/processed/market_panel.parquet`（358,276 行 × 27 列，含 $T+1$ 开盘价与可交易标记）
  - `data/processed/index_daily.parquet`（1,213 行沪深 300 指数）
  - `data/features/macro_features.parquet`（1,213 行 × 17 列宏观状态特征）
- **待成员 1 产出**：
  - `artifacts/models/regime_kmeans.joblib`（及 `pca.joblib`, `regime_hierarchical.joblib`, `regime_dbscan.joblib`）
  - `artifacts/reports/regime_daily.parquet`：`date, regime_id, regime_label, position_cap, pca_x, pca_y`
  - `artifacts/reports/regime_metrics.json`：SSE 肘部曲线、Silhouette 轮廓系数、状态持续期统计

### 3.2 成员 2 → 成员 3 & 4（已落盘因子 + 监督学习产物）
- **已落盘**：
  - `data/features/factors_raw.parquet` & `data/features/factors_neutral.parquet`（358,276 行 × 37 列，22 个中性化因子 + 标签 + `raw_vol_20d`）
- **待成员 2 产出**：
  - `artifacts/models/{alpha_lgbm.joblib, alpha_gbdt.joblib, alpha_ridge.joblib, meta_rf.joblib}`
  - `artifacts/reports/alpha_oof_scores.parquet`：`date, symbol, alpha_score_ridge, alpha_score_gbdt, alpha_score_lgbm, alpha_rank_pct, meta_win_prob`
  - `artifacts/reports/supervised_eval.json`：IC 时序、五分组净值、PR-AUC、Brier Score、校准曲线与置换特征重要性

### 3.3 成员 3 → 成员 4（强化学习与回测产物）
- `artifacts/models/{rl_q_learning.joblib, rl_sarsa.joblib}`（冻结的 27×4 Q-Table 及训练收敛曲线）
- 封装好的实时函数：`run_vectorized_backtest(...)`（支持切换 `q_learning` / `sarsa` / `rule` / `full_invest` 与实时调参，目标 < 1.5s）

### 3.4 成员 4（OpenAPI 契约）
- 严格遵循 `docs/API_SPEC.md`，第 1 周直接用 `backend/routers/` 中的 Mock 接口完成 4 个 ECharts 页面，第 2 周无缝接入真实产物。

## 4. 两周检查点

- **12/2（已完成）**：沪深 300 近 5 年行情（35.8 万行）与 22 个中性化因子 Parquet 全部落盘并校验通过。
- **12/6（Day 5）**：成员 1 交付 `regime_daily.parquet`；成员 2 交付基准 Ridge + GBDT `alpha_oof_scores.parquet`；成员 4 完成前端 4 页面骨架与基础 ECharts。
- **12/9（Day 8）**：成员 2 补齐 LightGBM + Meta-Labeling 校准曲线与 SHAP；成员 3 跑通 Q-Learning vs SARSA 动态控仓与向量化回测消融实验。
- **12/12（Day 11）**：三类模型接入 FastAPI 完成全链路联调与 Docker 验证。
- **12/15（Day 14 / 结课提交）**：完成 3～5 分钟演示视频录制、答辩 PPT 定稿与线上检查演练。
