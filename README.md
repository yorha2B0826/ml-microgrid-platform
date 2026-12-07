# 多因子量化投研与动态风控平台

面向真实买方量化投研流水线、严格对应《机器学习基础与实践》三大核心范式的端到端系统：将 **无监督学习（市场状态聚类与 PCA 降维）→ 监督学习（截面多因子选股回归与元标签分类）→ 强化学习（MDP + Q-Learning / SARSA 动态仓位与回撤控制）** 串联为完整闭环，并通过 FastAPI + Vue 3 + Apache ECharts 部署在线交互与实时推理演示平台。

## 1. 核心架构与三范式闭环

```text
沪深 300 成分股近 5 年日频行情 (35.8 万行本地 Parquet)
        │
        ├─▶ [1. 无监督学习 · 成员 1] PCA 降维 + K-Means / 层次聚类 / DBSCAN (可扩展 GMM)
        │       └─▶ 识别市场宏观状态 R_t ∈ {低波慢牛, 高波震荡, 恐慌下跌} + SSE 肘部/轮廓系数
        │
        ├─▶ [2. 监督学习 · 成员 2] 回归(Ridge / GBDT / LightGBM) + 分类(LR / SVM / RF)
        │       └─▶ 22 个中性化因子 → Walk-Forward 选出 Top 10% 组合与胜率置信度 S_t
        │           + 置换特征重要性 / 概率校准曲线 (Brier Score) / SHAP 单股归因
        │
        └─▶ [3. 强化学习 · 成员 3] 27 状态组合风控 MDP + Q-Learning vs. SARSA
                └─▶ 状态 s_t = (市场状态 R_t, 信号置信度 S_t, 当前回撤档位 D_t)
                    动作 w_t ∈ {0.0, 0.3, 0.7, 1.0} → 扣除双边费率与回撤惩罚 λ·ΔDD_t
                    样本内训练 Q-Table，冻结后在样本外做无泄露向量化回测与消融对比
                        │
                        ▼
        [4. 全栈工程与可视化部署 · 成员 4] FastAPI + SQLite + Vue 3 + ECharts (4 个交互页面)
```

完整设计细节见 [docs/PROJECT_DESIGN.md](docs/PROJECT_DESIGN.md)。

## 2. 仓库目录结构

```text
ml-quant-platform/
├── quant/                  # 核心量化研究与三范式模型包（成员 1、2、3）
│   ├── config.py           # 全局路径、股票池、交易成本、三重障碍与 RL 参数
│   ├── data/               # 沪深 300 行情拉取与 T+1 清洗对齐（成员 1）
│   ├── factors/            # 宏观状态特征（成员 1）、22 个中性化量价因子（成员 2）
│   ├── validation/         # Rolling Walk-Forward + Purging & Embargo 切分器（共用）
│   ├── models/
│   │   ├── regime.py       # 无监督：PCA + K-Means / 层次聚类 / DBSCAN / GMM（成员 1）
│   │   ├── alpha.py        # 监督回归：Ridge / ElasticNet / GBDT / LightGBM（成员 2）
│   │   ├── meta_labeling.py# 监督分类：Triple-Barrier + LR / SVM / RF（成员 2）
│   │   ├── explain.py      # 置换特征重要性 + SHAP 单股归因（成员 2）
│   │   └── rl_allocator.py # 强化学习：27 状态风控 MDP + Q-Learning / SARSA（成员 3）
│   └── backtest/           # 向量化回测引擎与专业绩效指标（成员 3）
├── backend/                # FastAPI 后端服务与 SQLite 回测历史存储（成员 4）
├── frontend/               # Vue 3 + TypeScript + Element Plus + ECharts（成员 4）
├── scripts/                # 数据抓取、因子构建、端到端训练 CLI 脚本
├── tests/                  # 单元测试（防数据泄露、中性化正交性、RL MDP 收敛）
├── data/                   # 本地 Parquet 数据目录（已 gitignore）
├── artifacts/              # 导出的模型权重 (.joblib) 与离线评估报告（已 gitignore）
└── docs/                   # 项目设计文档、OpenAPI 契约与团队协作指南
```

## 3. 快速开始

```bash
# 1. 安装依赖
cp .env.example .env
make setup-backend
make setup-frontend

# 2. 数据与因子落盘（沪深 300 近 5 年日频行情 + 22 个中性化因子）
uv run python scripts/fetch_data.py
uv run python scripts/build_factors.py

# 3. 运行单元测试与代码检查
make test
make lint

# 4. 启动前后端开发服务
make dev-backend    # http://localhost:8000 (Swagger: /docs)
make dev-frontend   # http://localhost:5173
```

### 独立运行无监督学习模块

从团队数据包取出 `data/features/macro_features.parquet`，放到仓库内的同名路径。在项目根目录使用 Python 3.12 和 uv 依次运行：

```bash
uv run --locked python -m scripts.train_regime
uv run --locked --with matplotlib python -m scripts.plot_regime
```

第一条命令将 PCA 和四种聚类模型保存到 `artifacts/models/`，将四份每日状态表及 `regime_metrics.json` 保存到 `artifacts/reports/`。成员 3 使用的默认 K-Means 表为 `artifacts/reports/regime_daily.parquet`。第二条命令按算法分别生成四张 PCA 散点图（`02_pca_<method>.png`），并生成四算法对照图、K-Means 选 K 图与指标比较图，保存在 `artifacts/reports/regime_figures/`。

### 独立运行监督学习模块

在仓库根目录使用 Python 3.12。团队数据包位于仓库的上一级目录时，可以直接使用里面的因子和行情：

```powershell
tar -xf ../data.zip data/features/factors_neutral.parquet data/features/factors_raw.parquet data/processed/market_panel.parquet
uv run --locked --with matplotlib python -m scripts.train_supervised
```

`--smoke` 跑一个验证折，输出至 `artifacts` 下的 `supervised_smoke` 子目录。正式运行可复用该折和其他已完成的折，`--fresh` 重新训练各折。

- `artifacts/reports/alpha_oof_scores.parquet` 提供逐日逐股的三种回归分数和三种分类概率。`alpha_rank_pct` 与 `alpha_selected` 对应 LightGBM，`meta_win_prob` 对应候选样本上训练和校准的随机森林。`supervised_daily_signals.parquet` 提供每日 Top 10% 候选的平均胜率和候选数量。
- `artifacts/reports/supervised_eval.json` 的顶层结果对应默认 LightGBM、随机森林和 5 日周期。`regression` 和 `classification` 分别按模型名索引，`folds` 保留日期、标签截至时间、训练耗时和验证期阈值。分类指标基于默认 Alpha 的样本外 Top 10% 候选，PR-AUC 采用 Average Precision。
- `artifacts/models/` 的模型文件取自最后一个验证折，可用于该折及后续日期的推理。历史分数使用逐折样本外产物。`supervised_diagnostic_example.json` 中的 SHAP 解释的是 LightGBM 预测分数，图表在 `artifacts/reports/supervised_figures/`。
- 五分组使用不重叠的 5 个交易日持有期，展示毛收益和 Q5−Q1 研究对照。三重障碍以 T+1 开盘入场，T+2 起检查退出，同日日内双触碰按止损优先。样本使用数据包提供的成分股名单快照。

### 独立运行强化学习与回测模块

在完成监督学习产物（`artifacts/reports/alpha_oof_scores.parquet`）导出后，运行：

```bash
uv run --locked --with matplotlib python -m scripts.train_rl
```

- 默认优先加载成员 1 的 `artifacts/reports/regime_daily.parquet`；若暂未生成，则基于 `data/features/macro_features.parquet` 构建严格按折因果拟合的临时 Proxy 状态并在报告中标注 `regime_source="proxy"`。
- 训练与测试共用日级严格因果结算（$T$ 日收盘盯市决策 → $T+1$ 日开盘按竞价可成交性撮合，不读取次日全日成交量或隔夜未来价），按季度（63 交易日）滚动 Walk-Forward 输出 5 策略消融（Q-Learning、SARSA、同频规则控仓、30% 恒仓基线、满仓）、预热启动开关对照与配对随机种子探索对照（$\epsilon=0$ vs $\epsilon=0.10$）。
- 导出产物位于 `artifacts/models/rl_{q_learning,sarsa}.joblib`、`artifacts/reports/rl_ablation_report.json` 及 `artifacts/reports/rl_figures/`。

## 4. 四人两周协作分工 (12/2 – 12/15)

| 成员 | 负责核心范式 | 负责目录 | 第 1 周目标 (12/2 – 12/8) | 第 2 周目标 (12/9 – 12/15) |
| :--- | :--- | :--- | :--- | :--- |
| **成员 1** | **数据底座 + 无监督学习**（聚类 + PCA） | `quant/data/`<br>`quant/factors/market_features.py`<br>`quant/models/regime.py` | 完成行情与宏观特征落盘，跑通 PCA + K-Means / 层次 / DBSCAN 并输出状态表 | 输出 SSE 肘部图、轮廓系数、状态持续期与 PCA 二维投影产物及 PPT 无监督部分 |
| **成员 2** | **因子工程 + 监督学习**（回归 + 分类 + 解释） | `quant/factors/alpha_factors.py`<br>`quant/factors/neutralize.py`<br>`quant/models/{alpha,meta_labeling,explain}.py` | 完成 22 个中性化因子、Walk-Forward 回归（Ridge/GBDT/LGBM）与 Triple-Barrier 分类（LR/SVM/RF） | 输出 IC/五分组净值、PR-AUC、Brier 校准曲线、置换特征重要性、SHAP 及 PPT 监督部分 |
| **成员 3** | **强化学习**（MDP + Q-Learning / SARSA）+ **回测引擎** | `quant/validation/`<br>`quant/models/rl_allocator.py`<br>`quant/backtest/` | 跑通 27 状态组合风控 MDP、Q-Learning vs SARSA 样本内训练与样本外无泄露向量化回测 | 封装实时参数化回测与 Q-Table 查表函数、完成四组消融对比实验及 PPT 强化学习部分 |
| **成员 4** | **全栈工程与可视化部署**（FastAPI + Vue 3 / ECharts） | `backend/`<br>`frontend/`<br>`docker-compose.yml` | 基于 Mock API 完成 4 个核心 ECharts 页面布局（含 Q-Table 热力图与校准曲线） | 对接真实模型与回测引擎、优化接口耗时 (<1.5s)、Docker 打包与演示视频录制 |

模块间 Parquet 契约与接口定义详见 [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) 和 [docs/API_SPEC.md](docs/API_SPEC.md)。
