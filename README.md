# Regime-Aware 多因子量化投研与强化学习动态风控平台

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
regime-quant-platform/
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

## 4. 四人两周协作分工 (12/2 – 12/15)

| 成员 | 负责核心范式 | 负责目录 | 第 1 周目标 (12/2 – 12/8) | 第 2 周目标 (12/9 – 12/15) |
| :--- | :--- | :--- | :--- | :--- |
| **成员 1** | **数据底座 + 无监督学习**（聚类 + PCA） | `quant/data/`<br>`quant/factors/market_features.py`<br>`quant/models/regime.py` | 完成行情与宏观特征落盘，跑通 PCA + K-Means / 层次 / DBSCAN 并输出状态表 | 输出 SSE 肘部图、轮廓系数、状态持续期与 PCA 二维投影产物及 PPT 无监督部分 |
| **成员 2** | **因子工程 + 监督学习**（回归 + 分类 + 解释） | `quant/factors/alpha_factors.py`<br>`quant/factors/neutralize.py`<br>`quant/models/{alpha,meta_labeling,explain}.py` | 完成 22 个中性化因子、Walk-Forward 回归（Ridge/GBDT/LGBM）与 Triple-Barrier 分类（LR/SVM/RF） | 输出 IC/五分组净值、PR-AUC、Brier 校准曲线、置换特征重要性、SHAP 及 PPT 监督部分 |
| **成员 3** | **强化学习**（MDP + Q-Learning / SARSA）+ **回测引擎** | `quant/validation/`<br>`quant/models/rl_allocator.py`<br>`quant/backtest/` | 跑通 27 状态组合风控 MDP、Q-Learning vs SARSA 样本内训练与样本外无泄露向量化回测 | 封装实时参数化回测与 Q-Table 查表函数、完成四组消融对比实验及 PPT 强化学习部分 |
| **成员 4** | **全栈工程与可视化部署**（FastAPI + Vue 3 / ECharts） | `backend/`<br>`frontend/`<br>`docker-compose.yml` | 基于 Mock API 完成 4 个核心 ECharts 页面布局（含 Q-Table 热力图与校准曲线） | 对接真实模型与回测引擎、优化接口耗时 (<1.5s)、Docker 打包与演示视频录制 |

模块间 Parquet 契约与接口定义详见 [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) 和 [docs/API_SPEC.md](docs/API_SPEC.md)。
