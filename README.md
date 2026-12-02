# Regime-Aware 多因子量化投研与动态风控平台

面向真实买方量化投研流水线的机器学习端到端系统，将**聚类（市场状态识别）→ 回归（截面多因子 Alpha 预测）→ 分类（Triple-Barrier + Meta-Labeling 信号过滤与仓位控制）**三类机器学习模型串联为完整交易与风控闭环，并提供基于 FastAPI + Vue 3 + Apache ECharts 的在线投研与实时参数化回测平台。

## 1. 核心架构与业务闭环

```text
日频行情 (沪深300 成分股 Parquet)
        │
        ├─▶ [1. 聚类 Clustering · 成员 1] 市场状态识别 (K-Means / GMM / 层次聚类)
        │       └─▶ 识别低波慢牛 / 高波震荡 / 恐慌下跌 → 动态控制总仓位上限 (100% → 30%~50%)
        │
        ├─▶ [2. 回归 Regression · 成员 2] 截面多因子 Alpha 预测 (Ridge / ElasticNet / LightGBM)
        │       └─▶ 20+ 中性化量价因子 → 预测未来 T 日截面超额收益 → 选出 Top 10% 候选标的
        │
        └─▶ [3. 分类 Classification · 成员 3] Triple-Barrier + Meta-Labeling (LR / RF / SVM)
                └─▶ 预测买入后先触及止盈线概率 p ∈ [0,1] → 过滤假突破并按概率加权仓位
                        │
                        ▼
        向量化回测引擎 (含双边费率/印花税/滑点/T+1成交) + SHAP 单股决策归因
                        │
                        ▼
        [4. 全栈可视化与部署 · 成员 4] FastAPI + SQLite + Vue 3 + ECharts
```

详细业务设计与 4 个量化工程细节请参阅 [docs/PROJECT_DESIGN.md](docs/PROJECT_DESIGN.md)。

## 2. 仓库目录结构

```text
regime-quant-platform/
├── quant/                  # 核心量化研究与模型包（成员 1、2、3）
│   ├── config.py           # 全局路径、股票池、交易成本与三重障碍参数
│   ├── data/               # 行情拉取与 Parquet 清洗对齐（成员 1）
│   ├── factors/            # 宏观特征（成员 1）、20+ 量价因子与截面中性化（成员 2）
│   ├── validation/         # Rolling Walk-Forward + Purging & Embargo 切分器（共用 / 成员 3）
│   ├── models/             # regime(成员1) / alpha(成员2) / meta_labeling & explain(成员3)
│   └── backtest/           # 向量化回测引擎与专业绩效指标（成员 3）
├── backend/                # FastAPI 后端服务与 SQLite 回测历史存储（成员 4）
├── frontend/               # Vue 3 + TypeScript + Element Plus + ECharts（成员 4）
├── scripts/                # 数据抓取、因子构建、端到端训练 CLI 脚本
├── tests/                  # 单元测试（含防数据泄露与中性化验证）
├── data/                   # 本地 Parquet 数据目录（已 gitignore）
├── artifacts/              # 导出的模型权重 (.joblib) 与离线评估报告（已 gitignore）
└── docs/                   # 项目设计文档、OpenAPI 契约与团队协作指南
```

## 3. 快速开始

### 环境要求
- Python `3.11` 或 `3.12`（推荐使用 `uv` 管理虚拟环境，已通过 `.python-version` 锁定 `3.12`）
- Node.js `>= 20` 与 `pnpm`

### 安装依赖

```bash
cp .env.example .env
make setup-backend
make setup-frontend
```

### 数据落盘与因子构建

```bash
# 拉取沪深 300 行情并落盘至 data/raw/ 与 data/processed/
uv run python scripts/fetch_data.py

# 计算宏观市场特征 + 20+ 中性化量价因子并落盘至 data/features/
uv run python scripts/build_factors.py
```

### 启动开发服务

```bash
# 终端 1：启动 FastAPI 后端 (http://localhost:8000，Swagger 文档 /docs)
make dev-backend

# 终端 2：启动 Vue 3 前端 (http://localhost:5173)
make dev-frontend
```

## 4. 四人两周协作分工 (12/2 – 12/15)

| 成员 | 核心职责 | 负责目录 | 第 1 周目标 (12/2 – 12/8) | 第 2 周目标 (12/9 – 12/15) |
| :--- | :--- | :--- | :--- | :--- |
| **成员 1** | **数据底座 + 聚类（市场状态识别）** | `quant/data/`<br>`quant/factors/market_features.py`<br>`quant/models/regime.py` | 完成行情 Parquet 落盘与宏观特征，跑通 K-Means/GMM/层次聚类并输出状态表 | 优化聚类参数与状态命名、输出 Silhouette/持续期/PCA 散点产物及 PPT 聚类部分 |
| **成员 2** | **因子工程 + 回归（截面 Alpha 预测）** | `quant/factors/alpha_factors.py`<br>`quant/factors/neutralize.py`<br>`quant/models/alpha.py` | 完成 20+ 中性化因子与 Walk-Forward 回归（Ridge/ElasticNet/LightGBM），输出 OOS 得分表 | 因子筛选与特征调优、产出 IC/RankIC/ICIR 与五分组净值分析及 PPT 回归部分 |
| **成员 3** | **分类（Triple-Barrier + Meta-Labeling）+ 回测与 SHAP** | `quant/validation/`<br>`quant/models/meta_labeling.py`<br>`quant/models/explain.py`<br>`quant/backtest/` | 跑通三重障碍标注、Purged/Embargo 分类（LR/RF/SVM）与向量化回测引擎 | 封装实时回测与单股 SHAP 诊断接口、完成开关风控消融实验及 PPT 风控部分 |
| **成员 4** | **全栈工程（FastAPI + Vue 3 / ECharts + 部署）** | `backend/`<br>`frontend/`<br>`docker-compose.yml` | 基于 Mock API 完成 4 个 ECharts 核心页面布局、交互控件与 SQLite 历史记录 | 接入真实模型与回测函数、优化单次回测耗时 (<1.5s)、Docker 部署与演示视频 |

模块间 Parquet 字段契约与分支规范详见 [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) 和 [docs/API_SPEC.md](docs/API_SPEC.md)。
