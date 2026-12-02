# Regime-Aware 多因子量化投研与动态风控平台

面向真实买方量化投研流水线的机器学习端到端系统，将**聚类（市场状态识别）→ 回归（截面多因子 Alpha 预测）→ 分类（Triple-Barrier + Meta-Labeling 信号过滤与仓位控制）**三类机器学习模型串联为完整交易与风控闭环，并提供基于 FastAPI + Vue 3 + Apache ECharts 的在线投研与实时参数化回测平台。

## 1. 核心架构与业务闭环

```text
日频行情 (沪深300 / 美股ETF Parquet)
        │
        ├─▶ [1. 聚类 Clustering] 市场状态识别 (K-Means / GMM / 层次聚类)
        │       └─▶ 识别低波慢牛 / 高波震荡 / 恐慌下跌 → 动态控制总仓位上限 (100% → 30%~50%)
        │
        ├─▶ [2. 回归 Regression] 截面多因子 Alpha 预测 (Ridge / ElasticNet / LightGBM)
        │       └─▶ 20+ 中性化量价因子 → 预测未来 T 日截面超额收益 → 选出 Top 10% 候选标的
        │
        └─▶ [3. 分类 Classification] Triple-Barrier + Meta-Labeling (LR / RF / SVM)
                └─▶ 预测买入后先触及止盈线概率 p ∈ [0,1] → 过滤假突破并按概率加权仓位
                        │
                        ▼
        向量化回测引擎 (含双边费率/印花税/滑点/T+1成交) + SHAP 单股决策归因
```

详细业务设计、量化工程细节（Walk-Forward + Purged/Embargo 防泄露、截面中性化、回测引擎、SHAP 归因）请参阅 [docs/PROJECT_DESIGN.md](docs/PROJECT_DESIGN.md)。

## 2. 仓库目录结构

```text
regime-quant-platform/
├── quant/                  # 核心量化研究与模型包（成员 A & B）
│   ├── config.py           # 全局路径、股票池、交易成本与三重障碍参数
│   ├── data/               # 行情拉取 (AkShare/Baostock/yfinance) 与 Parquet 缓存
│   ├── factors/            # 量价因子库、宏观状态特征、截面 MAD/Z-Score/中性化
│   ├── validation/         # Rolling Walk-Forward + Purging & Embargo 切分器
│   ├── models/             # regime(聚类) / alpha(回归) / meta_labeling(分类) / explain(SHAP)
│   └── backtest/           # 向量化回测引擎与专业绩效指标
├── backend/                # FastAPI 后端服务与 SQLite 回测历史存储（成员 C）
├── frontend/               # Vue 3 + TypeScript + Element Plus + ECharts（成员 D）
├── scripts/                # 数据抓取、因子构建、端到端训练 CLI 脚本
├── tests/                  # 单元测试（含防数据泄露验证）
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
# 1. 复制环境变量配置
cp .env.example .env

# 2. 安装 Python 后端与量化核心依赖
make setup-backend

# 3. 安装前端依赖
make setup-frontend
```

### 启动开发服务

```bash
# 终端 1：启动 FastAPI 后端 (默认 http://localhost:8000，Swagger 文档 /docs)
make dev-backend

# 终端 2：启动 Vue 3 前端 (默认 http://localhost:5173)
make dev-frontend
```

### 运行测试与代码检查

```bash
make test
make lint
```

## 4. 四人两周协作分工 (12/2 – 12/15)

| 角色 | 核心职责 | 负责目录 | 第 1 周目标 (12/2 – 12/8) | 第 2 周目标 (12/9 – 12/15) |
| :--- | :--- | :--- | :--- | :--- |
| **成员 A（量化数据与因子）** | 行情获取、因子库构建、截面预处理、滚动窗口切分 | `quant/data/`, `quant/factors/`, `quant/validation/`, `scripts/` | Parquet 数据缓存与 20+ 量价因子计算及中性化 | 配合调优特征、补齐因子 IC 分析图表与 PPT 方法论 |
| **成员 B（模型与回测核心）** | 三类模型训练、三重障碍标注、向量化回测与 SHAP | `quant/models/`, `quant/backtest/`, `scripts/train_pipeline.py` | 跑通三类模型闭环，输出 `.joblib` 模型与无泄露指标 | 封装推理与实时回测函数、超参优化与消融实验 |
| **成员 C（后端工程与部署）** | FastAPI 接口、模型预加载、SQLite 记录、Docker | `backend/`, `docker-compose.yml` | 对齐 OpenAPI 契约，搭建 Mock 接口支持前端并行 | 对接真实模型与回测引擎，接口耗时优化 (<1.5s) 与联调 |
| **成员 D（前端可视化与演示）** | Vue 3 + ECharts 4 个核心页面、调参面板、视频 | `frontend/` | 完成 4 个核心页面布局与 ECharts 图表组件 | 联调真实接口，打磨交互细节，录制演示视频与整合 PPT |

更多分支规范与接口契约见 [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) 与 [docs/API_SPEC.md](docs/API_SPEC.md)。
