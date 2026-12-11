# 园区电动车充电需求预测与调度平台（开发框架）

基于 **Caltech ACN-Data** 真实充电会话数据（16,117 条实测记录，2019–2021）的《机器学习基础与实践》课程项目，严格对应三大机器学习范式：**无监督学习（PCA + K-Means / DBSCAN 会话画像）→ 监督学习（SVM / 集成学习短停与充放电需求预测）→ 强化学习（价值迭代 / SARSA / Q-learning 功率约束调度）**，并通过 FastAPI + Vue 3 + TypeScript + ECharts 部署为在线演示平台。

> **当前仓库状态**：基础工程骨架、防泄露时间切分器、ACN-Data 数据集（已随仓库上传至 `data/raw/acn_sessions.json` 并内置 SHA-256 校验）以及前后端 Mock 契约已全部就绪；三类学习模型与前端图表页面保留清晰接口与 `TODO`，供四位成员按分工并行开发。

---

## 1. 系统架构与三范式闭环

```text
Caltech ACN-Data 实测充电会话 (data/raw/acn_sessions.json, 16,117 条)
  └─ charging/data/source.py + charging/validation/time.py（因果切分：2019 训练 / 2020 验证 / 2021 测试）
        │
        ├─▶ [成员 1 · 无监督学习] charging/models/profiles.py
        │       └─▶ PCA 二维投影 + K-Means / DBSCAN 聚类 → artifacts/models/profiles.joblib + reports/profiles.json
        │
        ├─▶ [成员 2 · 监督学习] charging/models/{reference,supervised}.py
        │       └─▶ 课程模型对照（SVM / 树 / 集成）+ 2020 按月扩展窗滚动验证
        │           → 预测短停风险(<=2h)、停留时长与交付电量 → artifacts/models/supervised.joblib + reports/prediction.json
        │
        └─▶ [成员 3 · 强化学习与回测] charging/backtest/{engine,oracle}.py + charging/models/rl.py
                └─▶ 72 kW 站点约束 15 分钟回放环境 + 线性规划上界
                    → 价值迭代 / SARSA / Q-learning 对比 FIFO / EDF / LLF → artifacts/models/dispatch.joblib + reports/dispatch.json
                        │
                        ▼
        [成员 4 · 全栈工程与可视化] backend/ (FastAPI) + frontend/ (Vue 3 + TypeScript + ECharts)
```

---

## 2. 四人协作分工

| 成员 | 负责核心模块 | 功能分支建议 | 负责文件 | 交付产物 |
| :--- | :--- | :--- | :--- | :--- |
| **成员 1** | **数据底座 + 无监督学习**<br>（会话画像、PCA + K-Means / DBSCAN） | `feat/m1-unsupervised-profiles` | `charging/data/source.py`<br>`charging/features/sessions.py`（`profile_features`）<br>`charging/models/profiles.py` | `artifacts/models/profiles.joblib`<br>`artifacts/reports/profiles.json` |
| **成员 2** | **特征工程 + 监督学习**<br>（短停分类、电量/时长回归与课程模型对照） | `feat/m2-supervised-prediction` | `charging/features/sessions.py`（`context_features`）<br>`charging/models/reference.py`<br>`charging/models/supervised.py` | `artifacts/models/supervised.joblib`<br>`artifacts/reports/prediction.json`<br>`data/features/test_session_predictions.csv` |
| **成员 3** | **强化学习 + 约束调度回测**<br>（价值迭代 / SARSA / Q-learning + LP 上界） | `feat/m3-rl-dispatch` | `charging/validation/time.py`<br>`charging/backtest/engine.py`<br>`charging/backtest/oracle.py`<br>`charging/models/rl.py` | `artifacts/models/dispatch.joblib`<br>`artifacts/reports/dispatch.json` |
| **成员 4** | **全栈工程与可视化部署**<br>（FastAPI 服务 + Vue 3 / ECharts 4 页面） | `feat/m4-fullstack-dashboard` | `backend/`<br>`frontend/`<br>`Dockerfile`、`docker-compose.yml` | 完整 4 页面交互看板、实时预测与测试周回放、Docker 镜像 |

详细接口契约、分支协作流程与检查点见 [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md)、[docs/PROJECT_DESIGN.md](docs/PROJECT_DESIGN.md) 与 [docs/API_SPEC.md](docs/API_SPEC.md)。

---

## 3. 仓库目录结构

```text
├── charging/
│   ├── config.py               # 全局路径与随机种子 SEED=42
│   ├── artifacts.py            # 原子化保存/加载 .joblib 模型与 .json 报告（共用）
│   ├── data/source.py          # ACN-Data 读取、SHA-256 校验与无用户 ID 脱敏解析（已就绪）
│   ├── validation/time.py      # 2019/2020/2021 因果切分与前序已完成会话过滤（已就绪）
│   ├── features/sessions.py    # 基础插枪特征 + profile_features(M1) / context_features(M2) TODO
│   ├── models/
│   │   ├── profiles.py         # TODO (成员 1): PCA + K-Means / DBSCAN
│   │   ├── reference.py        # TODO (成员 2): 课程模型对照 + 共用评估指标函数
│   │   ├── supervised.py       # TODO (成员 2): 按月扩展窗滚动验证预测模型
│   │   └── rl.py               # TODO (成员 3): 经验价值迭代 / SARSA / Q-learning
│   └── backtest/
│       ├── engine.py           # TODO (成员 3): 72 kW 约束 15 分钟仿真回放环境 Garage
│       └── oracle.py           # TODO (成员 3): 预知未来线性规划理论上界
├── backend/                    # FastAPI 服务（内置 Mock 降级，真实产物落盘后自动切换）
├── frontend/                   # Vue 3 + TypeScript + ECharts 前端骨架
├── scripts/
│   ├── fetch_data.py           # 校验/拉取 data/raw/acn_sessions.json（已就绪）
│   └── train_pipeline.py       # 分阶段训练入口（--stage dataset|profiles|supervised|rl|all）
├── data/raw/acn_sessions.json  # 固定快照实测数据集（已随仓库上传，16,117 条）
├── artifacts/{models,reports}/ # 训练产物输出目录
├── tests/test_scaffold.py      # 数据集、防泄露切分、桩接口与 Mock API 单元测试
└── docs/                       # 项目设计、协作分工与 OpenAPI 契约
```

---

## 4. 快速开始

需要 Python 3.12、`uv` 与 Node.js 22+：

```bash
# 1. 安装前后端依赖
make setup

# 2. 校验随仓库上传的 ACN-Data 数据集（缺失时自动下载并核验 SHA-256）
uv run --locked python -m scripts.fetch_data

# 3. 运行框架单元测试与代码规范检查
make test
make lint

# 4. 启动前后端开发服务（后端内置 Mock 降级，前端可立即联调）
make dev-backend    # http://127.0.0.1:8002 (Swagger: /docs)
make dev-frontend   # http://127.0.0.1:5174
```

### 各成员独立运行与联调命令

```bash
make train-profiles    # 成员 1：输出 profiles.joblib 与 profiles.json
make train-supervised  # 成员 2：输出 supervised.joblib、prediction.json 与测试预测 CSV
make train-rl          # 成员 3：基于成员 2 预测器输出 dispatch.joblib 与 dispatch.json
make train             # 全流程一键复训
```
