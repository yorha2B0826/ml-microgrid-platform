# 团队协作与分工指南

## 1. 四人分工原则（三大范式各一人 + 一人全栈）

- **成员 1（数据底座 + 无监督学习）**
  - 维护 `charging/data/source.py`、`scripts/fetch_data.py` 与随仓数据集 `data/raw/acn_sessions.json`；
  - 实现 `charging/features/sessions.py` 中的 `profile_features`；
  - 实现 `charging/models/profiles.py`（`density_predict`、`cluster_stats`、`train_profiles`）：完成缩放、2D PCA、K-Means ($k=2..5$) 与 DBSCAN ($\varepsilon$, MinPts) 验证集寻优及独立测试评估。
- **成员 2（特征工程 + 监督学习）**
  - 实现 `charging/features/sessions.py` 中的 `context_features`（仅使用插枪时刻可见字段，第 7 列保留 `fast_charge`）；
  - 实现 `charging/models/reference.py` 中的课程模型对照实验 `train_supervised`（Dummy / 线性 SVM / RBF SVM / 决策树 / Bagging / 随机森林 / AdaBoost / GBDT / 直方图 GBDT）；
  - 实现 `charging/models/supervised.py`（`fit_arrival`、`predict`、`policy_inputs`、`evaluate`、`run_supervised`、`prequential_policy_input`），跑通 2020 按月扩展窗口验证与 2021 测试复测。
- **成员 3（强化学习 + 调度回测引擎）**
  - 维护 `charging/validation/time.py` 因果切分与时间窗工具；
  - 实现 `charging/backtest/engine.py`（`Garage.state`、`Garage.step`、`replay`、`evaluate`）与 `charging/backtest/oracle.py`（`energy_upper_bound`）；
  - 实现 `charging/models/rl.py`（`empirical_value_iteration`、`train_td`），完成 FIFO / EDF / LLF / 价值迭代 / SARSA / Q-learning 六策略对照回测。
- **成员 4（全栈工程与可视化部署）**
  - 维护 `backend/`（FastAPI 路由、Pydantic 契约、`ChargingService`）与 `frontend/`（Vue 3 + TypeScript + ECharts 4 个交互页面）；
  - 第一阶段直接基于 `backend/service.py` 内置 Mock 降级完成全部图表、表格与在线推理表单；
  - 第二阶段无缝接入成员 1/2/3 产出的 `.joblib` 与 `.json` 产物，补全端到端回放一致性测试并完成 Docker 打包。

---

## 2. Git 分支与提交规范

- 主分支：`main`（保持测试随时通过，禁止直接向 `main` force push）
- 功能分支统一从当前 `main` 拉出：
  - 成员 1：`feat/m1-unsupervised-profiles`
  - 成员 2：`feat/m2-supervised-prediction`
  - 成员 3：`feat/m3-rl-dispatch`
  - 成员 4：`feat/m4-fullstack-dashboard`
- Commit Message 遵循 Conventional Commits：
  - `feat(profiles): implement cyclical RobustScaler PCA with KMeans and DBSCAN`
  - `feat(supervised): add walk-forward arrival prediction and course baselines`
  - `feat(rl): implement constrained Garage replay env and VI/SARSA/Q-learning`
  - `feat(frontend): build ECharts views for profiles, prediction, and dispatch`

---

## 3. 模块间文件与接口契约（支持真正并行开发）

### 3.1 公共底座（已随仓库就绪）
- 原始数据集：`data/raw/acn_sessions.json`（16,117 条实测记录，已内置 SHA-256 校验）
- 数据划分结果：`train`（2019，10,607 条）、`validation`（2020，2,475 条）、`test`（2021，3,034 条）
- 公共存储工具：`charging/artifacts.py` 提供的 `save_model` / `save_report` / `model` / `report`

### 3.2 成员 1 → 成员 4
- 模型：`artifacts/models/profiles.joblib`
- 报告：`artifacts/reports/profiles.json`（含 `kmeans`、`dbscan`、`pca_variance`、`k_trials`、`db_trials`、`means`、`points`）

### 3.3 成员 2 → 成员 3 & 成员 4
- 模型：`artifacts/models/supervised.joblib`（须包含 `context` 与 `threshold` 键，供 `predict(rows, model)` 与 `policy_inputs(rows, model)` 调用）
- 报告：`artifacts/reports/prediction.json`
- 预测明细：`data/features/test_session_predictions.csv`
- 函数接口：`prequential_policy_input(train, SEED)` 与 `fit_arrival(train, SEED)` 供成员 3 构造无泄露 2019/2020 调度输入

### 3.4 成员 3 → 成员 4
- 模型：`artifacts/models/dispatch.joblib`（字典键为 `"FIFO"`, `"EDF"`, `"LLF"`, `"价值迭代"`, `"SARSA"`, `"Q-learning"`）
- 报告：`artifacts/reports/dispatch.json`
- 回放接口：`charging.backtest.engine.replay(batch, policy, record=True)`，返回 `(env, reward)`，且 `env.trace` 形状为 `(slots, 4)` 对应 `["power_kw", "shortfall_kwh", "tariff", "connected"]`

---

## 4. 验收自检清单

合并 PR 到 `main` 前，请各自执行：

```bash
uv run --locked python -m scripts.fetch_data
make test
make lint
```
