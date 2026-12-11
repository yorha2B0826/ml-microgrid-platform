# 智能微电网风光功率预测与储能套利调度平台（无监督 + 监督 + 强化学习）

《机器学习基础与实践》课程 4 人协作项目**初始代码框架**。本项目基于真实第三方欧洲电网公开数据集 **Open Power System Data（OPSD `DK_1` 丹麦西部小时级电力系统数据）**，构建“**无监督运行态发现 → 监督多任务电价/净负荷预测 → 强化学习储能跨时段套利控制 → 全栈可视化平台**”三范式闭环系统。

> **当前仓库状态**：基础工程骨架、真实数据集（`data/raw/opsd_dk1_hourly.csv`，50,377 小时零缺失，含 539 小时真实负电价）、公共数据/特征加载器、2 MWh / 0.5 MW 储能物理仿真器与规则基线、FastAPI Mock 兜底后端、Vue 3 + ECharts 前端骨架均已就绪；核心三范式模型文件均以 `TODO` + `NotImplementedError` 形式预留，供 4 位同学并行认领开发。

---

## 一、数据集简介（真实第三方公开数据）

- **官方来源**：[Open Power System Data — Time Series (2020-10-06)](https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv)（ENTSO-E Transparency Platform / CC-BY-4.0）
- **仓库内置文件**：`data/raw/opsd_dk1_hourly.csv`（4.05 MB，SHA-256 前缀 `1cfc39bec8783f1d`，可直接离线复现，也可通过 `make fetch-data` 重新从官方源拉取提取）
- **核心字段**：`utc_timestamp`, `local_timestamp`, `load_mw`, `load_forecast_mw`, `solar_mw`, `wind_mw`, `price_eur_mwh`
- **严格按年份切分（零未来信息泄漏）**：
  - **训练集（2015–2018）**：35,051 小时
  - **验证集（2019）**：8,758 小时（用于全部超参搜索、分类阈值选择、模型选型与 RL 早停）
  - **测试集（2020）**：6,568 小时（冻结模型后一次性独立评估）

---

## 二、4 人分工与认领清单

详细协作规范、Git 分支约定与验收标准见 [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md) 和 [`docs/PROJECT_DESIGN.md`](docs/PROJECT_DESIGN.md)。

| 成员 | 负责方向 | 核心负责文件（含 `TODO`） | 产出工件 |
| :--- | :--- | :--- | :--- |
| **成员 1** | 无监督学习（电网日负荷运行态发现） | `microgrid/models/unsupervised.py` | `artifacts/reports/profiles.json`<br>`artifacts/models/unsupervised.joblib` |
| **成员 2** | 监督学习（高电价预警 + 次小时电价/净负荷回归 + 多步因果预测） | `microgrid/models/supervised.py` | `artifacts/reports/prediction.json`<br>`artifacts/models/supervised.joblib` |
| **成员 3** | 强化学习与回测（储能套利 MDP + VI/SARSA/Q-learning + LP Oracle） | `microgrid/models/rl_arbitrage.py`<br>`microgrid/backtest/oracle.py` | `artifacts/reports/dispatch.json`<br>`artifacts/models/dispatch.joblib` |
| **成员 4** | 全栈工程与可视化部署（FastAPI + Vue 3 / ECharts） | `backend/service.py`, `backend/routers/*`<br>`frontend/src/views/*` | 4 页面交互看板 + 实时储能调度仿真台 |

---

## 三、三范式技术闭环

1. **无监督学习（成员 1）**：仅基于每日纯连续物理负荷爬坡/峰谷比值（不引入任何日历/星期标签），使用 `RobustScaler + PCA(2)` + `K-Means` / `DBSCAN` 自动发现「工商业高爬坡运行日」与「周末/公共假期平缓日」，并将**前一日运行态**严格因果地传给下游。
2. **监督学习（成员 2）**：在严格因果特征上覆盖课程核心监督算法族（Dummy、Logistic、线性 SVM、决策树、Bagging、随机森林、AdaBoost、GBDT、HistGBDT、Ridge），完成：
   - **任务 2A**：次小时高电价尖峰预警（二分类，AUC / AP / F1 / Brier）
   - **任务 2B**：次小时日前电价预测（回归，MAE / RMSE / R²）
   - **任务 2C**：次小时净负荷预测（回归，MAE / RMSE / R²）
   - **上游协同**：按年滚动扩展训练未来 6h / 24h 因果均价预测，直接输入成员 3 的强化学习状态。
3. **强化学习（成员 3）**：针对 **2 MWh / 0.5 MW 锂电储能电站**（95% 单程效率、€2/MWh 循环退化成本），在 168h 周度回合中结合成员 2 的因果预测实现 **经验价值迭代（VI）、Expected SARSA、Q-learning**，并与 **无储能静置、均值阈值规则、固定定时充放** 及 **线性规划理论上限（LP Oracle）** 进行统一口径真实净现金流对比。

---

## 四、快速启动

### 1. 安装依赖
```bash
# Python 依赖（推荐 uv）
uv sync --locked

# 前端依赖
cd frontend && npm ci && cd ..
```

### 2. 运行基础脚手架验收测试与代码规范检查
```bash
make test
make lint
make build
```

### 3. 启动前后端开发服务（第 1 周即可用真实数据 + Mock 兜底联调）
```bash
# 终端 1：启动 FastAPI 后端（http://127.0.0.1:8002）
make dev-backend

# 终端 2：启动 Vue 3 + Vite 前端
make dev-frontend
```

### 4. 各成员分段运行训练流水线
```bash
make train-profiles    # 成员 1：生成 profiles.json 与 unsupervised.joblib
make train-supervised  # 成员 2：生成 prediction.json 与 supervised.joblib
make train-rl          # 成员 3：生成 dispatch.json 与 dispatch.joblib
make train             # 全流程一键联调
```
