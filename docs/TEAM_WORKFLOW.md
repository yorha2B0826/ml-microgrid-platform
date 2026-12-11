# 团队分工与并行协作指南（TEAM_WORKFLOW）

## 1. 成员职责边界

| 成员 | 推荐分支名 | 独占修改目录/文件 | 交付工件 |
| :--- | :--- | :--- | :--- |
| **成员 1（无监督）** | `feat/member1-unsupervised` | `microgrid/models/unsupervised.py` | `artifacts/reports/profiles.json`<br>`artifacts/models/unsupervised.joblib` |
| **成员 2（监督）** | `feat/member2-supervised` | `microgrid/models/supervised.py` | `artifacts/reports/prediction.json`<br>`artifacts/models/supervised.joblib` |
| **成员 3（强化学习）** | `feat/member3-rl-dispatch` | `microgrid/models/rl_arbitrage.py`<br>`microgrid/backtest/oracle.py` | `artifacts/reports/dispatch.json`<br>`artifacts/models/dispatch.joblib` |
| **成员 4（全栈）** | `feat/member4-fullstack` | `backend/**`, `frontend/**` | 前后端联调与 ECharts 看板 |

> **公共基建文件**（`microgrid/config.py`, `microgrid/data/opsd_loader.py`, `microgrid/features/grid_features.py`, `microgrid/backtest/bess_env.py`, `docs/API_SPEC.md`）原则上冻结；如需修改字段，须 4 人对齐后统一提交 PR。

## 2. 并行解耦机制（如何做到互不阻塞）

- **成员 1** 可直接基于 `build_daily_profiles(load_opsd_dk1())` 独立开发并运行 `make train-profiles`。
- **成员 2** 在成员 1 尚未完成时，`build_supervised_features(ds, prev_day_regime=None)` 自动用全 0 占位运行态，成员 2 可立即运行 `make train-supervised`；成员 1 合入后自动无缝衔接真实运行态。
- **成员 3** 在成员 2 尚未完成时，`scripts/train_pipeline.py --stage rl` 自动以 24h 因果滚动均价作为临时预测占位，成员 3 可直接开发并验证 VI / SARSA / Q-learning 与 LP Oracle；成员 2 合入后自动切换真实多步预测。
- **成员 4** 后端 `MicrogridService` 已内置符合 `docs/API_SPEC.md` 的 Mock 兜底，启动 `make dev-backend` + `make dev-frontend` 即可立即开发全部 ECharts 图表与交互页面，待模型 JSON 落盘后自动切换为真实结果。

## 3. 周度里程碑

- **第 1 周**：全员拉取仓库，跑通 `make test && make lint && make build`，确认分工与接口契约。
- **第 2 周**：成员 1 完成 `profiles.json`；成员 2 完成基础分类/回归基线；成员 3 完成 LP Oracle 与状态编码；成员 4 完成 4 页基础 ECharts 看板。
- **第 3 周**：成员 2 补齐全算法族对比与因果多步预测；成员 3 调优 VI / SARSA / Q-learning 超越全部规则基线；全员完成 `make train` 端到端联调。
- **第 4 周**：冻结测试集指标，补全单元测试与答辩展示材料。
