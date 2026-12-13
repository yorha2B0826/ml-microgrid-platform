# DK_1 成员 4｜平台验收与答辩演示

**2026-12-13：运行态和预测两份真实报告已通过 API 联调；浏览器截图使用真实 CSV 和示例报告。真实调度报告及策略尚待交接。**

- 基线：`origin/main@2f7a7fc`，已合入成员 1 和成员 2 的实现。
- 环境：macOS arm64，Python 3.12.7，uv 0.13.6，Node.js 22.22.3，npm 10.9.8，Chromium 156.0.8078.4。
- 实测 CSV 文件 SHA-256：`1cfc39bec8783f1d0e8e2e00ecb9fccef3ccc3505159d41f8a044b34104d67ff`。
- 本次浏览器验收时，工作区工件目录只有 `.gitkeep`，共享 `encode_rl_state` 仍未实现。截图文件名前缀 `fixture-` 代表浏览器注入的测试替身，**不是**真实模型结果。

## 真实报告联调

在临时目录中依次运行 `make train-profiles` 和 `make train-supervised` 对应的两阶段训练（成员 1 `2413e8e`、成员 2 `8a6ef2c`）。通过 TestClient 将后端指向该目录，逐项比较响应与原始 JSON：两个接口均返回 200、`is_mock: false`，内容一致。测试散点 272 个，典型周电价 168 个时点；调度仍为示例。未将训练产物纳入提交。

K-Means 每个候选 K 只要求 `k` 和 `val_silhouette`，最终测试指标从 `kmeans.test` 读取。不可计算的聚类分数允许为 `null`，不补零；覆盖率仍须为有限数字。

## 复现

在仓库根目录执行：

```sh
make setup
make test && make lint && make build
uv run --locked pytest -q backend/tests
uv run --locked ruff check backend/tests
make serve
```

浏览器打开 `http://127.0.0.1:8002/#/dispatch`；直接进入和刷新使用 FastAPI 同源的静态资源和 `/api`。开发时两个终端分别运行 `make dev-backend`、`make dev-frontend`，打开 `http://localhost:5174`（本机 Vite 监听 `::1`），确认 `/api/health` 由 Vite 代理给后端。替换报告/策略后需**重启后端**，不是热切换。

[浏览器验收脚本](browser-smoke.cjs)使用 Playwright，不改变项目依赖锁。若已安装，可设置 `PLAYWRIGHT_MODULE` 为其绝对模块目录；也可将其单独安装到临时目录：

```sh
# 保持 make serve 运行；首次安装浏览器可能需要下载 Chromium。
PW_DIR="$(mktemp -d)"
npm install --prefix "$PW_DIR" playwright
"$PW_DIR/node_modules/.bin/playwright" install chromium
PLAYWRIGHT_MODULE="$PW_DIR/node_modules/playwright" node frontend/acceptance/browser-smoke.cjs
```

## API 与数据证据

| 路由 | 成功契约 / 核对值 | 降级证据 |
|---|---|---|
| `GET /api/health` | `status`、`dataset_region`、`models_ready.{profiles,prediction,dispatch}` 不变；示例模式下三报告均未就绪 | 坏报告对应 `false`；不把该字段当作策略包就绪 |
| `GET /api/dataset` | 真实 OPSD：50,377 小时，539 小时负价；`splits` 35,051 / 8,758 / 6,568；返回原有时间、价格范围、来源、许可、SHA | 缺失或校验失败 503；不读取缓存报告替换 CSV |
| `GET /api/profiles` | `is_mock`、`pca`、`kmeans`、`dbscan`、`cluster_profiles_test`、`scatter_test` | 专属文件缺失返回示例；损坏/必需字段错误返回 503；空散点可显示 |
| `GET /api/prediction` | `is_mock`、`high_price_classification`、`price_regression`、`net_load_regression`、`sample_week_price_forecast` | 保留入选模型和阈值，未提供的 ROC/PR 不造点；空序列可显示 |
| `GET /api/dispatch` | `is_mock`、推荐算法/相对收益字段、`lp_oracle_upper_bound`、`strategies`、`sample_week_trajectory` | 报告与仿真独立；只在同一时期比较净收益和 Oracle |
| `POST /api/dispatch/simulate` | 输入 `0.5 MWh / 03:00 / −10 / 25 / 22 / 28 EUR/MWh`；示例 `is_mock:true, state_id:-1, action_id:0, power_mw:0.5`。固定查表替身同输入为 `is_mock:false, state_id:7, action_id:2, power_mw:-0.5` | 越界或非有限值 → 422（`detail` 含 `loc/msg/type`）；不支持的真实策略键 → 400；坏包或编码器不可用 → 503（`detail` 文本） |

| 验收项 | 结果 |
|---|---|
| `uv run --locked pytest -q tests backend/tests` | 共 35 通过 |
| `uv run --locked pytest -q backend/tests` | 24 通过：无/一份/三份报告、错误隔离、参数边界、损坏策略包、共享编码器替身及逐项查表 |
| `make lint`、`uv run --locked ruff check backend/tests`、`git diff --check` | 通过 |
| `make build` | Vue 类型检查及 Vite 生产构建通过 |
| Vite `http://localhost:5174/api/health` | 同源代理返回 200 |
| Chromium 同源验收脚本 | 通过：四路由 × 1440/390px、页面不横向溢出、返回导航不叠图、调度直达及刷新、Tab/Enter 提交、旧结果提示、非法 SOC 和 API 422、失败后重试、数据来源隔离；无未处理页面异常 |

pytest 输出一条锁定依赖中的 Starlette `httpx` 弃用警告；未更改依赖版本。

## 四页证据与演示顺序

| 页面 | 1440px | 390px | 演示要点 |
|---|---|---|---|
| 总览 `#/` | [桌面](screenshots/desktop-overview.png) | [窄屏](screenshots/mobile-overview.png) | 选择测试集 6,568 小时；展开 SHA；[单报告 503](screenshots/isolated-report-failure.png) 时样本统计仍可用，报告可重试 |
| 运行态 `#/profiles` | [桌面](screenshots/desktop-profiles.png) | [窄屏](screenshots/mobile-profiles.png) | 同一散点切换 [K-Means](screenshots/fixture-label-kmeans.png) / [DBSCAN](screenshots/fixture-label-dbscan.png)；替身中仅改变标签为 −1，坐标不变；[空散点](screenshots/fixture-empty-scatter.png) 不补点 |
| 预测 `#/prediction` | [桌面](screenshots/desktop-prediction.png) | [窄屏](screenshots/mobile-prediction.png) | 切换验证/测试，核对入选名；[负价替身](screenshots/fixture-negative-forecast.png) 的 `2020-09-24T00:00:00+0200` 显示实测 −5、预测 −3、误差 +2 EUR/MWh；[空预测](screenshots/fixture-empty-forecast.png) |
| 调度 `#/dispatch` | [桌面](screenshots/desktop-dispatch.png) | [窄屏](screenshots/mobile-dispatch.png) | 切换同一时期的收益与 Oracle；[三轨悬停](screenshots/fixture-linked-trace-tooltip.png) 在 `2020-07-05T19:00:00+0200` 核对 58 EUR/MWh、放电 −0.5 MW、1.800 → 1.274 MWh；提交负价仿真，结果标示例策略 |

调度异常：[非法 SOC](screenshots/invalid-soc.png)、[网络错误](screenshots/simulation-unavailable.png)、[使用报告替身验证真实回测标签与示例策略可以同屏](screenshots/fixture-report-example-simulation.png)。

## 待交接及回退

- 成员 1、2：已核对报告。DBSCAN 扫参点和 ROC/PR 曲线属于扩展字段，当前平台未绘制。
- 成员 3：提供 `dispatch.json`、可信的 `dispatch.joblib`、共享编码器提交及黄金样例；核对策略键、168 小时轨迹、动作符号及相对收益百分比口径。
- 未运行：`make train`、三份真实报告联调、真策略包黄金样例、答辩录屏。真实工件交付后，按上表再验六接口和四路由，不以替身签最终验收。
- 回退：同时恢复上一验收通过的前端构建、后端版本及其匹配的工件；重启，复测六接口。单一工件损坏时保留日志并交回对应成员，不改写报告。
