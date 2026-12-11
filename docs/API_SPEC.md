# API 契约

FastAPI 交互文档地址：`http://127.0.0.1:8002/docs`。

| 方法 | 路径 | 用途 | 负责方 |
| --- | --- | --- | --- |
| GET | `/api/health` | 服务状态与测试窗数量 | 成员 4 |
| GET | `/api/dataset` | 数据来源、SHA-256 校验和与 2019/2020/2021 划分统计 | 成员 1 & 4 |
| GET | `/api/profiles/report` | PCA 散点、K-Means、DBSCAN 与验证集参数扫表 | 成员 1 & 4 |
| GET | `/api/prediction/report` | 2020 扩展窗验证、2021 测试对比、AC/DC 分桩与课程模型表 | 成员 2 & 4 |
| POST | `/api/prediction/session` | 插枪实时推理：预测短停风险、停留时长和实际交付量 | 成员 2 & 4 |
| GET | `/api/dispatch/report` | 规则与 RL 策略测试对比、验证收敛曲线和线性规划上界 | 成员 3 & 4 |
| GET | `/api/dispatch/replay/{window}?strategy=Q-learning` | 在指定测试周实时回放所选策略与 FIFO | 成员 3 & 4 |

### 插枪推理请求示例

```json
{"arrival":"2021-08-11T10:00","device":"DC","declared_hours":1.5,"declared_kwh":12}
```

- `arrival` 使用站点本地无时区时间（`America/Los_Angeles`），传入带时区后缀返回 `422`；
- `device` 取 `AC` 或 `DC`；`declared_hours`、`declared_kwh` 可省略或传 `null`；
- 实际离场时刻与历史实际交付量不属于推理输入。

### 回放窗口约束

- 回放窗口以起始日（如 `2021-01-01`）为路径 ID，截止日不含在窗口内；
- 每个 15 分钟时隙依次返回 `[power_kw, shortfall_kwh, tariff, connected]`；
- 未知测试窗返回 `404`，未知策略返回 `422`。
