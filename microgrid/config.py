"""全局路径、OPSD DK_1 数据集元信息与储能电站物理仿真参数配置。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "raw" / "opsd_dk1_hourly.csv"
ARTIFACTS = ROOT / "artifacts"
MODELS = ARTIFACTS / "models"
REPORTS = ARTIFACTS / "reports"

# 官方第三方公开数据集（Open Power System Data - 2020-10-06 欧洲电网小时级时间序列）
OPSD_SOURCE_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
DATASET_REGION = "DK_1 (Denmark West / Nord Pool)"
DATASET_LICENSE = "CC-BY-4.0 / Open Power System Data (ENTSO-E Transparency Platform)"
EXPECTED_SHA256_PREFIX = "1cfc39bec8783f1d"

# 严格按年份切分（零未来信息泄漏）
TRAIN_END_YEAR = 2018  # 2015-2018 训练集
VAL_YEAR = 2019        # 2019 验证集（调参、阈值选择、模型选型）
TEST_YEAR = 2020       # 2020 独立测试集（冻结评估）

# 储能电站物理参数（2 MWh / 0.5 MW 锂电储能，4 小时倍率）
BESS_CAPACITY_MWH = 2.0
BESS_MAX_POWER_MW = 0.5
BESS_ONE_WAY_EFF = 0.95         # 单程效率 95%，往返效率 90.25%
BESS_DEGRADATION_EUR_MWH = 2.0  # 循环退化成本（EUR/MWh）
BESS_INIT_SOC_MWH = 1.0         # 每周仿真初始电量 50% (1.0 MWh)
EPISODE_HOURS = 168             # 每回合 1 周（168 小时）
RL_GAMMA = 0.995
SEED = 42
