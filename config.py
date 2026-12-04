
"""
AShare_Quant - Global Configuration

项目统一配置模块。

职责：
1. 统一管理项目路径
2. 统一管理数据存储位置
3. 定义研究区间和股票池默认值
4. 定义日线采集参数
5. 定义用户可选的采集策略

不负责：
- 股票池的实际获取
- 日期区间的逐股票计算
- AKShare 数据请求
- 数据清洗和校验
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Literal
import os


# ============================================================
# 1. 项目根目录
# ============================================================

# 默认以 config.py 所在目录作为项目根目录。
# 也可以通过环境变量 ASHARE_QUANT_ROOT 覆盖。
PROJECT_ROOT = Path(
    os.getenv("ASHARE_QUANT_ROOT", Path(__file__).resolve().parent)
).resolve()


# ============================================================
# 2. 数据目录
# ============================================================

DATA_DIR = PROJECT_ROOT / "Data"

# 原始行情：不复权
RAW_DATA_DIR = DATA_DIR / "Raw" / "Stock_Daily"

# 前复权行情
QFQ_DATA_DIR = DATA_DIR / "QFQ" / "Stock_Daily"

# 后复权行情
HFQ_DATA_DIR = DATA_DIR / "HFQ" / "Stock_Daily"

# 数据元信息：股票池、采集日志等
METADATA_DIR = DATA_DIR / "Metadata"

# 数据质量报告
REPORT_DIR = DATA_DIR / "Reports"

# DuckDB
DATABASE_DIR = PROJECT_ROOT / "Database"
DATABASE_PATH = DATABASE_DIR / "ashare.duckdb"

# 日志
DAILY_COLLECTOR_LOG = METADATA_DIR / "daily_collector_log.csv"
QFQ_COLLECTOR_LOG = METADATA_DIR / "qfq_collector_log.csv"
HFQ_COLLECTOR_LOG = METADATA_DIR / "hfq_collector_log.csv"

# 历史沪深300成分股快照
HS300_CONSTITUENTS_FILE = (
    METADATA_DIR / "hs300_constituents_weekly.csv"
)

# Qlib 输出目录
QLIB_DATA_DIR = PROJECT_ROOT / "Data" / "Qlib"

# 股票池定义与历史时点市值分类（目前只预留位置，不生成分类）。
# 市值分类必须由带日期的、可追溯的市值数据驱动，不能由当前市值倒推。
UNIVERSE_DATA_DIR = DATA_DIR / "Universes"
MARKET_CAP_BUCKETS_DIR = UNIVERSE_DATA_DIR / "market_cap"


# ============================================================
# 3. 研究区间
# ============================================================

# 默认研究起始日期。
# 可以在运行时覆盖，不代表每只股票都从该日期开始交易。
RESEARCH_START_DATE = "19900101"

# "auto" 表示由后续采集模块自动确定最近可用交易日。
RESEARCH_END_DATE = "auto"


# ============================================================
# 4. 股票池配置
# ============================================================

UniverseMode = Literal[
    "current_all",
    "historical_hs300",
    "custom",
]

DEFAULT_UNIVERSE: UniverseMode = "historical_hs300"

UNIVERSE_OPTIONS = {
    "current_all": "当前全市场 A 股",
    "historical_hs300": "历史沪深300成分股并集",
    "custom": "自定义股票池",
}


# ============================================================
# 5. 行情数据配置
# ============================================================

DATA_SOURCE = "akshare"

# AKShare 日线接口
DAILY_API_NAME = "stock_zh_a_hist_em"

# 日线周期
DAILY_PERIOD = "daily"

# 默认不复权
DEFAULT_ADJUST = ""

# 复权方式
ADJUST_OPTIONS = {
    "": "不复权",
    "qfq": "前复权",
    "hfq": "后复权",
}

# 复权方式与存储位置必须一一对应。collector 只能通过此映射取得
# Parquet 和日志路径，避免不同复权数据写入同一目录。
ADJUST_DATA_DIRS = {
    "": RAW_DATA_DIR,
    "qfq": QFQ_DATA_DIR,
    "hfq": HFQ_DATA_DIR,
}

ADJUST_LOG_FILES = {
    "": DAILY_COLLECTOR_LOG,
    "qfq": QFQ_COLLECTOR_LOG,
    "hfq": HFQ_COLLECTOR_LOG,
}

# 保留历史不复权日志使用的 stock_daily 名称；新增两类使用独立 dataset
# 值，但均沿用既有 ingestion_log 表结构。
ADJUST_DATASETS = {
    "": "stock_daily",
    "qfq": "stock_daily_qfq",
    "hfq": "stock_daily_hfq",
}


def get_adjustment_paths(adjust: str):
    """返回指定复权方式对应的数据目录、CSV 日志和 DuckDB dataset。"""
    if adjust not in ADJUST_OPTIONS:
        allowed = ", ".join(repr(value) for value in ADJUST_OPTIONS)
        raise ValueError(f"不支持的复权方式：{adjust!r}；可选值：{allowed}")

    return (
        ADJUST_DATA_DIRS[adjust],
        ADJUST_LOG_FILES[adjust],
        ADJUST_DATASETS[adjust],
    )


# ============================================================
# 6. 采集策略
# ============================================================

@dataclass(frozen=True)
class CollectionStrategy:
    """定义一次采集任务采用的更新策略。"""

    code: int
    name: str
    description: str

    # 是否检查并补齐研究起点之前的历史缺口
    backfill_history: bool

    # 是否回溯最近若干自然日重新采集
    update_recent: bool


COLLECTION_STRATEGIES = {
    1: CollectionStrategy(
        code=1,
        name="历史补齐 + 增量更新",
        description="检查历史起点缺口，并回溯最近数据进行更新。",
        backfill_history=True,
        update_recent=True,
    ),

    2: CollectionStrategy(
        code=2,
        name="仅增量更新",
        description="基于本地最新日期回溯更新，不主动补齐早期历史缺口。",
        backfill_history=False,
        update_recent=True,
    ),
}

DEFAULT_COLLECTION_STRATEGY = 1


def get_collection_strategy(
    choice: int,
) -> CollectionStrategy:
    """
    根据用户选择获取采集策略。

    choice:
        1 = 历史补齐 + 增量更新
        2 = 仅增量更新
    """
    if choice not in COLLECTION_STRATEGIES:
        raise ValueError(
            f"无效的采集策略：{choice}，请选择 1 或 2。"
        )

    return COLLECTION_STRATEGIES[choice]


# ============================================================
# 7. 采集运行参数
# ============================================================

# 最近数据回溯的自然日数量
UPDATE_OVERLAP_DAYS = 5

# 请求失败后的最大重试次数
MAX_RETRIES = 3

# 每只股票请求之间的等待时间
REQUEST_DELAY_SECONDS = 0.8

# 重试等待的基础秒数
RETRY_BASE_SECONDS = 2

# 默认批次限制
# 0 表示不限制
DEFAULT_STOCK_LIMIT = 0


# ============================================================
# 8. 数据字段配置
# ============================================================

AKSHARE_COLUMN_MAP = {
    "日期": "trade_date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amplitude",
    "涨跌幅": "change_pct",
    "涨跌额": "change_amount",
    "换手率": "turnover",
}

DAILY_OUTPUT_COLUMNS = [
    "trade_date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "amplitude",
    "change_pct",
    "change_amount",
    "turnover",
    "symbol",
]


# ============================================================
# 9. 目录初始化
# ============================================================

def ensure_project_directories() -> None:
    """
    创建项目运行所需目录。

    只创建目录，不修改或删除任何已有数据。
    """
    directories = [
        RAW_DATA_DIR,
        QFQ_DATA_DIR,
        HFQ_DATA_DIR,
        METADATA_DIR,
        REPORT_DIR,
        DATABASE_DIR,
        QLIB_DATA_DIR,
        UNIVERSE_DATA_DIR,
        MARKET_CAP_BUCKETS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 10. 配置检查
# ============================================================

def validate_config() -> None:
    """检查关键配置是否合理。"""

    if len(RESEARCH_START_DATE) != 8 or not RESEARCH_START_DATE.isdigit():
        raise ValueError(
            "RESEARCH_START_DATE 必须采用 YYYYMMDD 格式。"
        )

    if (
        RESEARCH_END_DATE != "auto"
        and (
            len(RESEARCH_END_DATE) != 8
            or not RESEARCH_END_DATE.isdigit()
        )
    ):
        raise ValueError(
            "RESEARCH_END_DATE 必须是 YYYYMMDD 或 auto。"
        )

    if UPDATE_OVERLAP_DAYS < 0:
        raise ValueError("UPDATE_OVERLAP_DAYS 不能小于 0。")

    if MAX_RETRIES < 0:
        raise ValueError("MAX_RETRIES 不能小于 0。")

    if REQUEST_DELAY_SECONDS < 0:
        raise ValueError("REQUEST_DELAY_SECONDS 不能小于 0。")


if __name__ == "__main__":
    validate_config()
    ensure_project_directories()

    print("=" * 55)
    print("AShare_Quant Configuration")
    print("=" * 55)

    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"原始行情目录：{RAW_DATA_DIR}")
    print(f"前复权行情目录：{QFQ_DATA_DIR}")
    print(f"后复权行情目录：{HFQ_DATA_DIR}")
    print(f"数据库：{DATABASE_PATH}")
    print(f"研究起点：{RESEARCH_START_DATE}")
    print(f"研究终点：{RESEARCH_END_DATE}")
    print(f"默认股票池：{UNIVERSE_OPTIONS[DEFAULT_UNIVERSE]}")
    print(f"默认采集策略：{DEFAULT_COLLECTION_STRATEGY}")
    print("=" * 55)
