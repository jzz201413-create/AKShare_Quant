
"""
AShare_Quant - Qlib Configuration Exporter

职责：
1. 从 PipelineRequest 读取股票池和研究区间
2. 从 Qlib Provider 目录读取实际数据字段
3. 从 DuckDB trading_calendar 表读取 A 股市场交易日历
4. 按实际交易日均分为因子挖掘、验证、回测三个阶段
5. 输出 Qlib 组件需要手动填写的数据参数

不采集数据、不修改数据库、不修改 Qlib Provider。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. 基础配置
# ============================================================

OUTPUT_DIR_NAME = "Qlib_Data_Info"

EXPORT_SUBDIR_NAME = "Parameter_Exports"

DEFAULT_REGION = "cn"
DEFAULT_BENCHMARK = "SH000300"


# ============================================================
# 2. 股票池处理
# ============================================================

def extract_stock_pool(request) -> dict:
    """
    从 PipelineRequest.stocks 提取股票池。

    兼容 Pipeline 当前的 list[dict] 结构。
    """

    import universe

    stocks = request.stocks

    if not stocks:
        raise ValueError("Pipeline 股票池为空。")

    codes = []

    for item in stocks:

        symbol = universe.normalize_symbol(
            item.get("symbol")
        )

        if symbol:
            codes.append(symbol)

    codes = sorted(set(codes))

    if not codes:
        raise ValueError("无法从 PipelineRequest 提取股票代码。")

    return {
        "stock_count": len(codes),
        "stocks": codes,
        "name": getattr(request, "pool_name", None)
        or "custom_stock_pool",
    }


# ============================================================
# 3. 获取 A 股市场交易日历
# ============================================================

def load_benchmark_calendar(request) -> tuple[list, str]:
    """
    从 DuckDB 的 trading_calendar 表读取 A 股市场交易日历。

    不读取指数行情。
    不使用个股数据冒充市场交易日历。
    不修改数据库。

    要求：
    - 数据库中存在 trading_calendar 表
    - 表中存在 trade_date 字段
    - 研究区间内存在有效交易日期
    """

    import config

    database_path = Path(config.DATABASE_PATH)

    if not database_path.exists():
        raise FileNotFoundError(
            f"数据库不存在：{database_path}"
        )

    start_date = pd.Timestamp(
        request.start_date
    ).normalize()

    end_date = pd.Timestamp(
        request.end_date
    ).normalize()

    if start_date > end_date:
        raise ValueError("研究开始日期不能晚于结束日期。")

    con = duckdb.connect(
        str(database_path),
        read_only=True
    )

    try:

        tables = {
            row[0]
            for row in con.execute(
                "SHOW TABLES"
            ).fetchall()
        }

        if "trading_calendar" not in tables:
            raise RuntimeError(
                "数据库中不存在 trading_calendar 表。"
                "请先运行 trading_calendar_collector.py。"
            )

        columns = {
            row[0]
            for row in con.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'trading_calendar'
                """
            ).fetchall()
        }

        if "trade_date" not in columns:
            raise RuntimeError(
                "trading_calendar 表缺少 trade_date 字段。"
            )

        result = con.execute(
            """
            SELECT DISTINCT trade_date
            FROM trading_calendar
            WHERE trade_date BETWEEN ? AND ?
            ORDER BY trade_date
            """,
            [
                start_date.date(),
                end_date.date()
            ]
        ).fetchdf()

    finally:
        con.close()

    if result.empty:
        raise RuntimeError(
            "trading_calendar 表中没有研究区间内的交易日期。"
        )

    dates = sorted({
        pd.Timestamp(item).normalize()
        for item in result["trade_date"]
        if pd.notna(item)
    })

    if len(dates) < 3:
        raise ValueError(
            "有效市场交易日不足，无法进行三阶段划分。"
        )

    # 确认数据库日历覆盖了请求区间的实际边界。
    # 这里检查的是研究区间内首尾交易日，不要求日历必须
    # 在研究起止日期当天存在交易记录（例如周末或节假日）。

    if dates[0] < start_date or dates[-1] > end_date:
        raise RuntimeError(
            "交易日历日期超出指定研究区间。"
        )

    return dates, "trading_calendar"


# ============================================================
# 4. 三阶段时间划分
# ============================================================

def split_research_period(dates: list) -> dict:
    """
    根据市场实际交易日数量均分。

    Train：因子挖掘
    Valid：验证
    Test：样本外回测

    不重叠、不遗漏。
    """

    total = len(dates)

    if total < 3:
        raise ValueError(
            "交易日数量不足，无法划分三个研究阶段。"
        )

    first_boundary = total // 3
    second_boundary = (total * 2) // 3

    segments = {
        "factor_mining": dates[:first_boundary],
        "validation": dates[first_boundary:second_boundary],
        "backtest": dates[second_boundary:],
    }

    def describe(items):

        if not items:
            raise ValueError(
                "研究阶段为空，无法生成时间区间。"
            )

        return {
            "start": items[0].strftime("%Y-%m-%d"),
            "end": items[-1].strftime("%Y-%m-%d"),
            "trading_days": len(items),
        }

    return {
        key: describe(value)
        for key, value in segments.items()
    } | {
        "total_trading_days": total,
        "method": "Equal trading-day split",
    }


# ============================================================
# 5. 检查 Qlib 实际可用字段
# ============================================================

def detect_qlib_fields(provider_dir: Path) -> list[str]:
    """
    检查 Qlib Provider 的 features 目录。

    示例：
    features/SH600000/close.day.bin
    features/SH600000/open.day.bin
    """

    features_dir = provider_dir / "features"

    if not features_dir.exists():
        return []

    fields = set()

    for path in features_dir.rglob("*.day.bin"):

        field = path.name.removesuffix(".day.bin")

        if field:
            fields.add(f"${field.lower()}")

    return sorted(fields)


# ============================================================
# 6. 构建参数
# ============================================================

def build_parameters(
    request,
    provider_dir: Path,
    layer: str,
    benchmark_code: str = DEFAULT_BENCHMARK,
) -> dict:

    provider_dir = provider_dir.expanduser().resolve()

    if not provider_dir.exists():
        raise FileNotFoundError(
            f"Qlib Provider 不存在：{provider_dir}"
        )

    # 股票池
    pool = extract_stock_pool(request)

    # A 股市场交易日历
    calendar, calendar_source = load_benchmark_calendar(
        request
    )

    # 三阶段
    periods = split_research_period(calendar)

    # 完整研究区间
    full_start = calendar[0].strftime("%Y-%m-%d")
    full_end = calendar[-1].strftime("%Y-%m-%d")

    # 数据字段
    fields = detect_qlib_fields(provider_dir)

    if not fields:
        raise RuntimeError(
            "没有在 Qlib Provider/features 中检测到日线字段。"
            "请检查转换结果。"
        )

    train = periods["factor_mining"]
    valid = periods["validation"]
    test = periods["backtest"]

    return {

        "metadata": {
            "project": "AShare_Quant",
            "generated_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "data_layer": layer.upper(),
            "calendar_source": calendar_source,
        },

        # Qlib 初始化
        "qlib_init": {
            "provider_uri": str(provider_dir),
            "region": DEFAULT_REGION,
        },

        # Qlib 数据获取
        "data": {
            "stock_pool": pool["name"],
            "stock_count": pool["stock_count"],
            "instruments": pool["stocks"],
            "start_time": full_start,
            "end_time": full_end,
            "available_fields": fields,
        },

        # Qlib 数据处理器
        "data_handler": {
            "instruments": pool["stocks"],
            "start_time": full_start,
            "end_time": full_end,
        },

        # Qlib Dataset
        "dataset": {
            "instruments": pool["stocks"],
            "segments": {
                "train": [
                    train["start"],
                    train["end"],
                ],
                "valid": [
                    valid["start"],
                    valid["end"],
                ],
                "test": [
                    test["start"],
                    test["end"],
                ],
            },
        },

        # Alpha 因子
        "alpha_factor": {
            "instruments": pool["stocks"],
            "start_time": full_start,
            "end_time": full_end,
            "fit_start_time": train["start"],
            "fit_end_time": train["end"],
        },

        # Qlib 回测
        "backtest": {
            "start_time": test["start"],
            "end_time": test["end"],
            "benchmark": benchmark_code,
        },

        # 研究阶段信息
        "research_periods": periods,

        # 股票池代码
        "stock_pool": pool,
    }


# ============================================================
# 7. 生成 Markdown
# ============================================================

def generate_markdown(data: dict) -> str:

    periods = data["research_periods"]

    lines = [
        "# Qlib Data Parameters",
        "",
        "由 AShare_Quant Pipeline 自动生成。",
        "",
        "> 本文件只记录由实际数据决定、需要填写的参数。",
        "",
        "## 1. Qlib 初始化",
        "",
        f"- URI: `{data['qlib_init']['provider_uri']}`",
        f"- Region: `{data['qlib_init']['region']}`",
        "",
        "## 2. Qlib 数据获取",
        "",
        f"- 股票池: `{data['data']['stock_pool']}`",
        f"- 股票数量: `{data['data']['stock_count']}`",
        f"- 开始日期: `{data['data']['start_time']}`",
        f"- 结束日期: `{data['data']['end_time']}`",
        f"- 可用字段: `{', '.join(data['data']['available_fields'])}`",
        "",
        "## 3. Qlib 数据处理器",
        "",
        f"- 股票池: `{data['stock_pool']['name']}`",
        f"- 开始日期: `{data['data_handler']['start_time']}`",
        f"- 结束日期: `{data['data_handler']['end_time']}`",
        "",
        "## 4. Qlib Dataset",
        "",
        "| Segment | Start | End |",
        "|---|---|---|",
    ]

    for name, key in [
        ("Train", "train"),
        ("Valid", "valid"),
        ("Test", "test"),
    ]:

        segment = data["dataset"]["segments"][key]

        lines.append(
            f"| {name} | {segment[0]} | {segment[1]} |"
        )

    lines += [
        "",
        "## 5. Alpha 因子",
        "",
        f"- 股票池: `{data['stock_pool']['name']}`",
        f"- 数据开始: `{data['alpha_factor']['start_time']}`",
        f"- 数据结束: `{data['alpha_factor']['end_time']}`",
        f"- 拟合开始: `{data['alpha_factor']['fit_start_time']}`",
        f"- 拟合结束: `{data['alpha_factor']['fit_end_time']}`",
        "",
        "## 6. Qlib 回测",
        "",
        f"- 开始日期: `{data['backtest']['start_time']}`",
        f"- 结束日期: `{data['backtest']['end_time']}`",
        f"- 基准指数: `{data['backtest']['benchmark']}`",
        "",
        "## 7. 研究阶段划分",
        "",
        "| 阶段 | 开始 | 结束 | 交易日 |",
        "|---|---|---|---:|",
    ]

    for name, key in [
        ("因子挖掘", "factor_mining"),
        ("验证", "validation"),
        ("样本外回测", "backtest"),
    ]:

        item = periods[key]

        lines.append(
            f"| {name} | {item['start']} | "
            f"{item['end']} | {item['trading_days']} |"
        )

    lines += [
        "",
        "## 8. 数据说明",
        "",
        f"- 数据层：`{data['metadata']['data_layer']}`",
        f"- 日历来源：`{data['metadata']['calendar_source']}`",
        f"- Provider：`{data['qlib_init']['provider_uri']}`",
        f"- 股票池代码数量：`{data['stock_pool']['stock_count']}`",
        "",
        "注意：自定义股票池需要在 Qlib 中建立对应的 instruments 定义。",
        "本导出器只提供证券代码，不自动修改 Qlib Provider。",
        "",
    ]

    return "\n".join(lines)


# ============================================================
# 8. 主导出接口
# ============================================================

def export_qlib_config(
    request,
    provider_dir: str | Path,
    layer: str,
    benchmark_code: str = DEFAULT_BENCHMARK,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Pipeline 调用接口。

    参数：
        request:
            PipelineRequest 对象

        provider_dir:
            Qlib Converter 输出目录

        layer:
            Raw / QFQ / HFQ

        benchmark_code:
            回测基准，默认 SH000300

        output_dir:
            默认项目根目录/Qlib_Data_Info/Parameter_Exports。
            每次调用自动创建独立的运行目录。
    """

    project_root = Path(__file__).resolve().parent

    if output_dir is None:
        base_output_dir = project_root / OUTPUT_DIR_NAME
    else:
        base_output_dir = Path(output_dir).expanduser().resolve()

    # 每次调用创建独立运行目录
    # 使用微秒级时间戳，降低同一秒内重复调用的命名冲突
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (
        base_output_dir
        / EXPORT_SUBDIR_NAME
        / f"Run_{run_id}"
    )

    layer = layer.upper()

    if layer not in {"RAW", "QFQ", "HFQ"}:
        raise ValueError(
            "数据层必须是 Raw、QFQ 或 HFQ。"
        )

    # 构建配置
    data = build_parameters(
        request=request,
        provider_dir=Path(provider_dir),
        layer=layer,
        benchmark_code=benchmark_code,
    )

    # 创建本次运行的独立输出目录
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = output_dir / "qlib_parameters.json"
    md_path = output_dir / "qlib_parameters.md"

    # JSON
    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # Markdown
    with open(
        md_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            generate_markdown(data)
        )

    print("\n========== Qlib 参数导出完成 ==========")

    print(f"数据层：{layer}")
    print(f"股票数量：{data['stock_pool']['stock_count']}")

    print(
        f"研究区间："
        f"{data['data']['start_time']} 至 "
        f"{data['data']['end_time']}"
    )

    print(f"交易日历来源：{data['metadata']['calendar_source']}")
    print(f"输出目录：{output_dir}")
    print(f"Markdown：{md_path}")
    print(f"JSON：{json_path}")

    print("\n研究阶段：")

    for name, key in [
        ("因子挖掘", "factor_mining"),
        ("验证", "validation"),
        ("回测", "backtest"),
    ]:

        item = data["research_periods"][key]

        print(
            f"{name}：{item['start']} 至 {item['end']} "
            f"({item['trading_days']} 个交易日)"
        )

    return data
