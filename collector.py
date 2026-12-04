
"""
collector.py
A股日线行情采集模块

数据流程：
universe.py -> 股票池
database.py -> 上市/退市日期及采集日志
AKShare -> 日线行情
Parquet -> Data/{Raw,QFQ,HFQ}/Stock_Daily

支持：
1. 历史补齐 + 增量更新
2. 仅增量更新
3. 上市日期、退市日期动态匹配
4. 请求失败自动重试
5. Parquet 安全合并与原子替换
6. CSV 和 DuckDB 双重采集日志

每次运行只采集一种复权方式；目录、CSV 日志和 DuckDB dataset 由
config 的映射统一确定，防止不同复权数据混写。
"""

import argparse
import os
import time
from datetime import datetime, timedelta, date
from pathlib import Path

import akshare as ak
import pandas as pd

import config
import universe
import database


# ============================================================
# 1. 字段映射与基础配置
# ============================================================

COLUMN_MAP = {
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

REQUIRED_API_COLUMNS = [
    "日期",
    "开盘",
    "收盘",
    "最高",
    "最低",
    "成交量",
    "成交额",
]

OUTPUT_COLUMNS = [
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
    "adjust",
]


# ============================================================
# 2. 日期处理
# ============================================================

def parse_date(value):
    """将数据库中的日期转换为 date 对象。"""

    if value is None or pd.isna(value):
        return None

    try:
        return pd.to_datetime(value).date()
    except Exception:
        return None


def get_research_dates():
    """
    获取研究区间。

    RESEARCH_END_DATE = 'auto' 时使用当前日期。
    """

    start = pd.to_datetime(
        config.RESEARCH_START_DATE
    ).date()

    if str(config.RESEARCH_END_DATE).lower() == "auto":
        end = datetime.now().date()
    else:
        end = pd.to_datetime(
            config.RESEARCH_END_DATE
        ).date()

    if start > end:
        raise ValueError("研究起始日期不能晚于结束日期。")

    return start, end


def format_date(value):
    """将 date 转换为 AKShare 所需的 YYYYMMDD 格式。"""

    return value.strftime("%Y%m%d")


# ============================================================
# 3. 获取股票元数据
# ============================================================

def load_stock_metadata():
    """
    从 DuckDB 读取股票上市日期和退市日期。

    返回：
    {
        '600519': {
            'name': '贵州茅台',
            'list_date': date,
            'delist_date': date
        }
    }
    """

    con = database.get_connection(read_only=True)

    try:
        df = con.execute("""
            SELECT
                symbol,
                name,
                list_date,
                delist_date
            FROM stock_basic
        """).fetchdf()

    finally:
        con.close()

    metadata = {}

    for _, row in df.iterrows():

        symbol = str(row["symbol"]).zfill(6)

        metadata[symbol] = {
            "name": row["name"],
            "list_date": parse_date(row["list_date"]),
            "delist_date": parse_date(row["delist_date"]),
        }

    return metadata


def get_stock_date_range(symbol, metadata, research_dates=None):
    """
    动态计算单只股票的有效研究区间：

    start = max(研究起点, 上市日期)
    end   = min(研究终点, 退市日期)

    上市或退市日期缺失时使用研究区间边界。
    """

    research_start, research_end = research_dates or get_research_dates()

    info = metadata.get(symbol, {})

    listing_date = (
        info.get("list_date") or research_start
    )

    delisting_date = (
        info.get("delist_date") or research_end
    )

    start_date = max(
        research_start,
        listing_date
    )

    end_date = min(
        research_end,
        delisting_date
    )

    if start_date > end_date:
        return None, None

    return start_date, end_date


# ============================================================
# 4. 获取单只股票日线行情
# ============================================================

def fetch_stock_daily(symbol, start_date, end_date, adjust):
    """
    调用 AKShare 获取单只股票日线行情。

    参数：
    symbol: 六位股票代码
    start_date: YYYYMMDD
    end_date: YYYYMMDD

    返回统一字段格式的 DataFrame。
    """

    if start_date > end_date:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # 在请求之前校验，而不是让无效参数落入 AKShare 的 KeyError。
    config.get_adjustment_paths(adjust)

    api_name = config.DAILY_API_NAME
    api_function = getattr(ak, api_name, None)

    if api_function is None:
        raise AttributeError(
            f"当前 AKShare 不存在接口：{api_name}"
        )

    df = api_function(
        symbol=symbol,
        period=config.DAILY_PERIOD,
        start_date=start_date,
        end_date=end_date,
        adjust=adjust,
    )

    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    missing = [
        col for col in REQUIRED_API_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{symbol} 返回字段不完整，缺少：{missing}"
        )

    # 中文字段转换为英文
    df = df.rename(columns=COLUMN_MAP)

    # 统一输出字段
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[OUTPUT_COLUMNS].copy()

    df["symbol"] = symbol
    df["adjust"] = adjust

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce"
    )

    numeric_columns = [
        col for col in OUTPUT_COLUMNS
        if col not in ("trade_date", "symbol", "adjust")
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=["trade_date"])

    df = df.drop_duplicates(
        subset=["symbol", "trade_date"],
        keep="last"
    )

    df = df.sort_values("trade_date")

    return df.reset_index(drop=True)


# ============================================================
# 5. 请求失败重试
# ============================================================

def fetch_with_retry(
    symbol,
    start_date,
    end_date,
    adjust,
):
    """请求失败后按指数退避策略重试。"""

    retries = config.MAX_RETRIES

    for attempt in range(retries + 1):

        try:

            return fetch_stock_daily(
                symbol,
                start_date,
                end_date,
                adjust,
            )

        except Exception as exc:

            print(
                f"  请求失败 [{attempt + 1}/{retries + 1}]："
                f"{exc}"
            )

            if attempt >= retries:
                raise

            wait_seconds = (
                config.RETRY_BASE_SECONDS * (2 ** attempt)
            )

            print(f"  {wait_seconds} 秒后重试")

            time.sleep(wait_seconds)


# ============================================================
# 6. 判断需要采集的日期区间
# ============================================================

def get_fetch_ranges(
    symbol,
    file_path,
    metadata,
    strategy,
    research_dates=None,
):
    """
    根据采集策略和已有 Parquet 数据确定采集区间。

    策略 1：
    历史补齐 + 增量更新。

    策略 2：
    仅增量更新，不为没有历史文件的股票启动完整采集。
    """

    effective_start, effective_end = (
        get_stock_date_range(symbol, metadata, research_dates)
    )

    if effective_start is None:
        return [], "OUT_OF_RESEARCH_RANGE"

    ranges = []

    file_exists = file_path.exists()

    if not file_exists:

        if not strategy.backfill_history:
            return [], "NO_EXISTING_DATA"

        ranges.append((
            effective_start,
            effective_end
        ))

        return ranges, "NEW_FILE"

    # 已有文件必须能正常读取。
    # 读取失败时直接报错，不能擅自重新采集覆盖。
    old_df = pd.read_parquet(file_path)

    if old_df.empty:

        if strategy.backfill_history:
            ranges.append((
                effective_start,
                effective_end
            ))
            return ranges, "EMPTY_EXISTING_FILE"

        return [], "EMPTY_EXISTING_FILE"

    if "trade_date" not in old_df.columns:
        raise ValueError(
            f"已有文件缺少 trade_date 字段：{file_path}"
        )

    dates = pd.to_datetime(
        old_df["trade_date"],
        errors="coerce"
    ).dropna()

    if dates.empty:
        raise ValueError(
            f"已有文件没有有效交易日期：{file_path}"
        )

    earliest = dates.min().date()
    latest = dates.max().date()

    # 历史补齐
    if strategy.backfill_history and earliest > effective_start:

        backfill_end = earliest - timedelta(days=1)

        if effective_start <= backfill_end:

            ranges.append((
                effective_start,
                backfill_end
            ))

    # 增量更新：向前回溯若干自然日，处理近期修订和遗漏
    if strategy.update_recent:

        overlap_days = config.UPDATE_OVERLAP_DAYS

        update_start = max(
            effective_start,
            latest - timedelta(days=overlap_days)
        )

        if update_start <= effective_end:

            ranges.append((
                update_start,
                effective_end
            ))

    # 去重、过滤无效区间
    unique_ranges = []
    seen = set()

    for start, end in ranges:

        key = (start, end)

        if start <= end and key not in seen:

            unique_ranges.append(key)
            seen.add(key)

    return unique_ranges, "EXISTING_FILE"


# ============================================================
# 7. 合并并安全保存 Parquet
# ============================================================

def save_data(df, file_path, symbol, adjust):
    """
    将新数据与已有数据合并。

    同一股票、同一交易日期：
    新采集的数据优先。

    使用临时文件写入成功后再替换正式文件。
    """

    data_dir, _, _ = config.get_adjustment_paths(adjust)
    if file_path.resolve().parent != data_dir.resolve():
        raise ValueError(
            f"复权方式 {adjust!r} 只能写入 {data_dir}，"
            f"不能写入 {file_path.parent}"
        )

    if df.empty:

        if file_path.exists():
            return len(pd.read_parquet(file_path))

        return 0

    if file_path.exists():

        old_df = pd.read_parquet(file_path)

        if "trade_date" not in old_df.columns:
            raise ValueError(
                f"已有文件缺少 trade_date：{file_path}"
            )

        if "symbol" not in old_df.columns:
            old_df["symbol"] = symbol

        # 旧文件没有该字段时，按其所属目录的既有语义补上标签；一旦文件
        # 已带标签，任何不同复权方式都拒绝合并，绝不静默混写。
        if "adjust" not in old_df.columns:
            old_df["adjust"] = adjust
        else:
            existing_adjusts = set(
                old_df["adjust"].dropna().astype(str).unique()
            )
            if existing_adjusts and existing_adjusts != {adjust}:
                raise ValueError(
                    f"已有文件复权方式 {sorted(existing_adjusts)} 与 "
                    f"本次请求 {adjust!r} 不一致：{file_path}"
                )
            old_df["adjust"] = adjust

        df = pd.concat(
            [old_df, df],
            ignore_index=True,
            sort=False
        )

    else:
        df = df.copy()

    df["adjust"] = adjust

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce"
    )

    df = df.dropna(subset=["trade_date"])

    df["symbol"] = df["symbol"].fillna(symbol).astype(str)

    # 新数据在后，因此 keep='last' 保留新数据
    df = df.drop_duplicates(
        subset=["symbol", "trade_date"],
        keep="last"
    )

    df = df.sort_values(
        ["symbol", "trade_date"]
    )

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = file_path.with_name(
        file_path.stem + ".tmp.parquet"
    )

    try:

        df.to_parquet(
            temp_path,
            index=False,
            compression="snappy"
        )

        # 临时文件完整写入后才替换原文件
        os.replace(temp_path, file_path)

    finally:

        if temp_path.exists():
            temp_path.unlink()

    return len(df)


# ============================================================
# 8. 采集日志
# ============================================================

def write_csv_log(
    symbol,
    name,
    status,
    row_count,
    log_file,
    message="",
):
    """向 CSV 采集日志追加记录。"""

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    record = pd.DataFrame([{
        "symbol": symbol,
        "name": name,
        "status": status,
        "row_count": row_count,
        "message": str(message),
        "created_at": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
    }])

    if log_file.exists():

        record.to_csv(
            log_file,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8-sig"
        )

    else:

        record.to_csv(
            log_file,
            index=False,
            encoding="utf-8-sig"
        )


def write_ingestion_log(
    symbol,
    start_date,
    end_date,
    status,
    row_count,
    dataset,
    message="",
):
    """将采集结果同步写入 DuckDB。"""

    try:

        database.log_ingestion(
            dataset=dataset,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            status=status,
            row_count=row_count,
            message=message,
        )

    except Exception as exc:

        print(f"  DuckDB 日志写入失败：{exc}")


# ============================================================
# 9. 单只股票采集流程
# ============================================================

def collect_one_stock(
    stock,
    metadata,
    strategy,
    adjust,
    research_dates=None,
):
    """执行单只股票的完整采集任务。"""

    symbol = stock["symbol"]
    name = stock.get("name", "未知名称")

    data_dir, log_file, dataset = config.get_adjustment_paths(adjust)
    file_path = data_dir / f"{symbol}.parquet"

    print(f"\n{symbol} {name}")

    ranges, range_status = get_fetch_ranges(
        symbol,
        file_path,
        metadata,
        strategy,
        research_dates,
    )

    if not ranges:

        print(f"  跳过：{range_status}")

        return {
            "status": "SKIPPED",
            "row_count": 0,
            "message": range_status,
        }

    all_new_data = []

    requested_ranges = []

    for start, end in ranges:

        start_str = format_date(start)
        end_str = format_date(end)

        print(
            f"  采集区间：{start_str} - {end_str}"
        )

        requested_ranges.append(
            (start, end)
        )

        df = fetch_with_retry(
            symbol,
            start_str,
            end_str,
            adjust,
        )

        if not df.empty:

            all_new_data.append(df)

            print(f"  获取记录：{len(df)}")

        else:

            print("  当前区间没有返回数据")

    if all_new_data:

        new_df = pd.concat(
            all_new_data,
            ignore_index=True
        )
        new_row_count = len(new_df)

        total_rows = save_data(
            new_df,
            file_path,
            symbol,
            adjust,
        )

        print(f"  文件累计记录：{total_rows}")

        status = "SUCCESS"

        message = (
            f"请求区间：{requested_ranges}；"
            f"本次获取：{new_row_count} 条"
        )

    else:

        total_rows = 0
        new_row_count = 0

        if file_path.exists():
            total_rows = len(
                pd.read_parquet(file_path)
            )

        status = "EMPTY"

        message = (
            f"请求区间：{requested_ranges}；"
            "接口没有返回新数据"
        )

        print("  没有获取到新数据")

    # CSV 日志
    write_csv_log(
        symbol,
        name,
        status,
        new_row_count,
        log_file,
        message,
    )

    # DuckDB 日志
    for start, end in requested_ranges:

        write_ingestion_log(
            symbol,
            start,
            end,
            status,
            new_row_count,
            dataset,
            message,
        )

    return {
        "status": status,
        "row_count": new_row_count,
        "message": message,
    }


# ============================================================
# 10. 主采集流程
# ============================================================

def collect_stocks(stocks, research_start, research_end, adjust, strategy_code=1, delay=0):
    """Collect a confirmed stock pool without invoking the legacy prompts.

    Existing CLI behaviour remains in :func:`main`.  The pipeline calls this
    entry point only after the user has explicitly agreed to collection.
    """
    if adjust not in config.ADJUST_OPTIONS:
        raise ValueError(f"不支持的复权方式：{adjust!r}")
    if research_start > research_end:
        raise ValueError("研究起始日期不能晚于结束日期。")
    if delay < 0:
        raise ValueError("delay 不能小于 0")
    config.ensure_project_directories()
    metadata = load_stock_metadata()
    strategy = config.get_collection_strategy(strategy_code)
    data_dir, log_file, dataset = config.get_adjustment_paths(adjust)
    normalized = {}
    for stock in stocks:
        symbol = universe.normalize_symbol(stock["symbol"])
        if symbol:
            normalized[symbol] = {"symbol": symbol, "name": stock.get("name", "未知名称")}
    results = {"SUCCESS": 0, "EMPTY": 0, "FAILED": 0, "SKIPPED": 0}
    outcomes = {}
    ordered_stocks = sorted(normalized.values(), key=lambda item: item["symbol"])
    for index, stock in enumerate(ordered_stocks, start=1):
        print(f"\n[{index}/{len(ordered_stocks)}] {stock['symbol']} {stock['name']}")
        try:
            result = collect_one_stock(stock, metadata, strategy, adjust, (research_start, research_end))
            results[result["status"]] += 1
            outcomes[stock["symbol"]] = result
        except Exception as exc:
            results["FAILED"] += 1
            result = {"status": "FAILED", "row_count": 0, "message": str(exc)}
            outcomes[stock["symbol"]] = result
            write_csv_log(stock["symbol"], stock["name"], "FAILED", 0, log_file, str(exc))
            write_ingestion_log(stock["symbol"], None, None, "FAILED", 0, dataset, str(exc))
        if delay:
            time.sleep(delay)
    # Keep the historical aggregate counters for callers, but also expose the
    # per-symbol terminal result so an orchestrator can distinguish a source
    # that returned no data from a repair it still has permission to attempt.
    return {**results, "outcomes": outcomes}

def main():

    parser = argparse.ArgumentParser(
        description="A股日线行情采集器"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=config.DEFAULT_STOCK_LIMIT,
        help="采集股票数量，0 表示全部",
    )

    parser.add_argument(
        "--adjust",
        choices=tuple(config.ADJUST_OPTIONS),
        default=config.DEFAULT_ADJUST,
        help="复权方式：空字符串=不复权，qfq=前复权，hfq=后复权",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=config.REQUEST_DELAY_SECONDS,
        help="股票之间的请求间隔（秒）",
    )

    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit 不能小于 0")

    if args.delay < 0:
        raise ValueError("--delay 不能小于 0")

    config.ensure_project_directories()
    data_dir, log_file, dataset = config.get_adjustment_paths(args.adjust)

    # --------------------------------------------------------
    # 选择股票池
    # --------------------------------------------------------

    print("\n请选择本次采集的股票池：")

    stocks = universe.select_universe_interactive()

    if not stocks:
        raise RuntimeError("股票池为空，终止采集。")

    # 统一股票代码并去重
    normalized = {}

    for stock in stocks:

        symbol = universe.normalize_symbol(
            stock["symbol"]
        )

        if symbol:
            normalized[symbol] = {
                "symbol": symbol,
                "name": stock.get("name", "未知名称"),
            }

    stocks = sorted(
        normalized.values(),
        key=lambda x: x["symbol"]
    )

    if args.limit > 0:
        stocks = stocks[:args.limit]

    # --------------------------------------------------------
    # 选择采集策略
    # --------------------------------------------------------

    print("\n请选择采集策略：")
    print("1. 历史补齐 + 增量更新")
    print("2. 仅增量更新")

    strategy_choice = input(
        f"请输入编号（默认 {config.DEFAULT_COLLECTION_STRATEGY}）："
    ).strip()

    if not strategy_choice:
        strategy_choice = str(
            config.DEFAULT_COLLECTION_STRATEGY
        )

    if strategy_choice not in ("1", "2"):
        raise ValueError("无效的采集策略编号。")

    strategy = config.get_collection_strategy(
        int(strategy_choice)
    )

    # --------------------------------------------------------
    # 读取元数据
    # --------------------------------------------------------

    metadata = load_stock_metadata()

    research_start, research_end = get_research_dates()

    print("\n" + "=" * 60)
    print("A股日线行情采集器")
    print("=" * 60)

    print(f"股票数量：{len(stocks)}")
    print(f"研究起点：{research_start}")
    print(f"研究终点：{research_end}")
    print(f"采集策略：{strategy.name}")
    print(f"数据接口：{config.DAILY_API_NAME}")
    print(f"复权方式：{config.ADJUST_OPTIONS[args.adjust]}")
    print(f"数据目录：{data_dir}")
    print(f"日志文件：{log_file}")

    print("=" * 60)

    # --------------------------------------------------------
    # 开始采集
    # --------------------------------------------------------

    results = {
        "SUCCESS": 0,
        "EMPTY": 0,
        "FAILED": 0,
        "SKIPPED": 0,
    }

    for index, stock in enumerate(stocks, start=1):

        print(
            f"\n[{index}/{len(stocks)}]"
        )

        symbol = stock["symbol"]
        name = stock["name"]

        try:

            result = collect_one_stock(
                stock,
                metadata,
                strategy,
                args.adjust,
            )

            results[result["status"]] += 1

        except KeyboardInterrupt:

            print("\n用户中断采集。")
            break

        except Exception as exc:

            print(f"  采集失败：{exc}")

            results["FAILED"] += 1

            try:

                write_csv_log(
                    symbol,
                    name,
                    "FAILED",
                    0,
                    log_file,
                    str(exc),
                )

                write_ingestion_log(
                    symbol,
                    None,
                    None,
                    "FAILED",
                    0,
                    dataset,
                    str(exc),
                )

            except Exception as log_exc:

                print(f"  失败日志写入异常：{log_exc}")

        time.sleep(args.delay)

    # --------------------------------------------------------
    # 汇总
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("采集任务结束")
    print("=" * 60)

    print(f"成功：{results['SUCCESS']}")
    print(f"无新数据：{results['EMPTY']}")
    print(f"失败：{results['FAILED']}")
    print(f"跳过：{results['SKIPPED']}")

    print(f"\n行情目录：{data_dir}")
    print(f"采集日志：{log_file}")

    print("=" * 60)


if __name__ == "__main__":
    main()
