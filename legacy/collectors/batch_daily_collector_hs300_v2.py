import argparse
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd


# ============================================================
# 沪深300历史成分股日线采集器
# - 股票池：hs300_constituents_weekly.csv 中出现过的全部股票
# - 行情：AKShare stock_zh_a_hist_em（日线、不复权）
# - 存储：沿用 Data/Raw/Stock_Daily/{symbol}.parquet
# - 已有文件：同时检查历史起点和最新日期，自动补历史缺口及增量
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Raw" / "Stock_Daily"
LOG_DIR = BASE_DIR / "Data" / "Metadata"
LOG_FILE = LOG_DIR / "daily_collector_log.csv"

# 从尽可能早的日期请求，接口实际会从股票上市后开始返回数据。
HISTORY_START_DATE = "19900101"
END_DATE = datetime.now().strftime("%Y%m%d")

POOL_CANDIDATES = [
    BASE_DIR / "hs300_constituents_weekly.csv",
    BASE_DIR / "database" / "hs300_constituents_weekly.csv",
    BASE_DIR / "Database" / "hs300_constituents_weekly.csv",
    BASE_DIR.parent / "hs300_constituents_weekly.csv",
    BASE_DIR.parent / "database" / "hs300_constituents_weekly.csv",
    BASE_DIR.parent / "Database" / "hs300_constituents_weekly.csv",
]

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

ALLOWED_PATTERNS = (
    re.compile(r"^(600|601|603|605|688|689)\d{3}$"),
    re.compile(r"^(000|001|002|003|300|301)\d{3}$"),
)


def find_pool_file():
    for path in POOL_CANDIDATES:
        if path.exists():
            return path
    searched = "\n".join(str(p) for p in POOL_CANDIDATES)
    raise FileNotFoundError(
        "找不到 hs300_constituents_weekly.csv，已检查：\n" + searched
    )


def normalize_symbol(value):
    """兼容 sh.600000、sz.000001、600000.0 等代码格式。"""
    s = str(value).strip().lower()
    s = re.sub(r"^(sh|sz|bj)\.", "", s)
    if s.endswith(".0"):
        s = s[:-2]
    digits = re.sub(r"\D", "", s)
    if len(digits) != 6:
        return None
    if not any(p.match(digits) for p in ALLOWED_PATTERNS):
        return None
    return digits


def get_stock_list():
    pool_file = find_pool_file()
    df = pd.read_csv(pool_file, dtype=str, encoding="utf-8-sig")

    required = {"code"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"成分股文件缺少字段 {required - set(df.columns)}；"
            f"实际字段：{list(df.columns)}"
        )

    if "queryDate" in df.columns:
        df["_query_date"] = pd.to_datetime(
            df["queryDate"], errors="coerce"
        )
    else:
        df["_query_date"] = pd.NaT

    if "code_name" not in df.columns:
        df["code_name"] = ""

    df["symbol"] = df["code"].map(normalize_symbol)
    df = df.dropna(subset=["symbol"])

    # 每只股票保留在历史快照中最近出现时的名称。
    df = df.sort_values("_query_date")
    latest = df.drop_duplicates("symbol", keep="last")

    stocks = []
    for _, row in latest.iterrows():
        name = str(row["code_name"]).strip()
        if not name or name.lower() == "nan":
            name = "未知名称"
        stocks.append({"symbol": row["symbol"], "name": name})

    stocks.sort(key=lambda x: x["symbol"])
    print(f"读取历史沪深300股票池：{pool_file}")
    print(f"历史去重股票数量：{len(stocks)}")
    return stocks


def fetch_stock_daily(symbol, start_date, end_date):
    if start_date > end_date:
        return pd.DataFrame()

    df = ak.stock_zh_a_hist_em(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="",
    )

    if df is None or df.empty:
        return pd.DataFrame()

    missing = [col for col in COLUMN_MAP if col not in df.columns]
    if missing:
        raise ValueError(f"{symbol} 返回字段不完整，缺少：{missing}")

    df = df.rename(columns=COLUMN_MAP)
    keep_columns = list(COLUMN_MAP.values())
    df = df[keep_columns].copy()
    df["symbol"] = symbol

    df["trade_date"] = pd.to_datetime(
        df["trade_date"], errors="coerce"
    )

    for col in keep_columns:
        if col != "trade_date":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["trade_date"])
    df = df.drop_duplicates(
        subset=["symbol", "trade_date"], keep="last"
    )
    return df.sort_values("trade_date")


def fetch_with_retry(symbol, start_date, end_date, retries):
    for attempt in range(retries + 1):
        try:
            return fetch_stock_daily(symbol, start_date, end_date)
        except Exception as exc:
            print(f"  请求 {start_date}-{end_date} 第 {attempt + 1} 次失败：{exc}")
            if attempt < retries:
                wait = 2 ** (attempt + 1)
                print(f"  {wait} 秒后重试")
                time.sleep(wait)
    raise RuntimeError(
        f"{symbol} 请求区间 {start_date}-{end_date} 超过最大重试次数"
    )


def get_fetch_ranges(file_path):
    """
    返回需要请求的区间：
    1. 新文件：从 1990-01-01 拉到今天；
    2. 已有文件：若最早日期晚于历史起点，补最早日期之前的历史；
    3. 已有文件：从最新日期前 5 天回补至今天，处理近期修订/遗漏。
    """
    if not file_path.exists():
        return [(HISTORY_START_DATE, END_DATE)]

    old_df = pd.read_parquet(file_path)
    if old_df.empty:
        return [(HISTORY_START_DATE, END_DATE)]

    dates = pd.to_datetime(old_df["trade_date"], errors="coerce").dropna()
    if dates.empty:
        return [(HISTORY_START_DATE, END_DATE)]

    earliest = dates.min().normalize()
    latest = dates.max().normalize()

    ranges = []

    history_start = pd.to_datetime(HISTORY_START_DATE)
    if earliest > history_start:
        backfill_end = (earliest - timedelta(days=1)).strftime("%Y%m%d")
        ranges.append((HISTORY_START_DATE, backfill_end))

    update_start = max(
        history_start,
        latest - timedelta(days=5)
    ).strftime("%Y%m%d")

    if update_start <= END_DATE:
        ranges.append((update_start, END_DATE))

    # 避免极少数情况下出现完全相同的请求区间。
    unique_ranges = []
    seen = set()
    for item in ranges:
        if item[0] <= item[1] and item not in seen:
            unique_ranges.append(item)
            seen.add(item)
    return unique_ranges


def save_data(df, file_path):
    if df.empty:
        if file_path.exists():
            return len(pd.read_parquet(file_path))
        return 0

    if file_path.exists():
        old_df = pd.read_parquet(file_path)
        df = pd.concat([old_df, df], ignore_index=True)

    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["trade_date"])
    df = df.drop_duplicates(
        subset=["symbol", "trade_date"], keep="last"
    )
    df = df.sort_values("trade_date")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = file_path.with_suffix(".tmp.parquet")
    df.to_parquet(temp_path, index=False, compression="snappy")
    os.replace(temp_path, file_path)
    return len(df)


def write_log(symbol, name, status, row_count, message=""):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = pd.DataFrame([{
        "symbol": symbol,
        "name": name,
        "status": status,
        "row_count": row_count,
        "message": str(message),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }])

    if LOG_FILE.exists():
        record.to_csv(
            LOG_FILE, mode="a", header=False, index=False,
            encoding="utf-8-sig"
        )
    else:
        record.to_csv(
            LOG_FILE, index=False, encoding="utf-8-sig"
        )


def main():
    parser = argparse.ArgumentParser(
        description="沪深300历史成分股日线采集器"
    )
    parser.add_argument(
        "--limit", type=int, default=20,
        help="采集股票数量，0 表示全部（默认 20）"
    )
    parser.add_argument(
        "--delay", type=float, default=0.8,
        help="每只股票请求间隔，单位秒"
    )
    parser.add_argument(
        "--retries", type=int, default=3,
        help="每个请求区间失败后的重试次数"
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stocks = get_stock_list()
    if args.limit > 0:
        stocks = stocks[:args.limit]

    print("=" * 60)
    print("沪深300历史成分股日线采集器")
    print("股票池：历史沪深300去重成分股")
    print(f"本次股票数量：{len(stocks)}")
    print(f"历史请求起点：{HISTORY_START_DATE}（接口从实际上市日返回）")
    print(f"结束日期：{END_DATE}")
    print(f"数据目录：{DATA_DIR}")
    print("=" * 60)

    success_count = 0
    empty_count = 0
    failure_count = 0
    skipped_count = 0

    for i, stock in enumerate(stocks, start=1):
        symbol = stock["symbol"]
        name = stock["name"]
        file_path = DATA_DIR / f"{symbol}.parquet"

        print(f"\n[{i}/{len(stocks)}] {symbol} {name}")

        try:
            ranges = get_fetch_ranges(file_path)
            if not ranges:
                print("  数据已覆盖历史起点且已更新，跳过")
                skipped_count += 1
                continue

            all_new = []
            for start_date, end_date in ranges:
                print(f"  采集区间：{start_date} - {end_date}")
                part = fetch_with_retry(
                    symbol, start_date, end_date, args.retries
                )
                if not part.empty:
                    all_new.append(part)
                    print(f"  返回 {len(part)} 条")
                else:
                    print("  该区间无数据（可能早于上市日期或停牌）")

            if all_new:
                new_df = pd.concat(all_new, ignore_index=True)
                row_count = save_data(new_df, file_path)
                print(f"  保存完成，文件累计 {row_count} 条记录")
                write_log(
                    symbol, name, "SUCCESS", len(new_df),
                    f"请求区间：{ranges}"
                )
                success_count += 1
            else:
                print("  所有请求区间均无数据")
                write_log(
                    symbol, name, "EMPTY", 0,
                    f"请求区间：{ranges}；接口未返回数据"
                )
                empty_count += 1

        except Exception as exc:
            print(f"  采集失败：{exc}")
            write_log(symbol, name, "FAILED", 0, str(exc))
            failure_count += 1

        time.sleep(args.delay)

    print("\n" + "=" * 60)
    print("采集任务结束")
    print(f"成功：{success_count}")
    print(f"无数据：{empty_count}")
    print(f"失败：{failure_count}")
    print(f"跳过：{skipped_count}")
    print(f"日志位置：{LOG_FILE}")
    print(f"行情目录：{DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
