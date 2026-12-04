import argparse
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd


# =========================
# 基础配置
# =========================

BASE_DIR = Path(__file__).resolve().parent

# 保留原采集器的数据输出结构
DATA_DIR = BASE_DIR / "Data" / "Raw" / "Stock_Daily"
LOG_DIR = BASE_DIR / "Data" / "Metadata"
LOG_FILE = LOG_DIR / "daily_collector_log.csv"

START_DATE = "20150101"
END_DATE = datetime.now().strftime("%Y%m%d")

# 历史沪深300成分股池文件。
# 兼容脚本和 CSV 放在同一目录，或 CSV 放在 database/Database 子目录的情况。
POOL_CANDIDATES = [
    BASE_DIR / "hs300_constituents_weekly.csv",
    BASE_DIR / "database" / "hs300_constituents_weekly.csv",
    BASE_DIR / "Database" / "hs300_constituents_weekly.csv",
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


def find_pool_file():
    for path in POOL_CANDIDATES:
        if path.exists():
            return path

    searched = "\n".join(str(p) for p in POOL_CANDIDATES)
    raise FileNotFoundError(
        "找不到 hs300_constituents_weekly.csv。已检查以下位置：\n"
        f"{searched}\n"
        "请将股票池 CSV 放在脚本同目录或 database/Database 子目录。"
    )


# =========================
# 获取历史沪深300去重股票列表
# =========================

def normalize_stock_code(raw_code):
    """将 sh.600000 / sz.000001 转换为 AKShare 所需的六位代码。"""
    symbol = str(raw_code).strip()

    if not symbol or symbol.lower() == "nan":
        return None

    if "." in symbol:
        prefix, suffix = symbol.split(".", 1)
        if prefix.lower() in ("sh", "sz", "bj"):
            symbol = suffix

    if symbol.endswith(".0"):
        symbol = symbol[:-2]

    symbol = symbol.zfill(6)

    if not re.fullmatch(r"\d{6}", symbol):
        return None

    # 本采集器只使用沪深 A 股历史成分股
    if not re.match(r"^(600|601|603|605|688|689|000|001|002|003|300|301)\d{3}$", symbol):
        return None

    return symbol


def get_stock_list():
    pool_file = find_pool_file()
    print(f"读取历史沪深300股票池：{pool_file}")

    # 统一按字符串读取，避免代码前导零丢失
    df = pd.read_csv(pool_file, dtype=str, encoding="utf-8-sig")

    required = {"queryDate", "code"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"股票池文件缺少字段：{sorted(missing)}")

    if "code_name" not in df.columns:
        df["code_name"] = ""

    df["queryDate"] = pd.to_datetime(df["queryDate"], errors="coerce")
    df["symbol"] = df["code"].apply(normalize_stock_code)
    df["name"] = df["code_name"].fillna("").astype(str).str.strip()

    df = df.dropna(subset=["queryDate", "symbol"])

    # 同一股票取历史快照中最近一次出现的名称
    df = df.sort_values("queryDate")
    latest = df.drop_duplicates(subset=["symbol"], keep="last")

    stocks = []
    for _, row in latest.iterrows():
        stocks.append({
            "symbol": row["symbol"],
            "name": row["name"] or row["symbol"],
        })

    stocks.sort(key=lambda x: x["symbol"])

    if not stocks:
        raise ValueError("股票池文件中没有识别到有效沪深 A 股代码。")

    print(f"历史去重股票数量：{len(stocks)}")
    return stocks


# =========================
# 获取单只股票日线
# =========================

def fetch_stock_daily(symbol, start_date, end_date):
    df = ak.stock_zh_a_hist_em(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust=""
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
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")

    numeric_columns = [
        col for col in keep_columns if col != "trade_date"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["trade_date"])
    df = df.drop_duplicates(subset=["symbol", "trade_date"])

    return df.sort_values("trade_date")


# =========================
# 读取已有数据，确定增量起点
# =========================

def get_update_start(file_path):
    if not file_path.exists():
        return START_DATE

    try:
        old_df = pd.read_parquet(file_path)

        if old_df.empty:
            return START_DATE

        latest_date = pd.to_datetime(old_df["trade_date"]).max()
        update_start = latest_date - timedelta(days=5)

        return max(START_DATE, update_start.strftime("%Y%m%d"))

    except Exception as e:
        print(f"  读取已有文件失败，将重新采集：{e}")
        return START_DATE


# =========================
# 保存数据
# =========================

def save_data(df, file_path):
    if df.empty:
        return 0

    if file_path.exists():
        old_df = pd.read_parquet(file_path)
        df = pd.concat([old_df, df], ignore_index=True)

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.drop_duplicates(
        subset=["symbol", "trade_date"],
        keep="last"
    )
    df = df.sort_values("trade_date")

    temp_path = file_path.with_suffix(".tmp.parquet")
    df.to_parquet(
        temp_path,
        index=False,
        compression="snappy"
    )
    os.replace(temp_path, file_path)

    return len(df)


# =========================
# 日志记录
# =========================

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
            LOG_FILE,
            mode="a",
            header=False,
            index=False,
            encoding="utf-8-sig"
        )
    else:
        record.to_csv(
            LOG_FILE,
            index=False,
            encoding="utf-8-sig"
        )


# =========================
# 主采集流程
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="沪深300历史成分股日线批量采集器"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="采集股票数量，0 表示全部；默认 20 只用于测试"
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="每只股票请求间隔，单位秒"
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="失败重试次数"
    )

    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stocks = get_stock_list()

    if args.limit > 0:
        stocks = stocks[:args.limit]

    total = len(stocks)

    print("=" * 55)
    print("沪深300历史成分股日线采集器")
    print(f"股票池：历史沪深300去重成分股")
    print(f"股票数量：{total}")
    print(f"历史起始日期：{START_DATE}")
    print(f"结束日期：{END_DATE}")
    print(f"行情接口：AKShare stock_zh_a_hist_em")
    print(f"数据目录：{DATA_DIR}")
    print("=" * 55)

    success_count = 0
    failure_count = 0
    empty_count = 0
    skipped_count = 0

    for i, stock in enumerate(stocks, start=1):
        symbol = stock["symbol"]
        name = stock["name"]
        file_path = DATA_DIR / f"{symbol}.parquet"

        print(f"\n[{i}/{total}] {symbol} {name}")

        start_date = get_update_start(file_path)
        print(f"  采集区间：{start_date} - {END_DATE}")

        if start_date > END_DATE:
            print("  已是最新数据，跳过")
            skipped_count += 1
            continue

        completed = False

        for attempt in range(args.retries + 1):
            try:
                df = fetch_stock_daily(symbol, start_date, END_DATE)

                if df.empty:
                    print("  接口没有返回数据")
                    write_log(symbol, name, "EMPTY", 0, "接口未返回数据")
                    empty_count += 1
                    completed = True
                    break

                row_count = save_data(df, file_path)

                print(f"  成功，文件累计 {row_count} 条记录")
                write_log(symbol, name, "SUCCESS", len(df), "")

                success_count += 1
                completed = True
                break

            except Exception as e:
                print(f"  第 {attempt + 1} 次请求失败：{e}")

                if attempt < args.retries:
                    wait_time = 2 ** (attempt + 1)
                    print(f"  {wait_time} 秒后重试")
                    time.sleep(wait_time)

        if not completed:
            failure_count += 1
            write_log(symbol, name, "FAILED", 0, "超过最大重试次数")

        time.sleep(args.delay)

    print("\n" + "=" * 55)
    print("采集任务结束")
    print(f"成功：{success_count}")
    print(f"无数据：{empty_count}")
    print(f"失败：{failure_count}")
    print(f"已跳过：{skipped_count}")
    print(f"日志位置：{LOG_FILE}")
    print(f"行情目录：{DATA_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()
