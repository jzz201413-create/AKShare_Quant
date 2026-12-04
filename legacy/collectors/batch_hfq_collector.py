
import argparse
import time
import traceback
from pathlib import Path
from datetime import datetime

import akshare as ak
import pandas as pd


# =====================================================
# AShare_Quant - 后复权日线数据采集器
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "Data" / "Raw" / "Stock_Daily"
HFQ_DIR = BASE_DIR / "Data" / "HFQ" / "Stock_Daily"
LOG_DIR = BASE_DIR / "Data" / "Metadata"

LOG_FILE = LOG_DIR / "hfq_collector_log.csv"

MAX_RETRIES = 3
REQUEST_INTERVAL = 1.0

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
]

REQUIRED_COLUMNS = [
    "trade_date",
    "open",
    "close",
    "high",
    "low",
    "volume",
]


def load_log():
    if LOG_FILE.exists():
        return pd.read_csv(
            LOG_FILE,
            dtype={"symbol": str}
        )
    return pd.DataFrame()


def save_log(records):
    pd.DataFrame(records).to_csv(
        LOG_FILE,
        index=False,
        encoding="utf-8-sig"
    )


def get_stock_list():
    files = sorted(RAW_DIR.glob("*.parquet"))

    stocks = []

    for file in files:
        symbol = file.stem

        if len(symbol) != 6 or not symbol.isdigit():
            continue

        stocks.append({
            "symbol": symbol,
            "raw_file": file
        })

    return stocks


def get_date_range(raw_file):
    df = pd.read_parquet(
        raw_file,
        columns=["trade_date"]
    )

    dates = pd.to_datetime(
        df["trade_date"],
        errors="coerce"
    ).dropna()

    if dates.empty:
        raise ValueError("原始数据没有有效交易日期")

    start_date = dates.min().strftime("%Y%m%d")
    end_date = dates.max().strftime("%Y%m%d")

    return start_date, end_date


def fetch_hfq(symbol, start_date, end_date):

    df = ak.stock_zh_a_hist_em(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="hfq"
    )

    if df is None or df.empty:
        raise ValueError("AKShare 未返回后复权数据")

    df = df.rename(columns=COLUMN_MAP)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}，实际字段：{df.columns.tolist()}"
        )

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce"
    )

    numeric_columns = [
        "open", "close", "high", "low",
        "volume", "amount", "amplitude",
        "change_pct", "change_amount", "turnover"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )
        else:
            df[col] = float("nan")

    df["symbol"] = symbol

    # 日期范围对齐
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    df = df[
        (df["trade_date"] >= start) &
        (df["trade_date"] <= end)
    ]

    # 排序和去重
    df = df.dropna(subset=["trade_date"])
    df = df.drop_duplicates(
        subset=["trade_date"],
        keep="last"
    )

    df = df.sort_values("trade_date")

    df = df[OUTPUT_COLUMNS].reset_index(drop=True)

    if df.empty:
        raise ValueError("日期过滤后没有有效数据")

    return df


def collect_one(stock, overwrite=False):

    symbol = stock["symbol"]
    raw_file = stock["raw_file"]

    output_file = HFQ_DIR / f"{symbol}.parquet"

    if output_file.exists() and not overwrite:
        return {
            "symbol": symbol,
            "status": "SKIPPED",
            "row_count": 0,
            "message": "文件已存在，跳过"
        }

    start_date, end_date = get_date_range(raw_file)

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            df = fetch_hfq(
                symbol,
                start_date,
                end_date
            )

            # 临时文件，成功后再替换
            temp_file = output_file.with_name(
                output_file.stem + ".tmp.parquet"
            )

            df.to_parquet(
                temp_file,
                index=False,
                engine="pyarrow"
            )

            temp_file.replace(output_file)

            return {
                "symbol": symbol,
                "status": "SUCCESS",
                "row_count": len(df),
                "start_date": df["trade_date"].min().strftime("%Y-%m-%d"),
                "end_date": df["trade_date"].max().strftime("%Y-%m-%d"),
                "message": ""
            }

        except Exception as e:

            last_error = str(e)

            print(
                f"  第 {attempt}/{MAX_RETRIES} 次失败：{last_error}"
            )

            time.sleep(2 * attempt)

    return {
        "symbol": symbol,
        "status": "FAILED",
        "row_count": 0,
        "message": last_error
    }


def main():

    parser = argparse.ArgumentParser(
        description="A股全市场后复权日线数据采集器"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制采集股票数量，0表示全部"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有后复权数据"
    )

    args = parser.parse_args()

    HFQ_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stocks = get_stock_list()

    if args.limit > 0:
        stocks = stocks[:args.limit]

    total = len(stocks)

    print("=" * 60)
    print("AShare_Quant 后复权日线采集器")
    print("=" * 60)
    print(f"股票数量：{total}")
    print(f"复权方式：HFQ")
    print(f"数据来源：AKShare Eastmoney")
    print(f"输出目录：{HFQ_DIR}")
    print("=" * 60)

    old_log = load_log()

    # 保留此前的采集记录，按股票代码更新
    records = old_log.to_dict("records")

    for index, stock in enumerate(stocks, 1):

        symbol = stock["symbol"]

        print(
            f"\n[{index}/{total}] 正在采集 {symbol}"
        )

        result = collect_one(
            stock,
            overwrite=args.overwrite
        )

        result["created_at"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        print(
            f"状态：{result['status']} | "
            f"记录数：{result['row_count']}"
        )

        # 更新当前股票日志
        records = [
            r for r in records
            if str(r.get("symbol", "")).zfill(6) != symbol
        ]

        records.append(result)

        # 每只股票完成后立即保存日志
        save_log(records)

        time.sleep(REQUEST_INTERVAL)

    print("\n" + "=" * 60)
    print("采集任务结束")
    print("=" * 60)

    current_results = [
        r for r in records
        if r.get("symbol") in {
            s["symbol"] for s in stocks
        }
    ]

    success = sum(
        r.get("status") == "SUCCESS"
        for r in current_results
    )

    failed = sum(
        r.get("status") == "FAILED"
        for r in current_results
    )

    skipped = sum(
        r.get("status") == "SKIPPED"
        for r in current_results
    )

    print(f"成功：{success}")
    print(f"失败：{failed}")
    print(f"跳过：{skipped}")
    print(f"日志：{LOG_FILE}")


if __name__ == "__main__":
    main()
