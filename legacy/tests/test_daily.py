
"""
A股量化数据库 - 个股日线数据采集测试
测试标的：贵州茅台（600519）
数据区间：2015-01-01 至 2026-11-27
数据接口：AKShare 1.20.46
"""

import akshare as ak
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==================================================
# 1. 路径配置
# ==================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "Data" / "Raw" / "Stock_Daily"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "600519.parquet"

SYMBOL = "600519"
START_DATE = "20150101"
END_DATE = "20261127"


# ==================================================
# 2. 获取行情数据
# ==================================================

def fetch_daily_data():

    print("=" * 55)
    print("A股量化数据库 - 日线数据采集测试")
    print("=" * 55)

    print(f"\n股票代码：{SYMBOL}")
    print("股票名称：贵州茅台")
    print(f"开始日期：{START_DATE}")
    print(f"结束日期：{END_DATE}")

    print("\n正在连接 AKShare...")

    df = ak.stock_zh_a_hist_em(
        symbol=SYMBOL,
        period="daily",
        start_date=START_DATE,
        end_date=END_DATE,
        adjust=""
    )

    if df is None or df.empty:
        raise ValueError("行情数据为空，请检查接口或网络连接")

    print("\n数据获取成功！")
    print("原始记录数：", len(df))
    print("原始字段：", df.columns.tolist())

    return df


# ==================================================
# 3. 数据标准化
# ==================================================

def process_data(df):

    column_mapping = {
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
        "换手率": "turnover"
    }

    # 检查必要字段
    required_columns = [
        "日期", "开盘", "收盘", "最高",
        "最低", "成交量", "成交额"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"接口返回字段发生变化，缺少字段：{missing}"
        )

    # 字段映射
    df = df.rename(columns=column_mapping)

    # 添加证券代码
    df["symbol"] = SYMBOL

    # 日期转换
    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="coerce"
    )

    # 数值转换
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

    # 删除无效日期
    df = df.dropna(subset=["trade_date"])

    # 按交易日期排序
    df = df.sort_values("trade_date")

    # 检查重复记录
    duplicate_count = df["trade_date"].duplicated().sum()

    if duplicate_count > 0:
        print(f"发现重复日期：{duplicate_count} 条")
        df = df.drop_duplicates(
            subset=["trade_date"],
            keep="last"
        )

    # 检查价格异常
    invalid_prices = (
        (df["open"] <= 0) |
        (df["high"] <= 0) |
        (df["low"] <= 0) |
        (df["close"] <= 0)
    )

    if invalid_prices.any():
        print(
            "警告：发现异常价格记录：",
            invalid_prices.sum()
        )

    # 将 symbol 放在第一列
    columns = ["symbol"] + [
        col for col in df.columns
        if col != "symbol"
    ]

    df = df[columns]

    return df


# ==================================================
# 4. 保存 Parquet
# ==================================================

def save_data(df):

    df.to_parquet(
        OUTPUT_FILE,
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    print("\nParquet 保存成功！")
    print("文件位置：", OUTPUT_FILE)
    print(
        "文件大小：",
        round(OUTPUT_FILE.stat().st_size / 1024, 2),
        "KB"
    )


# ==================================================
# 5. 数据质量检查
# ==================================================

def validate_data(df):

    print("\n" + "=" * 55)
    print("数据质量检查")
    print("=" * 55)

    print("记录总数：", len(df))
    print("股票代码：", df["symbol"].iloc[0])
    print("开始日期：", df["trade_date"].min())
    print("结束日期：", df["trade_date"].max())

    print(
        "重复记录：",
        df.duplicated(
            subset=["symbol", "trade_date"]
        ).sum()
    )

    print("\n缺失值统计：")
    print(df.isnull().sum())

    print("\n行情数据预览：")
    print(df.head())

    print("\n最新5条记录：")
    print(df.tail())

    # 重新读取 Parquet 验证文件
    check_df = pd.read_parquet(OUTPUT_FILE)

    assert len(check_df) == len(df)
    assert check_df["symbol"].nunique() == 1

    print("\nParquet 文件读写验证通过！")


# ==================================================
# 6. 主程序
# ==================================================

def main():

    start_time = datetime.now()

    try:

        raw_df = fetch_daily_data()

        processed_df = process_data(raw_df)

        save_data(processed_df)

        validate_data(processed_df)

        elapsed = (
            datetime.now() - start_time
        ).total_seconds()

        print("\n" + "=" * 55)
        print("测试采集完成！")
        print(f"耗时：{elapsed:.2f} 秒")
        print("=" * 55)

    except Exception as e:

        print("\n程序执行失败！")
        print("错误信息：", repr(e))

        raise


if __name__ == "__main__":
    main()
