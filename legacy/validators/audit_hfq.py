
import os
import glob
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
LOG_FILE = DATA_DIR / "Metadata" / "hfq_collector_log.csv"
REPORT_DIR = DATA_DIR / "Metadata" / "HFQ_Audit"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def find_csv_files():
    files = []
    for f in DATA_DIR.rglob("*.csv"):
        if REPORT_DIR in f.parents:
            continue
        if f.name == "hfq_collector_log.csv":
            continue
        files.append(f)
    return files


def find_column(df, candidates):
    mapping = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]
    return None


def audit_file(path):
    result = {
        "file": str(path.relative_to(ROOT)),
        "code": path.stem,
        "rows": 0,
        "start": None,
        "end": None,
        "duplicate_dates": 0,
        "missing_values": 0,
        "invalid_ohlc": 0,
        "negative_volume": 0,
        "negative_amount": 0,
        "zero_close": 0,
        "date_errors": 0,
        "status": "OK"
    }

    issues = []

    try:
        df = pd.read_csv(path)
        if df.empty:
            result["status"] = "EMPTY"
            issues.append("文件为空")
            return result, issues

        result["rows"] = len(df)

        date_col = find_column(
            df, ["日期", "date", "trade_date", "交易日期"]
        )
        open_col = find_column(df, ["开盘", "open"])
        high_col = find_column(df, ["最高", "high"])
        low_col = find_column(df, ["最低", "low"])
        close_col = find_column(df, ["收盘", "close"])
        volume_col = find_column(df, ["成交量", "volume", "vol"])
        amount_col = find_column(df, ["成交额", "amount", "turnover"])

        if date_col is None:
            issues.append("缺少日期列")
            result["status"] = "SCHEMA_ERROR"
            return result, issues

        dates = pd.to_datetime(df[date_col], errors="coerce")
        result["date_errors"] = int(dates.isna().sum())

        valid_dates = dates.dropna()
        if not valid_dates.empty:
            result["start"] = valid_dates.min().date()
            result["end"] = valid_dates.max().date()

        duplicates = dates.duplicated(keep=False) & dates.notna()
        result["duplicate_dates"] = int(duplicates.sum())

        if result["duplicate_dates"]:
            issues.append(f"重复日期涉及 {result['duplicate_dates']} 行")

        result["missing_values"] = int(df.isna().sum().sum())

        if result["date_errors"]:
            issues.append(f"日期无法解析 {result['date_errors']} 行")

        if all([open_col, high_col, low_col, close_col]):
            o = pd.to_numeric(df[open_col], errors="coerce")
            h = pd.to_numeric(df[high_col], errors="coerce")
            l = pd.to_numeric(df[low_col], errors="coerce")
            c = pd.to_numeric(df[close_col], errors="coerce")

            invalid = (
                (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) |
                (h < l) | (h < o) | (h < c) |
                (l > o) | (l > c)
            )

            result["invalid_ohlc"] = int(invalid.fillna(False).sum())

            if result["invalid_ohlc"]:
                issues.append(f"OHLC逻辑异常 {result['invalid_ohlc']} 行")

            result["zero_close"] = int((c == 0).sum())

        else:
            issues.append("OHLC列不完整")

        if volume_col:
            vol = pd.to_numeric(df[volume_col], errors="coerce")
            result["negative_volume"] = int((vol < 0).sum())
            if result["negative_volume"]:
                issues.append("存在负成交量")

        if amount_col:
            amount = pd.to_numeric(df[amount_col], errors="coerce")
            result["negative_amount"] = int((amount < 0).sum())
            if result["negative_amount"]:
                issues.append("存在负成交额")

        if result["status"] == "OK" and issues:
            result["status"] = "WARNING"

    except Exception as e:
        result["status"] = "ERROR"
        issues.append(str(e))

    return result, issues


def audit_log():
    if not LOG_FILE.exists():
        print("\n未找到采集日志")
        return

    try:
        log = pd.read_csv(LOG_FILE)
        print("\n========== 采集日志 ==========")
        print("日志记录数:", len(log))
        print("日志字段:", list(log.columns))
        print(log.tail(10).to_string(index=False))
    except Exception as e:
        print("日志读取失败:", e)


def main():
    print("=" * 60)
    print("HFQ 数据质量审计")
    print("=" * 60)

    files = find_csv_files()
    print(f"\n发现 CSV 文件: {len(files)}")

    results = []
    details = []

    for i, file in enumerate(files, 1):
        result, issues = audit_file(file)
        results.append(result)

        for issue in issues:
            details.append({
                "file": result["file"],
                "code": result["code"],
                "issue": issue
            })

        if i % 100 == 0:
            print(f"已检查 {i}/{len(files)}")

    summary = pd.DataFrame(results)
    detail_df = pd.DataFrame(details)

    summary_path = REPORT_DIR / "hfq_audit_summary.csv"
    detail_path = REPORT_DIR / "hfq_audit_issues.csv"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print("审计汇总")
    print("=" * 60)

    print("检查文件数:", len(summary))
    print("正常文件:", (summary["status"] == "OK").sum())
    print("警告文件:", (summary["status"] == "WARNING").sum())
    print("结构异常:", (summary["status"] == "SCHEMA_ERROR").sum())
    print("读取错误:", (summary["status"] == "ERROR").sum())
    print("空文件:", (summary["status"] == "EMPTY").sum())

    print("\n总记录数:", summary["rows"].sum())
    print("重复日期行:", summary["duplicate_dates"].sum())
    print("OHLC异常行:", summary["invalid_ohlc"].sum())
    print("缺失单元格:", summary["missing_values"].sum())

    print("\n历史区间分布:")
    print(summary["start"].value_counts().head(10))

    print("\n问题最多的前20个文件:")
    print(
        summary.sort_values(
            ["invalid_ohlc", "duplicate_dates", "missing_values"],
            ascending=False
        ).head(20).to_string(index=False)
    )

    audit_log()

    print("\n报告已保存:")
    print(summary_path)
    print(detail_path)


if __name__ == "__main__":
    main()
