
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "HFQ" / "Stock_Daily"
LOG_FILE = ROOT / "Data" / "Metadata" / "hfq_collector_log.csv"
OUT_DIR = ROOT / "Data" / "Metadata" / "HFQ_Audit"

OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.parquet"))

print("=" * 65)
print("HFQ PARQUET 数据质量审计")
print("=" * 65)
print("发现文件:", len(files))

results = []
errors = []

for i, file in enumerate(files, 1):
    try:
        df = pd.read_parquet(file)

        r = {
            "code": file.stem,
            "file": str(file),
            "rows": len(df),
            "start": None,
            "end": None,
            "duplicate_dates": 0,
            "missing_values": int(df.isna().sum().sum()),
            "invalid_ohlc": 0,
            "negative_volume": 0,
            "negative_amount": 0,
            "zero_close": 0,
            "date_errors": 0,
            "sorted_dates": True,
            "status": "OK"
        }

        if df.empty:
            r["status"] = "EMPTY"
            results.append(r)
            continue

        # 日期字段
        date_col = next(
            (c for c in ["trade_date", "日期", "date", "交易日期"]
             if c in df.columns), None
        )

        if date_col is None:
            r["status"] = "SCHEMA_ERROR"
            errors.append([file.stem, "缺少日期列", ""])
            results.append(r)
            continue

        dates = pd.to_datetime(df[date_col], errors="coerce")

        r["date_errors"] = int(dates.isna().sum())

        valid_dates = dates.dropna()

        if len(valid_dates):
            r["start"] = valid_dates.min()
            r["end"] = valid_dates.max()

        r["duplicate_dates"] = int(
            valid_dates.duplicated().sum()
        )

        r["sorted_dates"] = bool(valid_dates.is_monotonic_increasing)

        # OHLC
        cols = {
            "open": ["open", "开盘"],
            "high": ["high", "最高"],
            "low": ["low", "最低"],
            "close": ["close", "收盘"]
        }

        selected = {}

        for key, candidates in cols.items():
            selected[key] = next(
                (c for c in candidates if c in df.columns), None
            )

        if all(selected.values()):
            o, h, l, c = [
                pd.to_numeric(df[selected[k]], errors="coerce")
                for k in ["open", "high", "low", "close"]
            ]

            invalid = (
                (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) |
                (h < l) | (h < o) | (h < c) |
                (l > o) | (l > c)
            )

            r["invalid_ohlc"] = int(invalid.fillna(False).sum())
            r["zero_close"] = int((c == 0).sum())

        else:
            errors.append([file.stem, "OHLC字段不完整", str(list(df.columns))])
            r["status"] = "SCHEMA_ERROR"

        # 成交量与成交额
        for key, candidates in {
            "volume": ["volume", "成交量", "vol"],
            "amount": ["amount", "成交额", "turnover"]
        }.items():

            col = next(
                (c for c in candidates if c in df.columns), None
            )

            if col:
                values = pd.to_numeric(df[col], errors="coerce")
                if key == "volume":
                    r["negative_volume"] = int((values < 0).sum())
                else:
                    r["negative_amount"] = int((values < 0).sum())

        if r["status"] == "OK" and any([
            r["duplicate_dates"],
            r["missing_values"],
            r["invalid_ohlc"],
            r["negative_volume"],
            r["negative_amount"],
            r["date_errors"]
        ]):
            r["status"] = "WARNING"

        results.append(r)

    except Exception as e:
        errors.append([file.stem, "读取失败", str(e)])
        results.append({
            "code": file.stem,
            "file": str(file),
            "rows": 0,
            "status": "READ_ERROR"
        })

    if i % 100 == 0:
        print(f"已完成: {i}/{len(files)}")

# 汇总
summary = pd.DataFrame(results)

summary.to_csv(
    OUT_DIR / "parquet_audit_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors, columns=["code", "issue", "detail"]
).to_csv(
    OUT_DIR / "parquet_audit_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 总体审计结果 ==========")
print("文件数量:", len(summary))
print("总记录数:", summary["rows"].sum())
print("正常文件:", (summary["status"] == "OK").sum())
print("警告文件:", (summary["status"] == "WARNING").sum())
print("结构异常:", (summary["status"] == "SCHEMA_ERROR").sum())
print("读取错误:", (summary["status"] == "READ_ERROR").sum())
print("空文件:", (summary["status"] == "EMPTY").sum())

for col in [
    "duplicate_dates", "missing_values",
    "invalid_ohlc", "negative_volume",
    "negative_amount", "date_errors"
]:
    print(f"{col}: {summary[col].sum() if col in summary else 'N/A'}")

print("\n========== 记录数分布 ==========")
print(summary["rows"].describe())

print("\n========== 历史起始日期分布 ==========")
print(summary["start"].value_counts().head(15))

print("\n========== 问题文件 TOP 20 ==========")
print(
    summary.sort_values(
        ["invalid_ohlc", "duplicate_dates", "missing_values"],
        ascending=False
    ).head(20).to_string(index=False)
)

# 与采集日志对账
if LOG_FILE.exists():
    log = pd.read_csv(LOG_FILE, dtype={"symbol": str})
    success = set(
        log.loc[log["status"] == "SUCCESS", "symbol"].str.zfill(6)
    )
    actual = set(summary["code"].astype(str).str.zfill(6))

    print("\n========== 采集日志对账 ==========")
    print("日志成功股票:", len(success))
    print("实际Parquet股票:", len(actual))
    print("日志成功但文件缺失:", len(success - actual))
    print("存在文件但日志无成功记录:", len(actual - success))

    pd.DataFrame({
        "missing_file": sorted(success - actual)
    }).to_csv(
        OUT_DIR / "missing_parquet.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n报告目录:", OUT_DIR)
print("=" * 65)
