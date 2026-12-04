
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import traceback

# ============================================================
# HFQ 数据质量审计系统 V2
# 只读审计，不修改原始数据
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data" / "HFQ" / "Stock_Daily"
LOG_FILE = ROOT / "Data" / "Metadata" / "hfq_collector_log.csv"
OUT_DIR = ROOT / "Data" / "Metadata" / "HFQ_Audit_V2"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# 统一字段映射
ALIASES = {
    "date": ["trade_date", "date", "日期", "交易日期"],
    "open": ["open", "开盘"],
    "high": ["high", "最高"],
    "low": ["low", "最低"],
    "close": ["close", "收盘"],
    "volume": ["volume", "vol", "成交量"],
    "amount": ["amount", "成交额", "turnover_amount"],
    "change_pct": ["change_pct", "pct_chg", "涨跌幅"],
    "amplitude": ["amplitude", "振幅"],
    "turnover": ["turnover", "换手率"],
    "change_amount": ["change_amount", "涨跌额"],
    "symbol": ["symbol", "代码", "股票代码"]
}

REQUIRED = ["date", "open", "high", "low", "close",
            "volume", "amount"]

NUMERIC = [
    "open", "high", "low", "close",
    "volume", "amount", "change_pct",
    "amplitude", "turnover", "change_amount"
]

anomalies = []
results = []


def add_issue(code, issue, date=None, value=None, severity="WARNING"):
    anomalies.append({
        "code": code,
        "issue": issue,
        "date": str(date) if date is not None else "",
        "value": str(value) if value is not None else "",
        "severity": severity
    })


def find_column(df, key):
    for name in ALIASES[key]:
        if name in df.columns:
            return name
    return None


def normalize_code(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    if value.endswith(".0"):
        value = value[:-2]
    return value.zfill(6)


def audit_stock(path, log_record=None):

    code = path.stem

    r = {
        "code": code,
        "file": str(path.relative_to(ROOT)),
        "file_size": path.stat().st_size,
        "rows": 0,
        "start_date": "",
        "end_date": "",
        "log_start": "",
        "log_end": "",
        "log_rows": None,
        "log_status": "",
        "date_errors": 0,
        "duplicate_dates": 0,
        "unsorted_dates": 0,
        "missing_cells": 0,
        "negative_price_rows": 0,
        "zero_price_rows": 0,
        "invalid_ohlc_rows": 0,
        "negative_volume": 0,
        "negative_amount": 0,
        "invalid_numeric": 0,
        "extreme_return_rows": 0,
        "symbol_mismatch": 0,
        "status": "PASS"
    }

    try:
        df = pd.read_parquet(path)

        r["rows"] = len(df)

        if log_record is not None:
            r["log_status"] = str(log_record.get("status", ""))
            r["log_rows"] = log_record.get("row_count")
            r["log_start"] = str(log_record.get("start_date", ""))
            r["log_end"] = str(log_record.get("end_date", ""))

        if df.empty:
            r["status"] = "EMPTY"
            add_issue(code, "空文件", severity="CRITICAL")
            return r

        # 字段识别
        columns = {
            key: find_column(df, key)
            for key in ALIASES
        }

        missing_columns = [
            key for key in REQUIRED if columns[key] is None
        ]

        if missing_columns:
            r["status"] = "SCHEMA_ERROR"
            add_issue(
                code,
                "缺少必要字段: " + ",".join(missing_columns),
                severity="CRITICAL"
            )
            return r

        # 日期检查
        dates = pd.to_datetime(
            df[columns["date"]], errors="coerce"
        )

        r["date_errors"] = int(dates.isna().sum())

        if r["date_errors"]:
            add_issue(
                code, "日期解析失败",
                value=r["date_errors"],
                severity="CRITICAL"
            )

        valid_dates = dates.dropna()

        if len(valid_dates):
            r["start_date"] = str(valid_dates.min().date())
            r["end_date"] = str(valid_dates.max().date())

        duplicate_mask = (
            dates.notna() & dates.duplicated(keep=False)
        )

        r["duplicate_dates"] = int(duplicate_mask.sum())

        for idx in df.index[duplicate_mask][:100]:
            add_issue(
                code, "重复交易日期",
                dates.loc[idx], severity="CRITICAL"
            )

        r["unsorted_dates"] = int(
            (dates.diff().dropna() < pd.Timedelta(0)).sum()
        )

        if r["unsorted_dates"]:
            add_issue(
                code, "交易日期未按升序排列",
                value=r["unsorted_dates"]
            )

        # 缺失值检查
        r["missing_cells"] = int(df.isna().sum().sum())

        if r["missing_cells"]:
            add_issue(
                code, "存在缺失单元格",
                value=r["missing_cells"]
            )

        # 数值转换
        data = {}

        for key in NUMERIC:
            col = columns[key]

            if col is not None:
                original = df[col]
                converted = pd.to_numeric(
                    original, errors="coerce"
                )

                invalid = original.notna() & converted.isna()

                r["invalid_numeric"] += int(invalid.sum())

                if invalid.any():
                    add_issue(
                        code, f"{key} 存在非数值内容",
                        value=int(invalid.sum())
                    )

                data[key] = converted.astype(float)

        # OHLC检查
        o = data["open"]
        h = data["high"]
        l = data["low"]
        c = data["close"]

        price_frame = pd.concat(
            [o, h, l, c], axis=1
        )

        negative = (price_frame < 0).any(axis=1)
        zero = (price_frame == 0).any(axis=1)

        r["negative_price_rows"] = int(negative.sum())
        r["zero_price_rows"] = int(zero.sum())

        for idx in df.index[negative][:200]:
            add_issue(
                code, "OHLC存在负价格",
                dates.loc[idx],
                {
                    "open": o.loc[idx],
                    "high": h.loc[idx],
                    "low": l.loc[idx],
                    "close": c.loc[idx]
                },
                "CRITICAL"
            )

        for idx in df.index[zero][:100]:
            add_issue(
                code, "OHLC存在零价格",
                dates.loc[idx],
                severity="WARNING"
            )

        # 正价格记录的OHLC内部逻辑
        valid = price_frame.notna().all(axis=1) & (
            price_frame > 0
        ).all(axis=1)

        invalid_ohlc = valid & (
            (h < l) |
            (h < o) |
            (h < c) |
            (l > o) |
            (l > c)
        )

        r["invalid_ohlc_rows"] = int(invalid_ohlc.sum())

        for idx in df.index[invalid_ohlc][:200]:
            add_issue(
                code, "OHLC逻辑不成立",
                dates.loc[idx],
                severity="CRITICAL"
            )

        # 成交量、成交额
        volume = data["volume"]
        amount = data["amount"]

        r["negative_volume"] = int((volume < 0).sum())
        r["negative_amount"] = int((amount < 0).sum())

        if r["negative_volume"]:
            add_issue(
                code, "负成交量",
                value=r["negative_volume"],
                severity="CRITICAL"
            )

        if r["negative_amount"]:
            add_issue(
                code, "负成交额",
                value=r["negative_amount"],
                severity="CRITICAL"
            )

        # 成交量为正但成交额为零
        zero_amount = (volume > 0) & (amount == 0)

        if zero_amount.any():
            add_issue(
                code, "有成交量但成交额为零",
                value=int(zero_amount.sum())
            )

        # 衍生指标检查
        for key in ["amplitude", "turnover"]:
            if key in data:
                negative_indicator = data[key] < 0
                if negative_indicator.any():
                    add_issue(
                        code, f"{key} 出现负值",
                        value=int(negative_indicator.sum())
                    )

        # 极端日收益检查
        # 这里只标记，不直接判定为错误
        returns = c.pct_change(fill_method=None) * 100
        extreme = returns.abs() > 50

        r["extreme_return_rows"] = int(extreme.sum())

        for idx in df.index[extreme][:100]:
            add_issue(
                code, "收盘价单日变化超过50%，需核实",
                dates.loc[idx],
                round(float(returns.loc[idx]), 3),
                "REVIEW"
            )

        # 股票代码一致性
        symbol_col = columns["symbol"]

        if symbol_col is not None:
            symbols = df[symbol_col].dropna().map(
                normalize_code
            )
            mismatch = symbols[symbols != code]

            r["symbol_mismatch"] = len(mismatch)

            if len(mismatch):
                add_issue(
                    code, "文件名与内部股票代码不一致",
                    value=list(mismatch.unique())[:10],
                    severity="CRITICAL"
                )

        # 与采集日志对账
        if log_record is not None:

            if log_record.get("row_count") is not None:
                try:
                    expected = int(log_record["row_count"])
                    if expected != len(df):
                        add_issue(
                            code, "日志记录数与实际记录数不一致",
                            value=f"log={expected}, actual={len(df)}"
                        )
                except (ValueError, TypeError):
                    pass

            for field, actual in [
                ("start_date", r["start_date"]),
                ("end_date", r["end_date"])
            ]:
                expected = log_record.get(field)

                if expected and actual:
                    expected_date = pd.to_datetime(
                        expected, errors="coerce"
                    )

                    actual_date = pd.to_datetime(
                        actual, errors="coerce"
                    )

                    if (
                        pd.notna(expected_date) and
                        pd.notna(actual_date) and
                        expected_date.date() != actual_date.date()
                    ):
                        add_issue(
                            code,
                            f"{field} 与采集日志不一致",
                            value=f"log={expected}, actual={actual}"
                        )

        # 汇总状态
        code_issues = [
            x for x in anomalies if x["code"] == code
        ]

        if any(x["severity"] == "CRITICAL"
               for x in code_issues):
            r["status"] = "CRITICAL"
        elif code_issues:
            r["status"] = "REVIEW"

        return r

    except Exception as e:
        r["status"] = "READ_ERROR"
        add_issue(
            code, "Parquet读取异常",
            value=repr(e),
            severity="CRITICAL"
        )
        return r


def main():

    print("=" * 65)
    print("AShare Quant - HFQ DATA AUDIT V2")
    print("=" * 65)

    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    if not LOG_FILE.exists():
        raise FileNotFoundError(LOG_FILE)

    # 读取采集日志
    log = pd.read_csv(
        LOG_FILE,
        dtype={"symbol": str},
        encoding="utf-8-sig"
    )

    log["symbol"] = log["symbol"].map(normalize_code)
    log["status"] = log["status"].astype(str).str.upper()

    log["created_at"] = pd.to_datetime(
        log["created_at"], errors="coerce"
    )

    # 以最新一条记录作为每只股票的当前采集状态
    log = log.sort_values("created_at")

    latest_log = (
        log.drop_duplicates("symbol", keep="last")
        .set_index("symbol")
    )

    success_codes = set(
        log.loc[log["status"] == "SUCCESS", "symbol"]
    )

    # Parquet文件
    files = sorted(DATA_DIR.rglob("*.parquet"))

    actual_codes = {p.stem for p in files}

    print("\n文件总数:", len(files))
    print("日志总记录:", len(log))
    print("日志成功记录:", len(success_codes))

    print("\n开始逐只检查...")

    for i, path in enumerate(files, 1):

        record = None

        if path.stem in latest_log.index:
            record = latest_log.loc[path.stem].to_dict()

        result = audit_stock(path, record)
        results.append(result)

        if i % 100 == 0 or i == len(files):
            print(f"进度: {i}/{len(files)}")

    summary = pd.DataFrame(results)
    issue_df = pd.DataFrame(anomalies)

    # 文件覆盖对账
    missing_files = sorted(success_codes - actual_codes)
    extra_files = sorted(actual_codes - success_codes)

    reconciliation = []

    for code in sorted(success_codes | actual_codes):
        reconciliation.append({
            "code": code,
            "in_success_log": code in success_codes,
            "parquet_exists": code in actual_codes,
            "reconciliation": (
                "MATCH" if code in success_codes and code in actual_codes
                else "MISSING_FILE" if code in success_codes
                else "EXTRA_FILE"
            )
        })

    reconciliation_df = pd.DataFrame(reconciliation)

    # 保存结果
    summary.to_csv(
        OUT_DIR / "audit_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    issue_df.to_csv(
        OUT_DIR / "audit_anomalies.csv",
        index=False,
        encoding="utf-8-sig"
    )

    reconciliation_df.to_csv(
        OUT_DIR / "audit_reconciliation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 额外输出异常股票
    if not summary.empty:
        bad = summary[
            summary["status"].isin(
                ["CRITICAL", "READ_ERROR", "EMPTY", "SCHEMA_ERROR"]
            )
        ]

        bad.to_csv(
            OUT_DIR / "critical_stocks.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # 日志状态统计
    status_counts = log["status"].value_counts().to_dict()

    # 汇总
    print("\n" + "=" * 65)
    print("最终审计报告")
    print("=" * 65)

    print("\n【采集覆盖】")
    print("日志成功股票:", len(success_codes))
    print("实际Parquet文件:", len(actual_codes))
    print("成功但缺失文件:", len(missing_files))
    print("多余/历史遗留文件:", len(extra_files))
    print("成功且文件存在:", len(success_codes & actual_codes))

    print("\n【日志状态】")
    print(status_counts)

    print("\n【数据质量】")
    print("总记录数:", summary["rows"].sum())
    print("PASS:", (summary["status"] == "PASS").sum())
    print("REVIEW:", (summary["status"] == "REVIEW").sum())
    print("CRITICAL:", (summary["status"] == "CRITICAL").sum())
    print("EMPTY:", (summary["status"] == "EMPTY").sum())
    print("READ_ERROR:", (summary["status"] == "READ_ERROR").sum())
    print("SCHEMA_ERROR:", (summary["status"] == "SCHEMA_ERROR").sum())

    for col in [
        "duplicate_dates",
        "missing_cells",
        "negative_price_rows",
        "zero_price_rows",
        "invalid_ohlc_rows",
        "negative_volume",
        "negative_amount",
        "invalid_numeric",
        "extreme_return_rows"
    ]:
        print(f"{col}: {summary[col].sum()}")

    print("\n【历史覆盖】")
    print("最早日期:", summary["start_date"].replace("", np.nan).min())
    print("最晚日期:", summary["end_date"].replace("", np.nan).max())

    print("\n【额外文件】")
    print(extra_files)

    print("\n【缺失文件】")
    print(missing_files)

    print("\n【问题最严重的20只股票】")

    columns = [
        "code", "rows", "start_date", "end_date",
        "negative_price_rows", "duplicate_dates",
        "invalid_ohlc_rows", "status"
    ]

    print(
        summary.sort_values(
            ["negative_price_rows", "invalid_ohlc_rows",
             "duplicate_dates", "missing_cells"],
            ascending=False
        )[columns].head(20).to_string(index=False)
    )

    # 生成机器可读报告
    report = {
        "audit_time": datetime.now().isoformat(),
        "total_parquet": len(actual_codes),
        "log_success": len(success_codes),
        "matched": len(success_codes & actual_codes),
        "missing_files": missing_files,
        "extra_files": extra_files,
        "log_status": status_counts,
        "total_rows": int(summary["rows"].sum()),
        "status_counts": summary["status"].value_counts().to_dict(),
        "total_anomalies": len(issue_df)
    }

    with open(
        OUT_DIR / "audit_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print("\n" + "=" * 65)
    print("审计完成")
    print("报告目录:", OUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
