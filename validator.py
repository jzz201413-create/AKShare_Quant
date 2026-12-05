
"""
AShare_Quant - Market Data Validator

对 Raw、QFQ、HFQ 三套 Parquet 日线数据进行只读质量审计。
不会修改或覆盖行情文件。
"""

import argparse
import time

from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import config


DATASETS = {
    "Raw": config.RAW_DATA_DIR,
    "QFQ": config.QFQ_DATA_DIR,
    "HFQ": config.HFQ_DATA_DIR
}

PRICE_COLUMNS = ("open", "high", "low", "close")

REQUIRED_COLUMNS = {
    "trade_date",
    "symbol",
    *PRICE_COLUMNS
}


# ============================================================
# 1. 基础工具
# ============================================================

def _issue(
    issues,
    dataset,
    symbol,
    category,
    severity,
    count,
    detail=""
):
    issues.append({
        "dataset": dataset,
        "symbol": symbol,
        "category": category,
        "severity": severity,
        "count": int(count),
        "detail": detail
    })


def load_stock_metadata(database_path=None):
    """只读加载上市、退市日期。"""

    database_path = Path(
        database_path or config.DATABASE_PATH
    )

    if not database_path.exists():
        return pd.DataFrame(
            columns=[
                "symbol",
                "list_date",
                "delist_date"
            ]
        )

    con = duckdb.connect(
        str(database_path),
        read_only=True
    )

    try:
        metadata = con.execute(
            """
            SELECT symbol, list_date, delist_date
            FROM stock_basic
            """
        ).fetchdf()

    finally:
        con.close()

    metadata["symbol"] = (
        metadata["symbol"]
        .astype(str)
        .str.zfill(6)
    )

    for column in ("list_date", "delist_date"):
        metadata[column] = pd.to_datetime(
            metadata[column],
            errors="coerce"
        ).dt.normalize()

    return metadata.drop_duplicates(
        "symbol",
        keep="last"
    )


def load_trading_calendar(
    start_date,
    end_date,
    database_path=None,
    fallback_dates=None
):
    """
    读取本地交易日历，不修改数据库。

    优先使用独立维护的 trading_calendar 表。
    fallback_dates 保留原有兼容逻辑。
    """

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    database_path = Path(
        database_path or config.DATABASE_PATH
    )

    if database_path.exists():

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

            # 优先读取独立交易日历表
            if "trading_calendar" in tables:

                dates = con.execute(
                    """
                    SELECT DISTINCT trade_date
                    FROM trading_calendar
                    WHERE trade_date BETWEEN ? AND ?
                    ORDER BY trade_date
                    """,
                    [start.date(), end.date()]
                ).fetchdf()

                if not dates.empty:
                    return (
                        set(
                            pd.to_datetime(
                                dates["trade_date"]
                            ).dt.normalize()
                        ),
                        "trading_calendar"
                    )

        finally:
            con.close()

    # 保留原有 fallback 机制
    fallback = pd.to_datetime(
        list(fallback_dates or []),
        errors="coerce"
    )

    fallback = fallback[
        (fallback >= start)
        & (fallback <= end)
    ]

    if len(fallback):
        return (
            set(
                pd.DatetimeIndex(fallback).normalize()
            ),
            "observed_union"
        )

    return set(), "unavailable"


def _read_parquet(path):

    df = pd.read_parquet(path)

    if "trade_date" in df:
        df["trade_date"] = pd.to_datetime(
            df["trade_date"],
            errors="coerce"
        ).dt.normalize()

    return df


# ============================================================
# 2. 单套数据审计
# ============================================================

def audit_dataset(
    name,
    directory,
    price_jump_threshold=0.50
):
    """检查单套数据并显示逐文件进度。"""

    started = time.perf_counter()

    directory = Path(directory)

    issues = []
    coverage = []
    frames = {}
    all_dates = set()
    totals = Counter()

    files = (
        sorted(directory.glob("*.parquet"))
        if directory.exists()
        else []
    )

    if not files:

        _issue(
            issues,
            name,
            "",
            "not_collected",
            "info",
            1,
            f"未找到 Parquet 文件：{directory}"
        )

        print(
            f"[Validator] {name} 没有找到 Parquet 文件。",
            flush=True
        )

        return (
            frames,
            coverage,
            issues,
            all_dates,
            totals
        )

    total = len(files)

    print(
        f"\n[Validator] 开始检查 {name}："
        f"{total} 个文件",
        flush=True
    )

    for index, path in enumerate(files, 1):

        expected_symbol = path.stem.zfill(6)

        try:
            df = _read_parquet(path)

        except Exception as exc:

            _issue(
                issues,
                name,
                expected_symbol,
                "unreadable_file",
                "critical",
                1,
                str(exc)
            )

            print(
                f"  [{index}/{total}] "
                f"{expected_symbol} 读取失败：{exc}",
                flush=True
            )

            continue

        missing = REQUIRED_COLUMNS - set(df.columns)

        if missing:

            _issue(
                issues,
                name,
                expected_symbol,
                "missing_columns",
                "critical",
                len(missing),
                ", ".join(sorted(missing))
            )

            print(
                f"  [{index}/{total}] "
                f"{expected_symbol} 缺少字段：{missing}",
                flush=True
            )

            continue

        df["symbol"] = (
            df["symbol"]
            .astype(str)
            .str.zfill(6)
        )

        invalid_dates = int(
            df["trade_date"].isna().sum()
        )

        if invalid_dates:

            _issue(
                issues,
                name,
                expected_symbol,
                "invalid_trade_date",
                "error",
                invalid_dates
            )

            df = df.dropna(
                subset=["trade_date"]
            )

        symbol_mismatch = int(
            (df["symbol"] != expected_symbol).sum()
        )

        if symbol_mismatch:

            _issue(
                issues,
                name,
                expected_symbol,
                "file_symbol_mismatch",
                "critical",
                symbol_mismatch
            )

        duplicate_count = int(
            df.duplicated(
                ["symbol", "trade_date"],
                keep=False
            ).sum()
        )

        if duplicate_count:

            _issue(
                issues,
                name,
                expected_symbol,
                "duplicate_record",
                "error",
                duplicate_count
            )

        numeric = df.loc[
            :, PRICE_COLUMNS
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        zero_price = int(
            numeric.eq(0).any(axis=1).sum()
        )

        negative_price = int(
            numeric.lt(0).any(axis=1).sum()
        )

        if zero_price:

            _issue(
                issues,
                name,
                expected_symbol,
                "zero_price",
                "error",
                zero_price
            )

        if negative_price:

            severity = (
                "warning"
                if name == "QFQ"
                else "error"
            )

            _issue(
                issues,
                name,
                expected_symbol,
                "negative_price",
                severity,
                negative_price,
                "QFQ 历史复权价格可因现金分红而为负；"
                "其他数据层需核查"
            )

        ohlc_invalid = int(
            (
                (
                    numeric["low"]
                    > numeric[["open", "close"]].min(axis=1)
                )
                |
                (
                    numeric["high"]
                    < numeric[["open", "close"]].max(axis=1)
                )
                |
                (
                    numeric["low"]
                    > numeric["high"]
                )
            ).sum()
        )

        if ohlc_invalid:

            _issue(
                issues,
                name,
                expected_symbol,
                "ohlc_invalid",
                "error",
                ohlc_invalid
            )

        df = df.sort_values("trade_date")

        jumps = int(
            numeric.loc[df.index, "close"]
            .pct_change()
            .abs()
            .gt(price_jump_threshold)
            .sum()
        )

        if jumps:

            _issue(
                issues,
                name,
                expected_symbol,
                "price_jump",
                "warning",
                jumps,
                f"close 日变动绝对值大于 "
                f"{price_jump_threshold:.0%}"
            )

        columns = [
            "symbol",
            "trade_date",
            *PRICE_COLUMNS
        ] + [
            x for x in ("volume", "amount")
            if x in df
        ]

        compact = df[columns].copy()

        # 仅保存路径，避免全市场 DataFrame 占用大量内存。
        frames[expected_symbol] = path

        dates = set(
            compact["trade_date"].dropna()
        )

        all_dates.update(dates)

        totals["rows"] += len(compact)

        coverage.append({
            "dataset": name,
            "symbol": expected_symbol,
            "row_count": len(compact),
            "first_trade_date": compact["trade_date"].min(),
            "last_trade_date": compact["trade_date"].max(),
            "observed_dates": len(dates)
        })

        if index % 10 == 0 or index == total:

            elapsed = time.perf_counter() - started

            print(
                f"  [{index}/{total}] "
                f"已检查 | "
                f"问题记录：{len(issues)} | "
                f"耗时：{elapsed:.1f}s",
                flush=True
            )

    totals["files"] = len(files)
    totals["symbols"] = len(frames)

    elapsed = time.perf_counter() - started

    print(
        f"[Validator] {name} 完成："
        f"{len(frames)}/{total} 个文件可读取，"
        f"问题记录 {len(issues)} 条，"
        f"耗时 {elapsed:.2f}s",
        flush=True
    )

    return (
        frames,
        coverage,
        issues,
        all_dates,
        totals
    )


# ============================================================
# 3. 生命周期及交易日历审计
# ============================================================

def audit_calendar_coverage(
    dataset,
    frames,
    trading_dates,
    metadata
):
    """检查上市、退市区间和交易日历覆盖率。"""

    started = time.perf_counter()

    issues = []
    rows = []

    metadata = (
        metadata.set_index("symbol")
        if not metadata.empty
        else metadata
    )

    total = len(frames)

    print(
        f"\n[Validator 生命周期审计] "
        f"{dataset}：{total} 个文件",
        flush=True
    )

    for index, (symbol, path) in enumerate(
        frames.items(), 1
    ):

        df = _read_parquet(path)

        df["trade_date"] = pd.to_datetime(
            df["trade_date"],
            errors="coerce"
        ).dt.normalize()

        observed = set(
            df["trade_date"].dropna()
        )

        if not observed:
            continue

        first = min(observed)
        last = max(observed)

        info = (
            metadata.loc[symbol]
            if (
                not metadata.empty
                and symbol in metadata.index
            )
            else None
        )

        list_date = (
            info["list_date"]
            if info is not None
            else pd.NaT
        )

        delist_date = (
            info["delist_date"]
            if info is not None
            else pd.NaT
        )

        active_start = (
            list_date
            if pd.notna(list_date)
            else first
        )

        active_end = (
            delist_date
            if pd.notna(delist_date)
            else last
        )

        expected = {
            d for d in trading_dates
            if active_start <= d <= active_end
        }

        missing = expected - observed

        before_listing = {
            d for d in observed
            if (
                pd.notna(list_date)
                and d < list_date
            )
        }

        after_delisting = {
            d for d in observed
            if (
                pd.notna(delist_date)
                and d > delist_date
            )
        }

        if missing:

            _issue(
                issues,
                dataset,
                symbol,
                "suspension_or_missing",
                "warning",
                len(missing),
                "活跃生命周期内的市场交易日缺口；"
                "需结合停牌日历确认"
            )

        if before_listing:

            _issue(
                issues,
                dataset,
                symbol,
                "before_listing",
                "error",
                len(before_listing)
            )

        if after_delisting:

            _issue(
                issues,
                dataset,
                symbol,
                "after_delisting",
                "error",
                len(after_delisting)
            )

        rows.append({
            "dataset": dataset,
            "symbol": symbol,
            "list_date": list_date,
            "delist_date": delist_date,
            "first_trade_date": first,
            "last_trade_date": last,
            "expected_trading_days": len(expected),
            "observed_trading_days": len(
                observed & expected
            ),
            "coverage_rate": (
                len(observed & expected) / len(expected)
                if expected
                else np.nan
            ),
            "suspension_or_missing_days": len(missing),
            "before_listing_days": len(before_listing),
            "after_delisting_days": len(after_delisting)
        })

        if index % 10 == 0 or index == total:

            print(
                f"[Validator 生命周期审计] "
                f"{index}/{total}",
                flush=True
            )

    print(
        f"[Validator 生命周期审计] "
        f"完成，耗时 "
        f"{time.perf_counter() - started:.2f}s",
        flush=True
    )

    return rows, issues


# ============================================================
# 4. 复权一致性检查
# ============================================================

def audit_adjustment_consistency(
    reference,
    adjusted,
    dataset
):
    """检查复权数据与 Raw 的交易日期、成交字段及价格比例。"""

    started = time.perf_counter()

    issues = []

    symbols = sorted(
        set(reference) | set(adjusted)
    )

    total = len(symbols)

    print(
        f"\n[Validator 复权一致性审计] "
        f"{dataset}：{total} 只股票",
        flush=True
    )

    for index, symbol in enumerate(symbols, 1):

        if symbol not in reference:

            _issue(
                issues,
                dataset,
                symbol,
                "symbol_not_in_raw",
                "critical",
                1
            )

            continue

        if symbol not in adjusted:

            _issue(
                issues,
                dataset,
                symbol,
                "not_collected",
                "info",
                1
            )

            continue

        raw = _read_parquet(
            reference[symbol]
        ).set_index("trade_date")

        adj = _read_parquet(
            adjusted[symbol]
        ).set_index("trade_date")

        raw = raw[
            ~raw.index.duplicated(keep="last")
        ]

        adj = adj[
            ~adj.index.duplicated(keep="last")
        ]

        missing_dates = (
            set(raw.index) - set(adj.index)
        )

        extra_dates = (
            set(adj.index) - set(raw.index)
        )

        if missing_dates:

            _issue(
                issues,
                dataset,
                symbol,
                "missing_trade_date_vs_raw",
                "error",
                len(missing_dates)
            )

        if extra_dates:

            _issue(
                issues,
                dataset,
                symbol,
                "extra_trade_date_vs_raw",
                "error",
                len(extra_dates)
            )

        common = raw.index.intersection(
            adj.index
        )

        if common.empty:
            continue

        raw = raw.loc[common]
        adj = adj.loc[common]

        for column in ("volume", "amount"):

            if column in raw and column in adj:

                mismatch = int(
                    (
                        ~np.isclose(
                            pd.to_numeric(
                                raw[column],
                                errors="coerce"
                            ),
                            pd.to_numeric(
                                adj[column],
                                errors="coerce"
                            ),
                            equal_nan=True
                        )
                    ).sum()
                )

                if mismatch:

                    _issue(
                        issues,
                        dataset,
                        symbol,
                        f"{column}_mismatch_vs_raw",
                        "warning",
                        mismatch
                    )

        ratios = (
            adj.loc[:, PRICE_COLUMNS]
            .apply(pd.to_numeric, errors="coerce")
            /
            raw.loc[:, PRICE_COLUMNS]
            .apply(pd.to_numeric, errors="coerce")
        )

        inconsistent = int(
            (
                ratios.max(axis=1)
                - ratios.min(axis=1)
            ).gt(1e-8).sum()
        )

        if inconsistent:

            _issue(
                issues,
                dataset,
                symbol,
                "ohlc_adjustment_ratio_mismatch",
                "error",
                inconsistent
            )

        if index % 10 == 0 or index == total:

            print(
                f"[Validator 复权审计] "
                f"{index}/{total}",
                flush=True
            )

    print(
        f"[Validator 复权审计] 完成，"
        f"耗时 {time.perf_counter() - started:.2f}s",
        flush=True
    )

    return issues


# ============================================================
# 5. 完整审计入口
# ============================================================

def run_audit(
    data_dirs=None,
    database_path=None,
    price_jump_threshold=0.50
):
    """执行完整审计，返回 summary、coverage、issues。"""

    started = time.perf_counter()

    metadata = load_stock_metadata(
        database_path
    )

    data_dirs = data_dirs or DATASETS

    all_dates = set()
    datasets = {}

    coverage_rows = []
    issue_rows = []
    summary_rows = []

    print("\n" + "=" * 65)
    print("Validator 完整数据审计启动")
    print("=" * 65)

    for name, directory in data_dirs.items():

        print(
            f"\n[Validator] 当前数据层：{name}",
            flush=True
        )

        frames, coverage, issues, dates, totals = (
            audit_dataset(
                name,
                directory,
                price_jump_threshold
            )
        )

        datasets[name] = frames

        all_dates.update(dates)

        coverage_rows.extend(coverage)
        issue_rows.extend(issues)

        summary_rows.append({
            "dataset": name,
            **totals
        })

    # 生命周期元数据检查
    if metadata.empty or (
        metadata["list_date"].isna().all()
        and metadata["delist_date"].isna().all()
    ):

        for name, frames in datasets.items():

            if frames:

                _issue(
                    issue_rows,
                    name,
                    "",
                    "lifecycle_metadata_unavailable",
                    "info",
                    len(frames),
                    "stock_basic 未提供上市日或退市日。"
                )

    # 使用所有被审计数据的交易日期作为候选日历
    for name, frames in datasets.items():

        coverage, issues = audit_calendar_coverage(
            name,
            frames,
            all_dates,
            metadata
        )

        coverage_rows.extend(coverage)
        issue_rows.extend(issues)

    # 复权数据与 Raw 对比
    raw = datasets.get("Raw", {})

    for name in ("QFQ", "HFQ"):

        if name in datasets:

            if raw and datasets[name]:

                issue_rows.extend(
                    audit_adjustment_consistency(
                        raw,
                        datasets[name],
                        name
                    )
                )

            elif datasets[name]:

                _issue(
                    issue_rows,
                    name,
                    "",
                    "raw_comparison_unavailable",
                    "info",
                    1,
                    "本次运行未包含 Raw 数据。"
                )

    issues = pd.DataFrame(
        issue_rows,
        columns=[
            "dataset",
            "symbol",
            "category",
            "severity",
            "count",
            "detail"
        ]
    )

    summary = pd.DataFrame(
        summary_rows
    )

    coverage = pd.DataFrame(
        coverage_rows
    )

    if not summary.empty and not issues.empty:

        counts = (
            issues.groupby("dataset")
            .agg(
                issue_categories=("category", "nunique"),
                issue_records=("count", "sum")
            )
            .reset_index()
        )

        summary = (
            summary.merge(
                counts,
                on="dataset",
                how="left"
            )
            .fillna(0)
        )

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 65)
    print("Validator 审计完成")
    print("=" * 65)

    if not summary.empty:
        print(summary.to_string(index=False))

    if not issues.empty:

        print("\n问题分类统计：")

        print(
            issues.groupby(
                ["severity", "category"]
            )["count"].sum().to_string()
        )

    else:
        print("\n没有发现数据质量问题。")

    print(f"\n总耗时：{elapsed:.2f}s")

    return summary, coverage, issues


# ============================================================
# 6. 报告输出
# ============================================================

def write_reports(
    summary,
    coverage,
    issues,
    report_dir=None
):
    """输出三份 CSV 审计报告。"""

    report_dir = Path(
        report_dir or config.REPORT_DIR
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        report_dir / "validator_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    coverage.to_csv(
        report_dir / "validator_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    issues.to_csv(
        report_dir / "validator_issues.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\n[Validator] 报告已写入：{report_dir}",
        flush=True
    )


# ============================================================
# 7. 命令行入口
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="A股行情全量数据质量审计"
    )

    parser.add_argument(
        "--no-write-reports",
        action="store_true",
        help="只输出终端摘要，不生成 CSV 报告"
    )

    parser.add_argument(
        "--price-jump-threshold",
        type=float,
        default=0.50,
        help="价格跳变预警阈值"
    )

    args = parser.parse_args()

    if args.price_jump_threshold <= 0:
        raise ValueError(
            "--price-jump-threshold 必须大于 0"
        )

    summary, coverage, issues = run_audit(
        price_jump_threshold=args.price_jump_threshold
    )

    if not args.no_write_reports:

        write_reports(
            summary,
            coverage,
            issues
        )


if __name__ == "__main__":
    main()
