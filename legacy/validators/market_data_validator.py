
from pathlib import Path
from datetime import datetime
import csv
import duckdb
import sys

# ============================================================
# A股全市场日线数据质量检查器
# Version 2.0
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "Raw" / "Stock_Daily"
REPORT_DIR = BASE_DIR / "Data" / "Reports"

STOCK_REPORT = REPORT_DIR / "stock_quality_report.csv"
ERROR_REPORT = REPORT_DIR / "validation_errors.csv"
SUMMARY_REPORT = REPORT_DIR / "market_quality_summary.csv"

# 单项异常明细最大输出数量
MAX_DETAIL_PER_CHECK = 100000

# 必须存在的字段
REQUIRED_COLUMNS = [
    "trade_date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "symbol"
]

# ============================================================
# 工具函数
# ============================================================


def sql_path(path):
    """安全转换文件路径为 SQL 字符串"""
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def sql_string(value):
    """安全转换字符串为 SQL 字面量"""
    return "'" + str(value).replace("'", "''") + "'"


def write_csv(path, headers, rows):
    """写入 UTF-8 CSV"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def new_result(code, filename):
    """初始化单只股票检查结果"""
    return {
        "symbol": code,
        "file": filename,
        "rows": 0,
        "unique_dates": 0,
        "duplicate_dates": 0,
        "duplicate_rows": 0,
        "null_rows": 0,
        "invalid_ohlc": 0,
        "invalid_price": 0,
        "negative_volume": 0,
        "negative_amount": 0,
        "invalid_numeric": 0,
        "symbol_mismatch": 0,
        "start_date": "",
        "end_date": "",
        "status": "PENDING",
        "message": ""
    }


def add_error(errors, code, trade_date, issue, detail):
    errors.append({
        "symbol": code,
        "trade_date": str(trade_date or ""),
        "issue": issue,
        "detail": str(detail)
    })


# ============================================================
# 单只股票检查
# ============================================================

def check_stock(con, file_path):

    code = file_path.stem
    result = new_result(code, file_path.name)
    errors = []

    path = sql_path(file_path)
    table = f"read_parquet('{path}')"
    code_literal = sql_string(code)

    # --------------------------------------------------------
    # 1. 检查文件结构
    # --------------------------------------------------------

    try:
        schema = con.execute(
            f"DESCRIBE SELECT * FROM {table}"
        ).fetchall()

        columns = {row[0] for row in schema}

        missing = set(REQUIRED_COLUMNS) - columns

        if missing:
            result["status"] = "SCHEMA_ERROR"
            result["message"] = (
                "缺少必要字段：" + ",".join(sorted(missing))
            )

            add_error(
                errors,
                code,
                "",
                "SCHEMA_ERROR",
                result["message"]
            )

            return result, errors

    except Exception as e:
        result["status"] = "READ_ERROR"
        result["message"] = str(e)

        add_error(
            errors,
            code,
            "",
            "READ_ERROR",
            e
        )

        return result, errors

    # --------------------------------------------------------
    # 2. 基础数据统计
    # --------------------------------------------------------

    try:

        stats = con.execute(f"""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT trade_date) AS unique_dates,

                MIN(trade_date) AS start_date,

                MAX(trade_date) AS end_date,

                SUM(CASE WHEN
                    trade_date IS NULL
                    OR open IS NULL
                    OR close IS NULL
                    OR high IS NULL
                    OR low IS NULL
                    OR volume IS NULL
                    OR amount IS NULL
                    OR symbol IS NULL
                    THEN 1 ELSE 0 END) AS null_rows,

                SUM(CASE WHEN
                    open IS NOT NULL
                    AND close IS NOT NULL
                    AND high IS NOT NULL
                    AND low IS NOT NULL
                    AND (
                        high < GREATEST(open, close, low)
                        OR low > LEAST(open, close, high)
                    )
                    THEN 1 ELSE 0 END) AS invalid_ohlc,

                SUM(CASE WHEN
                    open <= 0
                    OR close <= 0
                    OR high <= 0
                    OR low <= 0
                    THEN 1 ELSE 0 END) AS invalid_price,

                SUM(CASE WHEN
                    volume < 0
                    THEN 1 ELSE 0 END) AS negative_volume,

                SUM(CASE WHEN
                    amount < 0
                    THEN 1 ELSE 0 END) AS negative_amount,

                SUM(CASE WHEN
                    (open IS NOT NULL AND NOT isfinite(open))
                    OR (close IS NOT NULL AND NOT isfinite(close))
                    OR (high IS NOT NULL AND NOT isfinite(high))
                    OR (low IS NOT NULL AND NOT isfinite(low))
                    OR (amount IS NOT NULL AND NOT isfinite(amount))
                    THEN 1 ELSE 0 END) AS invalid_numeric,

                SUM(CASE WHEN
                    symbol IS NOT NULL
                    AND TRIM(symbol) <> {code_literal}
                    THEN 1 ELSE 0 END) AS symbol_mismatch

            FROM {table}

        """).fetchone()

        (
            result["rows"],
            result["unique_dates"],
            start_date,
            end_date,
            result["null_rows"],
            result["invalid_ohlc"],
            result["invalid_price"],
            result["negative_volume"],
            result["negative_amount"],
            result["invalid_numeric"],
            result["symbol_mismatch"]
        ) = stats

        # 处理空文件
        if result["rows"] == 0:
            result["status"] = "EMPTY"
            result["message"] = "文件没有记录"
            return result, errors

        result["start_date"] = str(start_date or "")
        result["end_date"] = str(end_date or "")

    except Exception as e:

        result["status"] = "READ_ERROR"
        result["message"] = str(e)

        add_error(
            errors,
            code,
            "",
            "STATISTICS_ERROR",
            e
        )

        return result, errors

    # --------------------------------------------------------
    # 3. 重复交易日期检查
    # --------------------------------------------------------

    query_errors = False

    try:

        duplicate_stats = con.execute(f"""
            SELECT
                COUNT(*),
                COALESCE(SUM(n - 1), 0)
            FROM (
                SELECT trade_date, COUNT(*) AS n
                FROM {table}
                WHERE trade_date IS NOT NULL
                GROUP BY trade_date
                HAVING COUNT(*) > 1
            ) t
        """).fetchone()

        result["duplicate_dates"] = duplicate_stats[0]
        result["duplicate_rows"] = duplicate_stats[1]

        duplicate_details = con.execute(f"""
            SELECT
                CAST(trade_date AS VARCHAR),
                COUNT(*) AS n
            FROM {table}
            WHERE trade_date IS NOT NULL
            GROUP BY trade_date
            HAVING COUNT(*) > 1
            ORDER BY trade_date
            LIMIT {MAX_DETAIL_PER_CHECK}
        """).fetchall()

        for trade_date, count in duplicate_details:
            add_error(
                errors,
                code,
                trade_date,
                "DUPLICATE_DATE",
                f"该交易日期出现 {count} 条记录"
            )

    except Exception as e:

        query_errors = True

        add_error(
            errors,
            code,
            "",
            "CHECK_QUERY_ERROR",
            f"重复日期检查失败：{e}"
        )

    # --------------------------------------------------------
    # 4. 其他异常检查
    # --------------------------------------------------------

    checks = [

        (
            "NULL_VALUE",
            """
            trade_date IS NULL
            OR open IS NULL
            OR close IS NULL
            OR high IS NULL
            OR low IS NULL
            OR volume IS NULL
            OR amount IS NULL
            OR symbol IS NULL
            """,
            "核心字段存在空值"
        ),

        (
            "INVALID_OHLC",
            """
            open IS NOT NULL
            AND close IS NOT NULL
            AND high IS NOT NULL
            AND low IS NOT NULL
            AND (
                high < GREATEST(open, close, low)
                OR low > LEAST(open, close, high)
            )
            """,
            "OHLC价格关系异常"
        ),

        (
            "INVALID_PRICE",
            """
            open <= 0
            OR close <= 0
            OR high <= 0
            OR low <= 0
            """,
            "价格小于或等于零"
        ),

        (
            "NEGATIVE_VOLUME",
            "volume < 0",
            "成交量为负数"
        ),

        (
            "NEGATIVE_AMOUNT",
            "amount < 0",
            "成交额为负数"
        ),

        (
            "INVALID_NUMERIC",
            """
            (open IS NOT NULL AND NOT isfinite(open))
            OR (close IS NOT NULL AND NOT isfinite(close))
            OR (high IS NOT NULL AND NOT isfinite(high))
            OR (low IS NOT NULL AND NOT isfinite(low))
            OR (amount IS NOT NULL AND NOT isfinite(amount))
            """,
            "数值包含 NaN 或 Infinity"
        ),

        (
            "SYMBOL_MISMATCH",
            f"""
            symbol IS NOT NULL
            AND TRIM(symbol) <> {code_literal}
            """,
            "文件股票代码与内部代码不一致"
        )

    ]

    # --------------------------------------------------------
    # 5. 执行异常明细查询
    # --------------------------------------------------------

    for issue, condition, detail in checks:

        try:

            query = f"""
                SELECT CAST(trade_date AS VARCHAR)
                FROM {table}
                WHERE {condition}
                LIMIT {MAX_DETAIL_PER_CHECK}
            """

            records = con.execute(query).fetchall()

            for record in records:

                add_error(
                    errors,
                    code,
                    record[0],
                    issue,
                    detail
                )

        except Exception as e:

            query_errors = True

            add_error(
                errors,
                code,
                "",
                "CHECK_QUERY_ERROR",
                f"{issue} 检查失败：{e}"
            )

    # --------------------------------------------------------
    # 6. 最终质量判断
    # --------------------------------------------------------

    if query_errors:

        result["status"] = "CHECK_ERROR"
        result["message"] = "部分检查项目执行失败"

    elif any([
        result["duplicate_rows"],
        result["null_rows"],
        result["invalid_ohlc"],
        result["invalid_price"],
        result["negative_volume"],
        result["negative_amount"],
        result["invalid_numeric"],
        result["symbol_mismatch"]
    ]):

        result["status"] = "ERROR"
        result["message"] = "发现数据异常"

    else:

        result["status"] = "PASS"
        result["message"] = "所有已配置检查通过"

    return result, errors


# ============================================================
# 全市场检查
# ============================================================

def main():

    print("=" * 65)
    print("              A股全市场日线数据质量检查器")
    print("                       Version 2.0")
    print("=" * 65)

    print(f"行情目录：{DATA_DIR}")
    print(f"报告目录：{REPORT_DIR}")

    if not DATA_DIR.exists():

        print("\n错误：行情目录不存在！")
        sys.exit(1)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.rglob("*.parquet"))

    if not files:

        print("\n没有找到 Parquet 文件！")
        sys.exit(1)

    print(f"\n发现 {len(files)} 个 Parquet 文件")
    print("开始检查...\n")

    stock_results = []
    all_errors = []

    con = duckdb.connect()

    try:

        for index, file_path in enumerate(files, 1):

            code = file_path.stem

            print(
                f"[{index}/{len(files)}] {code}",
                end=" ",
                flush=True
            )

            result, errors = check_stock(
                con,
                file_path
            )

            stock_results.append(result)
            all_errors.extend(errors)

            print(
                f"记录:{result['rows']:,} "
                f"重复日期:{result['duplicate_dates']} "
                f"重复记录:{result['duplicate_rows']} "
                f"状态:{result['status']}"
            )

    finally:

        con.close()

    # ========================================================
    # 7. 生成股票级报告
    # ========================================================

    stock_fields = list(stock_results[0].keys())

    write_csv(
        STOCK_REPORT,
        stock_fields,
        stock_results
    )

    # ========================================================
    # 8. 生成异常明细报告
    # ========================================================

    error_fields = [
        "symbol",
        "trade_date",
        "issue",
        "detail"
    ]

    write_csv(
        ERROR_REPORT,
        error_fields,
        all_errors
    )

    # ========================================================
    # 9. 全市场汇总
    # ========================================================

    total_files = len(files)

    total_rows = sum(
        x["rows"] for x in stock_results
    )

    total_duplicate_dates = sum(
        x["duplicate_dates"] for x in stock_results
    )

    total_duplicate_rows = sum(
        x["duplicate_rows"] for x in stock_results
    )

    passed = sum(
        x["status"] == "PASS"
        for x in stock_results
    )

    failed = sum(
        x["status"] == "ERROR"
        for x in stock_results
    )

    check_error = sum(
        x["status"] == "CHECK_ERROR"
        for x in stock_results
    )

    read_error = sum(
        x["status"] == "READ_ERROR"
        for x in stock_results
    )

    schema_error = sum(
        x["status"] == "SCHEMA_ERROR"
        for x in stock_results
    )

    empty = sum(
        x["status"] == "EMPTY"
        for x in stock_results
    )

    summary = [{

        "check_time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "total_files": total_files,
        "total_records": total_rows,

        "duplicate_dates": total_duplicate_dates,
        "duplicate_rows": total_duplicate_rows,

        "passed": passed,
        "failed": failed,
        "check_error": check_error,
        "read_error": read_error,
        "schema_error": schema_error,
        "empty": empty,

        "error_details": len(all_errors)

    }]

    write_csv(
        SUMMARY_REPORT,
        list(summary[0].keys()),
        summary
    )

    # ========================================================
    # 10. 控制台输出
    # ========================================================

    print("\n" + "=" * 65)
    print("                    全市场检查完成")
    print("=" * 65)

    print(f"股票文件总数：{total_files:,}")
    print(f"行情记录总数：{total_rows:,}")

    print(f"重复交易日期：{total_duplicate_dates:,}")
    print(f"重复记录总数：{total_duplicate_rows:,}")

    print("-" * 65)

    print(f"检查通过：{passed}")
    print(f"数据异常：{failed}")
    print(f"检查错误：{check_error}")
    print(f"文件读取错误：{read_error}")
    print(f"结构错误：{schema_error}")
    print(f"无数据文件：{empty}")

    print("-" * 65)

    print(f"异常明细数量：{len(all_errors):,}")

    print("\n报告文件：")

    print(f"1. {STOCK_REPORT}")
    print(f"2. {ERROR_REPORT}")
    print(f"3. {SUMMARY_REPORT}")

    print("=" * 65)

    if failed or check_error or read_error or schema_error:
        print("\n检查未完全通过，请查看异常报告。")
    else:
        print("\n所有文件均已完成检查，没有发现已配置规则下的数据异常。")


# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\n用户中断检查。")

    except Exception as e:
        print(f"\n程序发生错误：{e}")
        raise
