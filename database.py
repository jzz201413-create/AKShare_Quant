
"""
database.py
A股量化研究数据库管理模块

职责：
1. 初始化 DuckDB 数据库及数据表
2. 更新当前 A 股证券基础信息
3. 查询股票基础信息
4. 记录数据采集日志

设计原则：
- Parquet 是行情数据的主要存储形式
- DuckDB 负责元数据、索引信息和采集日志
- 不覆盖已有行情文件
- 数据库初始化采用 IF NOT EXISTS，重复执行不会删除已有数据
"""

from datetime import datetime, date
from typing import Optional, Iterable

import duckdb

import config


# ============================================================
# 1. 数据库连接
# ============================================================

def get_connection(read_only: bool = False):
    """
    获取 DuckDB 连接。

    read_only=True 时以只读方式连接。
    """
    config.ensure_project_directories()

    return duckdb.connect(
        str(config.DATABASE_PATH),
        read_only=read_only
    )


# ============================================================
# 2. 初始化数据库
# ============================================================

def initialize_database():
    """
    初始化数据库及核心数据表。

    使用 CREATE TABLE IF NOT EXISTS，
    不会删除或覆盖已有表中的数据。
    """

    con = get_connection()

    try:
        # 股票基本信息
        con.execute("""
            CREATE TABLE IF NOT EXISTS stock_basic (
                symbol VARCHAR PRIMARY KEY,
                name VARCHAR,
                exchange VARCHAR,
                industry VARCHAR,
                list_date DATE,
                delist_date DATE,
                updated_at TIMESTAMP
            )
        """)

        # 股票日线行情
        # 注意：正式行情仍以 Parquet 文件为主
        con.execute("""
            CREATE TABLE IF NOT EXISTS stock_daily (
                symbol VARCHAR,
                trade_date DATE,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume DOUBLE,
                amount DOUBLE,
                adj_factor DOUBLE,
                PRIMARY KEY (symbol, trade_date)
            )
        """)

        # 指数日线行情
        con.execute("""
            CREATE TABLE IF NOT EXISTS index_daily (
                symbol VARCHAR,
                trade_date DATE,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume DOUBLE,
                amount DOUBLE,
                PRIMARY KEY (symbol, trade_date)
            )
        """)

        # 指数历史成分股
        con.execute("""
            CREATE TABLE IF NOT EXISTS index_constituents (
                index_code VARCHAR,
                stock_code VARCHAR,
                effective_date DATE,
                end_date DATE,
                PRIMARY KEY (
                    index_code,
                    stock_code,
                    effective_date
                )
            )
        """)

        # 数据采集日志
        con.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_log (
                id BIGINT PRIMARY KEY,
                dataset VARCHAR,
                symbol VARCHAR,
                start_date DATE,
                end_date DATE,
                status VARCHAR,
                row_count BIGINT,
                message VARCHAR,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        tables = con.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
        """).fetchall()

        print("=" * 50)
        print("A股量化数据库初始化完成")
        print(f"数据库位置：{config.DATABASE_PATH}")
        print("=" * 50)

        for table in tables:
            print(f"已存在的数据表：{table[0]}")

    finally:
        con.close()


# ============================================================
# 3. 股票代码与交易所识别
# ============================================================

def normalize_symbol(value) -> str:
    """统一股票代码为六位字符串。"""

    symbol = str(value).strip()

    if "." in symbol:
        symbol = symbol.split(".")[0]

    return symbol.zfill(6)


def get_exchange(symbol: str) -> str:
    """根据股票代码识别交易所。"""

    symbol = normalize_symbol(symbol)

    if symbol.startswith(("920", "4", "8")):
        return "BSE"

    if symbol.startswith("6"):
        return "SSE"

    if symbol.startswith(("0", "3")):
        return "SZSE"

    return "UNKNOWN"


# ============================================================
# 4. 更新股票基础信息
# ============================================================

def update_stock_basic():
    """
    从 AKShare 获取当前 A 股证券列表，
    并更新 DuckDB 中的 stock_basic 表。

    注意：
    - 不删除数据库中已有的股票记录
    - 不覆盖已有的行业、上市日期和退市日期
    - 仅更新本次接口能够提供的字段
    """

    import akshare as ak

    print("正在从 AKShare 获取当前 A 股证券列表...")

    df = ak.stock_zh_a_spot_em()

    required_columns = {"代码", "名称"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"AKShare 返回数据缺少必要字段：{missing}"
        )

    now = datetime.now()

    records = []

    for _, row in df.iterrows():

        symbol = normalize_symbol(row["代码"])
        name = str(row["名称"]).strip()

        if not symbol.isdigit() or len(symbol) != 6:
            continue

        if not name or name.lower() == "nan":
            continue

        records.append((
            symbol,
            name,
            get_exchange(symbol),
            now
        ))

    if not records:
        raise RuntimeError("没有获取到有效的股票基础信息。")

    con = get_connection()

    try:
        con.execute("BEGIN TRANSACTION")

        con.executemany("""
            INSERT INTO stock_basic (
                symbol,
                name,
                exchange,
                updated_at
            )
            VALUES (?, ?, ?, ?)

            ON CONFLICT (symbol) DO UPDATE SET
                name = EXCLUDED.name,
                exchange = EXCLUDED.exchange,
                updated_at = EXCLUDED.updated_at
        """, records)

        total = con.execute("""
            SELECT COUNT(*)
            FROM stock_basic
        """).fetchone()[0]

        exchange_stats = con.execute("""
            SELECT exchange, COUNT(*)
            FROM stock_basic
            GROUP BY exchange
            ORDER BY exchange
        """).fetchall()

        con.execute("COMMIT")

        print("\n股票基础信息更新完成")
        print(f"本次获取：{len(records)}")
        print(f"数据库证券总数：{total}")

        print("\n交易所分布：")

        for exchange, count in exchange_stats:
            print(f"{exchange}: {count}")

    except Exception:
        con.execute("ROLLBACK")
        raise

    finally:
        con.close()


# ============================================================
# 5. 查询股票基础信息
# ============================================================

def get_stock_basic(
    symbol: Optional[str] = None
):
    """
    查询股票基础信息。

    symbol=None：返回全部股票
    symbol='600519'：返回指定股票
    """

    con = get_connection(read_only=True)

    try:
        if symbol is None:

            return con.execute("""
                SELECT *
                FROM stock_basic
                ORDER BY symbol
            """).fetchdf()

        symbol = normalize_symbol(symbol)

        return con.execute("""
            SELECT *
            FROM stock_basic
            WHERE symbol = ?
        """, [symbol]).fetchdf()

    finally:
        con.close()


def get_stock_count() -> int:
    """获取数据库中的股票数量。"""

    con = get_connection(read_only=True)

    try:
        return con.execute("""
            SELECT COUNT(*)
            FROM stock_basic
        """).fetchone()[0]

    finally:
        con.close()


# ============================================================
# 6. 数据采集日志
# ============================================================

def log_ingestion(
    dataset: str,
    symbol: str,
    start_date: Optional[date],
    end_date: Optional[date],
    status: str,
    row_count: int = 0,
    message: str = ""
):
    """
    记录一次数据采集任务。

    status 建议使用：
    SUCCESS / FAILED / SKIPPED
    """

    con = get_connection()

    try:
        con.execute("BEGIN TRANSACTION")

        next_id = con.execute("""
            SELECT COALESCE(MAX(id), 0) + 1
            FROM ingestion_log
        """).fetchone()[0]

        con.execute("""
            INSERT INTO ingestion_log (
                id,
                dataset,
                symbol,
                start_date,
                end_date,
                status,
                row_count,
                message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            next_id,
            dataset,
            symbol,
            start_date,
            end_date,
            status,
            row_count,
            message
        ])

        con.execute("COMMIT")

    except Exception:
        con.execute("ROLLBACK")
        raise

    finally:
        con.close()


def get_ingestion_logs(
    dataset: Optional[str] = None,
    limit: int = 100
):
    """查询最近的数据采集日志。"""

    con = get_connection(read_only=True)

    try:
        if dataset is None:

            return con.execute("""
                SELECT *
                FROM ingestion_log
                ORDER BY id DESC
                LIMIT ?
            """, [limit]).fetchdf()

        return con.execute("""
            SELECT *
            FROM ingestion_log
            WHERE dataset = ?
            ORDER BY id DESC
            LIMIT ?
        """, [dataset, limit]).fetchdf()

    finally:
        con.close()


# ============================================================
# 7. 模块测试入口
# ============================================================

def main():

    print("\n请选择操作：")
    print("1. 初始化数据库")
    print("2. 更新股票基础信息")
    print("3. 查看股票数量")
    print("4. 查看股票基础信息")
    print("5. 查看最近采集日志")

    choice = input("\n请输入编号：").strip()

    if choice == "1":

        initialize_database()

    elif choice == "2":

        update_stock_basic()

    elif choice == "3":

        print(f"股票总数：{get_stock_count()}")

    elif choice == "4":

        symbol = input(
            "输入股票代码（直接回车查询全部）："
        ).strip()

        print(get_stock_basic(symbol or None))

    elif choice == "5":

        print(get_ingestion_logs())

    else:

        print("无效选项。")


if __name__ == "__main__":
    main()
