
from pathlib import Path
import duckdb

# 项目根目录
ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT / "Database"
DB_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DB_DIR / "ashare.duckdb"

con = duckdb.connect(str(DB_PATH))

# 1. 股票基本信息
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

# 2. 股票日线行情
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

# 3. 指数日线行情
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

# 4. 指数历史成分股
con.execute("""
CREATE TABLE IF NOT EXISTS index_constituents (
    index_code VARCHAR,
    stock_code VARCHAR,
    effective_date DATE,
    end_date DATE,
    PRIMARY KEY (index_code, stock_code, effective_date)
)
""")

# 5. 数据采集记录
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

# 检查数据库
tables = con.execute("""
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'main'
ORDER BY table_name
""").fetchall()

print("=" * 45)
print("A股量化数据库初始化完成")
print(f"数据库位置：{DB_PATH}")
print("=" * 45)

for table in tables:
    print("已创建表：", table[0])

con.close()
