
import akshare as ak
import duckdb
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "Database" / "ashare.duckdb"

print("正在获取市场证券列表...")
df = ak.stock_zh_a_spot_em()

# 统一代码格式
df["代码"] = df["代码"].astype(str).str.zfill(6)

# 根据代码识别交易所
def get_exchange(code):
    if code.startswith(("920", "4", "8")):
        return "BSE"
    elif code.startswith(("6",)):
        return "SSE"
    elif code.startswith(("0", "3")):
        return "SZSE"
    else:
        return "UNKNOWN"

basic = pd.DataFrame({
    "symbol": df["代码"],
    "name": df["名称"],
    "exchange": df["代码"].apply(get_exchange),
    "industry": None,
    "list_date": None,
    "delist_date": None,
    "updated_at": datetime.now()
})

# 检查重复
basic = basic.drop_duplicates(subset=["symbol"])

con = duckdb.connect(str(DB_PATH))

con.register("new_basic", basic)

con.execute("""
INSERT INTO stock_basic
SELECT * FROM new_basic
ON CONFLICT (symbol) DO UPDATE SET
    name = EXCLUDED.name,
    exchange = EXCLUDED.exchange,
    updated_at = EXCLUDED.updated_at
""")

count = con.execute(
    "SELECT COUNT(*) FROM stock_basic"
).fetchone()[0]

print("\n证券基本信息更新完成！")
print("本次获取：", len(basic))
print("数据库证券总数：", count)

print("\n交易所分布：")
print(con.execute("""
SELECT exchange, COUNT(*)
FROM stock_basic
GROUP BY exchange
ORDER BY exchange
""").fetchdf())

con.close()
