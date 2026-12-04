
import akshare as ak
import pandas as pd

print("AKShare版本：", ak.__version__)

if not hasattr(ak, "index_stock_hist"):
    print("当前AKShare版本没有 index_stock_hist 接口")
    print("需要进一步确认接口版本或替代方案")
    raise SystemExit(1)

print("\n正在获取沪深300历史成分股...")

df = ak.index_stock_hist(symbol="sh000300")

if df is None or df.empty:
    print("接口没有返回数据")
    raise SystemExit(1)

print("\n字段：")
print(df.columns.tolist())

print("\n数据规模：")
print("记录数：", len(df))
print("股票数量：", df["stock_code"].nunique())

print("\n日期范围：")
print("最早纳入：", df["in_date"].min())
print("最晚调出：", df["out_date"].max())

print("\n前20条数据：")
print(df.head(20).to_string(index=False))

print("\n后20条数据：")
print(df.tail(20).to_string(index=False))

df.to_csv(
    "csi300_history_test.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n已保存 csi300_history_test.csv")
