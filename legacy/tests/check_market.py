import akshare as ak

print("正在获取A股市场数据...")

df = ak.stock_zh_a_spot_em()

print("\n========== 数据完整性检查 ==========")

print("总记录数：", len(df))
print("字段：", df.columns.tolist())
print("重复股票代码：", df["代码"].duplicated().sum())
print("代码唯一数量：", df["代码"].nunique())

print("\n========== 前20条记录 ==========")

print(df[["代码", "名称"]].head(20))

print("\n========== 证券类型检查 ==========")

print(
    "名称包含ETF、LOF或债券的记录数：",
    df["名称"].str.contains(
        "ETF|LOF|债券",
        case=False,
        na=False
    ).sum()
)

print("\n检查完成！")