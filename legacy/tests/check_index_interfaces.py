import akshare as ak

print("AKShare:", ak.__version__)

keywords = [
    "指数 成分",
    "指数 历史 成分",
    "沪深300 成分",
    "index_stock_hist",
]

for keyword in keywords:
    print(f"\n{'=' * 60}")
    print(f"检索：{keyword}")

    try:
        result = ak.search(keyword)
        print(result)
    except Exception as e:
        print("检索失败：", repr(e))

print("\n旧接口迁移信息：")
try:
    print(ak.renamed_info("index_stock_hist"))
except Exception as e:
    print(repr(e))
