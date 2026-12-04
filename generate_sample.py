import pandas as pd
from pathlib import Path

# 100只人工选定的历史沪深300代表性股票
# 格式：股票代码、行业类别

stocks = [
    # 银行（11）
    ("sh.600036","银行"),("sh.601398","银行"),
    ("sh.601288","银行"),("sh.601988","银行"),
    ("sh.601939","银行"),("sh.601166","银行"),
    ("sh.601328","银行"),("sz.000001","银行"),
    ("sh.600000","银行"),("sh.601169","银行"),
    ("sz.002142","银行"),

    # 保险与证券（10）
    ("sh.601318","保险"),("sh.601628","保险"),
    ("sh.601601","保险"),("sh.601336","保险"),
    ("sh.600030","证券"),("sh.601688","证券"),
    ("sh.600837","证券"),("sh.600999","证券"),
    ("sz.000776","证券"),("sh.601377","证券"),

    # 消费与汽车（13）
    ("sh.600519","食品饮料"),("sz.000858","食品饮料"),
    ("sz.000568","食品饮料"),("sh.600809","食品饮料"),
    ("sh.600887","食品饮料"),("sz.000895","食品饮料"),
    ("sz.000333","家用电器"),("sz.000651","家用电器"),
    ("sh.600600","食品饮料"),("sh.600690","家用电器"),
    ("sh.600104","汽车"),("sz.000625","汽车"),
    ("sz.002594","汽车"),

    # 医药生物（10）
    ("sh.600276","医药生物"),("sh.600085","医药生物"),
    ("sh.600196","医药生物"),("sz.000538","医药生物"),
    ("sz.000423","医药生物"),("sz.002007","医药生物"),
    ("sz.000963","医药生物"),("sh.600332","医药生物"),
    ("sh.601607","医药生物"),("sz.000999","医药生物"),

    # 信息技术与电子（15）
    ("sz.000063","通信"),("sh.600050","通信"),
    ("sz.002415","计算机"),("sh.600588","计算机"),
    ("sz.002230","计算机"),("sz.002475","电子"),
    ("sz.002241","电子"),("sh.600183","电子"),
    ("sz.000725","电子"),("sh.600406","电力设备"),
    ("sh.600111","有色金属"),("sh.600118","国防军工"),
    ("sh.600703","电子"),("sz.000100","电子"),
    ("sh.600100","计算机"),

    # 工业与高端制造（15）
    ("sh.600031","工程机械"),("sz.000425","工程机械"),
    ("sz.000157","工程机械"),("sz.000338","汽车零部件"),
    ("sh.600660","汽车零部件"),("sh.601766","轨道交通"),
    ("sh.601668","建筑工程"),("sh.601390","建筑工程"),
    ("sh.601186","建筑工程"),("sh.601800","建筑工程"),
    ("sh.601669","建筑工程"),("sh.600741","汽车零部件"),
    ("sh.600089","电力设备"),("sh.600875","电力设备"),
    ("sh.600893","国防军工"),

    # 能源与公用事业（8）
    ("sh.600028","石油石化"),("sh.601857","石油石化"),
    ("sh.601088","煤炭"),("sh.601225","煤炭"),
    ("sh.600900","电力"),("sh.600795","电力"),
    ("sh.600011","电力"),("sh.600886","电力"),

    # 材料与资源（7）
    ("sh.601899","有色金属"),("sh.600362","有色金属"),
    ("sh.600309","基础化工"),("sh.600585","建筑材料"),
    ("sh.601600","有色金属"),("sh.600489","黄金"),
    ("sh.600547","黄金"),

    # 交通运输（6）
    ("sh.600009","机场"),("sh.600018","港口"),
    ("sh.601111","航空运输"),("sh.601919","航运"),
    ("sh.600115","航空运输"),("sh.601006","铁路运输"),

    # 房地产及综合商业（5）
    ("sz.000002","房地产"),("sh.600048","房地产"),
    ("sh.600383","房地产"),("sh.600415","商业贸易"),
    ("sh.600153","综合商业")
]

assert len(stocks) == 100
assert len(set(code for code, _ in stocks)) == 100

# 自动寻找历史成分股文件
files = list(Path(".").rglob("hs300_constituents_weekly.csv"))
if not files:
    raise FileNotFoundError("找不到 hs300_constituents_weekly.csv")

source = files[0]
print("读取:", source)

df = pd.read_csv(source, dtype={"code": str})
df["code"] = df["code"].str.strip()
df["updateDate"] = pd.to_datetime(df["updateDate"])

# 统计历史入选次数
total_weeks = df["updateDate"].nunique()

history = (
    df.groupby("code")
    .agg(
        name=("code_name", "first"),
        snapshot_count=("updateDate", "nunique"),
        first_seen=("updateDate", "min"),
        last_seen=("updateDate", "max")
    )
    .reset_index()
)

history["history_ratio"] = (
    history["snapshot_count"] / total_weeks
)

# 合并人工选定的100只股票
selection = pd.DataFrame(
    stocks, columns=["code", "industry"]
)

result = selection.merge(
    history,
    on="code",
    how="left",
    validate="one_to_one"
)

# 检查是否全部存在于历史股票池
missing = result[result["name"].isna()]

if not missing.empty:
    raise RuntimeError(
        "以下股票不在历史成分股文件中：\n"
        + missing["code"].to_string(index=False)
    )

result["sample_id"] = range(1, 101)
result["required_layers"] = "Raw;QFQ;HFQ"
result["selection_basis"] = "人工行业代表性抽样"

result = result[
    [
        "sample_id",
        "code",
        "name",
        "industry",
        "snapshot_count",
        "history_ratio",
        "first_seen",
        "last_seen",
        "required_layers",
        "selection_basis"
    ]
]

result["first_seen"] = result["first_seen"].dt.strftime("%Y-%m-%d")
result["last_seen"] = result["last_seen"].dt.strftime("%Y-%m-%d")

output = Path("representative_100.csv")

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 完成 ==========")
print("样本数量:", len(result))
print("行业数量:", result["industry"].nunique())
print("历史快照数量:", total_weeks)
print("输出文件:", output.resolve())

print("\n行业分布:")
print(result["industry"].value_counts().to_string())

print("\n前10只:")
print(result.head(10).to_string(index=False))
