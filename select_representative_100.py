import pandas as pd
import numpy as np
import akshare as ak
from pathlib import Path
import re
import sys

ROOT = Path.cwd()
N = 100

# 1. 查找历史沪深300周度快照
files = list(ROOT.rglob("hs300_constituents_weekly*.csv"))
if not files:
    raise FileNotFoundError("找不到 hs300_constituents_weekly.csv")

exact = [p for p in files if p.name == "hs300_constituents_weekly.csv"]
membership_file = exact[0] if exact else max(files, key=lambda p: p.stat().st_mtime)

print("历史成分股文件:", membership_file)

w = pd.read_csv(membership_file, dtype={"code": str})
w["updateDate"] = pd.to_datetime(w["updateDate"])
w["code6"] = w["code"].str.extract(r"(\d{6})")

total_snapshots = w["updateDate"].nunique()

hist = (
    w.groupby("code6")
    .agg(
        code=("code", "last"),
        name=("code_name", "last"),
        snapshot_count=("updateDate", "nunique"),
        first_seen=("updateDate", "min"),
        last_seen=("updateDate", "max")
    )
    .reset_index()
)

hist["history_ratio"] = hist["snapshot_count"] / total_snapshots

print("历史候选股票:", len(hist))
print("周度快照:", total_snapshots)

# 2. 定位三种复权数据目录
layer_dirs = {
    "Raw": ROOT / "Data" / "Raw" / "Stock_Daily",
    "QFQ": ROOT / "Data" / "QFQ",
    "HFQ": ROOT / "Data" / "HFQ" / "Stock_Daily"
}

# 3. 建立 Parquet 文件索引
def build_index(directory):
    if not directory.exists():
        raise FileNotFoundError(f"数据目录不存在: {directory}")

    result = {}
    for p in directory.rglob("*.parquet"):
        match = re.search(r"(\d{6})", p.stem)
        if match:
            result.setdefault(match.group(1), p)
    return result

indexes = {
    layer: build_index(path)
    for layer, path in layer_dirs.items()
}

print("三层 Parquet 文件数量:")
for layer, idx in indexes.items():
    print(layer, len(idx))

# 4. 审计三层数据
def inspect_parquet(path):
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return None

        date_col = next(
            (c for c in df.columns
             if str(c).lower() in
             ["date", "日期", "trade_date", "datetime", "$date"]),
            None
        )

        start = ""
        end = ""

        if date_col is not None:
            dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
            if len(dates):
                start = str(dates.min().date())
                end = str(dates.max().date())

        return {
            "rows": len(df),
            "start": start,
            "end": end
        }
    except Exception:
        return None

records = []

for _, row in hist.iterrows():
    code = row["code6"]

    if pd.isna(code):
        continue

    audit = {}
    valid = True

    for layer in ["Raw", "QFQ", "HFQ"]:
        path = indexes[layer].get(code)

        if path is None:
            valid = False
            break

        result = inspect_parquet(path)

        if result is None:
            valid = False
            break

        audit[layer] = result

    if valid:
        records.append({
            **row.to_dict(),
            "Raw_rows": audit["Raw"]["rows"],
            "QFQ_rows": audit["QFQ"]["rows"],
            "HFQ_rows": audit["HFQ"]["rows"],
            "Raw_start": audit["Raw"]["start"],
            "Raw_end": audit["Raw"]["end"],
            "QFQ_start": audit["QFQ"]["start"],
            "QFQ_end": audit["QFQ"]["end"],
            "HFQ_start": audit["HFQ"]["start"],
            "HFQ_end": audit["HFQ"]["end"]
        })

eligible = pd.DataFrame(records)

print("三层数据均可读取的股票:", len(eligible))

if len(eligible) < N:
    raise RuntimeError(
        f"只有 {len(eligible)} 只股票通过三层数据审计，不足100只。"
    )

# 5. 获取行业、市值、成交额
print("正在获取 AKShare 股票基础信息...")

spot = ak.stock_zh_a_spot_em()

def find_column(columns, keywords):
    for c in columns:
        if any(k in str(c) for k in keywords):
            return c
    return None

code_col = find_column(spot.columns, ["代码"])
industry_col = find_column(spot.columns, ["行业"])
cap_col = find_column(spot.columns, ["总市值"])
turnover_col = find_column(spot.columns, ["成交额"])

if not all([code_col, industry_col, cap_col, turnover_col]):
    raise RuntimeError(
        "AKShare 返回字段不完整，请检查 stock_zh_a_spot_em 的列名。"
    )

spot["code6"] = spot[code_col].astype(str).str.zfill(6)
spot["market_cap"] = pd.to_numeric(spot[cap_col], errors="coerce")
spot["turnover"] = pd.to_numeric(spot[turnover_col], errors="coerce")
spot["industry"] = spot[industry_col].fillna("历史/未匹配")

eligible = eligible.merge(
    spot[["code6", "industry", "market_cap", "turnover"]],
    on="code6",
    how="left"
)

eligible["industry"] = eligible["industry"].fillna("历史/未匹配")

# 6. 行业内标准化评分
def rank_score(series):
    return series.rank(pct=True).fillna(0.5)

eligible["score"] = (
    eligible.groupby("industry")["market_cap"]
    .transform(rank_score) * 0.35
    +
    eligible.groupby("industry")["turnover"]
    .transform(rank_score) * 0.25
    +
    eligible.groupby("industry")["history_ratio"]
    .transform(rank_score) * 0.40
)

# 7. 按行业进行确定性分层抽样
groups = {
    name: group.sort_values(
        ["score", "code6"],
        ascending=[False, True]
    )
    for name, group in eligible.groupby("industry")
}

quotas = {name: 0 for name in groups}

# 先尽量保证每个行业有代表
for name in groups:
    quotas[name] = 1

# 剩余名额按行业规模的平方根进行分配
while sum(quotas.values()) < N:
    candidates = [
        name for name in groups
        if quotas[name] < len(groups[name])
    ]

    if not candidates:
        break

    best = max(
        candidates,
        key=lambda name:
            np.sqrt(len(groups[name])) / (quotas[name] + 1)
    )

    quotas[best] += 1

selected = []

for industry, quota in quotas.items():
    selected.append(groups[industry].head(quota))

result = pd.concat(selected).sort_values(
    ["industry", "score"],
    ascending=[True, False]
).head(N)

# 8. 输出 CSV
output = ROOT / "hs300_representative_100.csv"

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 筛选完成 ==========")
print("最终数量:", len(result))
print("行业数量:", result["industry"].nunique())
print("输出文件:", output)

print("\n行业分布:")
print(result["industry"].value_counts().to_string())

print("\n前20只:")
print(result[["code6", "name", "industry", "score"]]
      .head(20).to_string(index=False))

print("\nCSV 已生成。")
