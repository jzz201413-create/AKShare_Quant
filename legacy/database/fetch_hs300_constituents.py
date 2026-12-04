
import baostock as bs
import pandas as pd
from datetime import date, timedelta
from pathlib import Path
import time

START = date(2005, 4, 8)
END = date.today()
OUT = Path("data")
OUT.mkdir(exist_ok=True)


def mondays(start, end):
    current = start + timedelta(days=(7 - start.weekday()) % 7)
    while current <= end:
        yield current
        current += timedelta(days=7)


lg = bs.login()
if lg.error_code != "0":
    raise RuntimeError(f"BaoStock 登录失败：{lg.error_msg}")

snapshots = []
try:
    dates = list(mondays(START, END))
    for i, d in enumerate(dates, 1):
        rs = bs.query_hs300_stocks(date=d.isoformat())

        if rs.error_code != "0":
            print(f"[失败] {d}: {rs.error_msg}")
            continue

        rows = []
        while rs.next():
            rows.append(rs.get_row_data())

        if rows:
            df = pd.DataFrame(rows, columns=rs.fields)
            df["queryDate"] = d.isoformat()
            snapshots.append(df)
            print(f"[{i}/{len(dates)}] {d}: {len(df)} 只")
        else:
            print(f"[{i}/{len(dates)}] {d}: 无数据")

        time.sleep(0.15)
finally:
    bs.logout()

if not snapshots:
    raise RuntimeError("没有获取到任何历史成分股数据")

all_df = pd.concat(snapshots, ignore_index=True)
all_df = all_df.drop_duplicates(
    subset=["queryDate", "code"]
).sort_values(["queryDate", "code"])

all_df.to_csv(
    OUT / "hs300_constituents_weekly.csv",
    index=False,
    encoding="utf-8-sig"
)

# 按查询日期比较相邻快照，提取纳入和剔除事件
events = []
previous = set()
previous_date = None

for query_date, group in all_df.groupby("queryDate", sort=True):
    current = set(group["code"])
    names = dict(zip(group["code"], group["code_name"]))

    if previous_date is not None:
        for code in sorted(current - previous):
            events.append({
                "code": code,
                "code_name": names.get(code, ""),
                "event": "加入",
                "effective_date": query_date
            })

        for code in sorted(previous - current):
            events.append({
                "code": code,
                "code_name": "",
                "event": "剔除",
                "effective_date": query_date
            })

    previous = current
    previous_date = query_date

pd.DataFrame(events).to_csv(
    OUT / "hs300_membership_changes.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n采集完成")
print("最早快照：", all_df["queryDate"].min())
print("最晚快照：", all_df["queryDate"].max())
print("快照数量：", all_df["queryDate"].nunique())
print("快照记录：", len(all_df))
print("调整事件：", len(events))
