
import pandas as pd
from pathlib import Path

# 所有文件均放在当前脚本所在目录
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "hs300_constituents_weekly.csv"

OUTPUT_INTERVALS = BASE_DIR / "hs300_membership_intervals.csv"
OUTPUT_EVENTS = BASE_DIR / "hs300_membership_events_timestamped.csv"

TIMEZONE = "+08:00"


def make_timestamp(date_str):
    """将日期转换为北京时间时间戳"""
    if pd.isna(date_str) or not date_str:
        return ""
    return f"{date_str}T00:00:00{TIMEZONE}"


def main():
    print("正在读取历史成分股快照...")

    df = pd.read_csv(INPUT_FILE, dtype=str)

    required = {"queryDate", "code", "code_name"}
    if not required.issubset(df.columns):
        raise ValueError(f"缺少必要字段：{required - set(df.columns)}")

    df = df.dropna(subset=["queryDate", "code"])
    df["queryDate"] = pd.to_datetime(
        df["queryDate"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    df = df.dropna(subset=["queryDate"])
    df = df.drop_duplicates(subset=["queryDate", "code"])

    dates = sorted(df["queryDate"].unique())

    if len(dates) < 2:
        raise ValueError("有效快照不足，无法计算调整事件")

    print(f"快照日期数量：{len(dates)}")
    print(f"起始日期：{dates[0]}")
    print(f"结束日期：{dates[-1]}")

    # 每个日期对应一份成分股字典
    snapshots = {}

    for d, group in df.groupby("queryDate"):
        snapshots[d] = dict(
            zip(group["code"], group["code_name"].fillna(""))
        )

    # 检查快照数量
    sizes = [len(x) for x in snapshots.values()]
    print(f"每期成分股数量范围：{min(sizes)} - {max(sizes)}")

    intervals = []
    events = []

    active = {}
    previous_codes = set()
    previous_date = None

    # 逐期比较成分股
    for index, current_date in enumerate(dates):
        current = snapshots[current_date]
        current_codes = set(current.keys())

        if index == 0:
            # 第一份快照仅作为历史基准，不视为新增事件
            for code, name in current.items():
                active[code] = {
                    "code": code,
                    "code_name": name,
                    "first_seen": current_date,
                    "last_seen": current_date,
                    "first_absent": "",
                    "entry_type": "历史起点已存在，真实纳入时间未知"
                }

            previous_codes = current_codes
            previous_date = current_date
            continue

        added = current_codes - previous_codes
        removed = previous_codes - current_codes

        # 新加入的股票
        for code in sorted(added):
            name = current[code]

            active[code] = {
                "code": code,
                "code_name": name,
                "first_seen": current_date,
                "last_seen": current_date,
                "first_absent": "",
                "entry_type": "观察到加入"
            }

            events.append({
                "code": code,
                "code_name": name,
                "event": "加入",
                "previous_snapshot_date": previous_date,
                "observed_snapshot_date": current_date,
                "event_timestamp": make_timestamp(current_date),
                "timestamp_semantics": "首次在周度快照中观察到该股票"
            })

        # 仍然在榜的股票，更新名称和最后观察日期
        for code in current_codes & previous_codes:
            if code in active:
                active[code]["last_seen"] = current_date
                if current[code]:
                    active[code]["code_name"] = current[code]

        # 被观察到剔除的股票
        for code in sorted(removed):
            record = active.pop(code, None)

            if record is None:
                continue

            record["first_absent"] = current_date

            events.append({
                "code": code,
                "code_name": record["code_name"],
                "event": "剔除",
                "previous_snapshot_date": previous_date,
                "observed_snapshot_date": current_date,
                "event_timestamp": make_timestamp(current_date),
                "timestamp_semantics": "首次在周度快照中观察到该股票缺席"
            })

            intervals.append(record)

        previous_codes = current_codes
        previous_date = current_date

    # 最后一份快照中仍在榜的股票
    for record in active.values():
        intervals.append(record)

    # 整理任期表
    interval_df = pd.DataFrame(intervals)

    interval_df = interval_df.rename(columns={
        "first_seen": "first_seen_at",
        "last_seen": "last_seen_at",
        "first_absent": "first_absent_at"
    })

    interval_df["first_seen_at"] = interval_df[
        "first_seen_at"
    ].apply(make_timestamp)

    interval_df["last_seen_at"] = interval_df[
        "last_seen_at"
    ].apply(make_timestamp)

    interval_df["first_absent_at"] = interval_df[
        "first_absent_at"
    ].apply(make_timestamp)

    interval_df["status"] = interval_df[
        "first_absent_at"
    ].apply(
        lambda x: "已观察到剔除" if x else "截至最后快照仍在榜"
    )

    interval_df = interval_df[[
        "code",
        "code_name",
        "first_seen_at",
        "last_seen_at",
        "first_absent_at",
        "entry_type",
        "status"
    ]]

    interval_df = interval_df.sort_values(
        ["code", "first_seen_at"]
    )

    # 整理事件表
    event_df = pd.DataFrame(events)

    if not event_df.empty:
        event_df = event_df.sort_values(
            ["observed_snapshot_date", "event", "code"]
        )

    # 保存结果
    interval_df.to_csv(
        OUTPUT_INTERVALS,
        index=False,
        encoding="utf-8-sig"
    )

    event_df.to_csv(
        OUTPUT_EVENTS,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== 整理完成 ==========")
    print(f"历史任期记录：{len(interval_df)}")
    print(f"加入事件：{(event_df['event'] == '加入').sum()}")
    print(f"剔除事件：{(event_df['event'] == '剔除').sum()}")

    print("\n生成文件：")
    print(OUTPUT_INTERVALS)
    print(OUTPUT_EVENTS)

    print("\n注意：时间戳是周度快照观察时间，不是官方精确生效时间。")


if __name__ == "__main__":
    main()
