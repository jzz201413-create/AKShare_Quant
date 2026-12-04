
"""
AShare_Quant - Universe Manager

职责：
1. 获取当前全市场 A 股股票池
2. 从项目根目录 CSV 文件读取股票池
3. 接收用户自定义股票池
4. 统一股票代码、名称和交易所字段

统一输出格式：
[
    {
        "symbol": "600000",
        "name": "浦发银行",
        "exchange": "SSE"
    }
]

本模块不负责行情采集，也不修改原始行情数据。
"""

from pathlib import Path
import re

import pandas as pd

from config import (
    PROJECT_ROOT,
    HS300_CONSTITUENTS_FILE,
    DEFAULT_UNIVERSE,
    UNIVERSE_OPTIONS,
)


# ============================================================
# 1. 股票代码标准化
# ============================================================

def normalize_symbol(value):
    """
    将不同来源的股票代码统一为六位数字。

    支持：
        600000
        sh.600000
        sz.000001
        bj.920001
        600000.0

    无法识别时返回 None。
    """

    if pd.isna(value):
        return None

    code = str(value).strip().lower()

    code = re.sub(r"^(sh|sz|bj)\.", "", code)

    if code.endswith(".0"):
        code = code[:-2]

    if not re.fullmatch(r"\d{6}", code):
        return None

    return code


def get_exchange(symbol):
    """根据股票代码识别交易所。"""

    if symbol.startswith(("6",)):
        return "SSE"

    if symbol.startswith(("0", "3")):
        return "SZSE"

    if symbol.startswith(("4", "8", "92")):
        return "BSE"

    return "UNKNOWN"


def make_stock(symbol, name=""):
    """构造统一股票记录。"""

    return {
        "symbol": symbol,
        "name": str(name).strip() if name else "",
        "exchange": get_exchange(symbol),
    }


def deduplicate_stocks(stocks):
    """按股票代码去重，保留首次出现的有效记录。"""

    result = {}

    for stock in stocks:
        symbol = normalize_symbol(stock.get("symbol"))

        if symbol is None:
            continue

        name = stock.get("name", "")
        name = "" if pd.isna(name) else str(name).strip()

        if symbol not in result:
            result[symbol] = make_stock(symbol, name)

            # 保留可选的股票池来源信息
            for key in ("universe_mode", "membership_intervals"):
                if key in stock:
                    result[symbol][key] = stock[key]

        elif name and not result[symbol]["name"]:
            result[symbol]["name"] = name

        elif (
            "membership_intervals" in stock
            and "membership_intervals" not in result[symbol]
        ):
            result[symbol]["membership_intervals"] = stock[
                "membership_intervals"
            ]
            result[symbol]["universe_mode"] = stock.get(
                "universe_mode", "historical_hs300"
            )

    return sorted(
        result.values(),
        key=lambda x: x["symbol"]
    )


# ============================================================
# 2. 当前全市场 A 股
# ============================================================

def get_current_all():
    """
    通过 AKShare 获取当前市场 A 股列表。

    使用：
        ak.stock_zh_a_spot_em()

    返回统一股票列表。
    """

    import akshare as ak

    print("正在通过 AKShare 获取当前 A 股股票列表...")

    df = ak.stock_zh_a_spot_em()

    if df is None or df.empty:
        raise RuntimeError("AKShare 未返回当前 A 股股票列表。")

    required = {"代码", "名称"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"当前股票列表缺少字段：{missing}"
        )

    stocks = []

    for _, row in df.iterrows():

        symbol = normalize_symbol(row["代码"])

        if symbol is None:
            continue

        # 只保留沪深北交易所的 A 股代码范围
        if not symbol.startswith(
            ("60", "68", "00", "30", "43", "83", "87", "92")
        ):
            continue

        stocks.append(
            make_stock(symbol, row["名称"])
        )

    stocks = deduplicate_stocks(stocks)

    if not stocks:
        raise RuntimeError("当前 A 股股票池为空。")

    print(f"当前 A 股股票数量：{len(stocks)}")

    return stocks


# ============================================================
# 3. 历史沪深300成分股并集（保留原功能）
# ============================================================

def find_hs300_file():
    """
    定位历史沪深300周度成分股文件。

    优先使用 config.py 中的标准路径。
    同时兼容旧程序曾经使用过的文件位置。
    """

    candidates = [
        HS300_CONSTITUENTS_FILE,

        PROJECT_ROOT / "hs300_constituents_weekly.csv",

        PROJECT_ROOT / "data" / "hs300_constituents_weekly.csv",

        PROJECT_ROOT / "Database" / "hs300_constituents_weekly.csv",

        PROJECT_ROOT / "database" / "hs300_constituents_weekly.csv",
    ]

    for path in candidates:

        if path.exists():
            print(f"找到历史沪深300成分股文件：{path}")
            return path

    searched = "\n".join(str(p) for p in candidates)

    raise FileNotFoundError(
        "找不到历史沪深300成分股文件。\n"
        "已检查以下位置：\n"
        + searched
    )


def get_historical_hs300():
    """
    从历史周度成分股快照中提取全部出现过的股票。

    注意：
    这里计算的是历史股票代码并集，
    不推断官方精确调入、调出日期。
    """

    file_path = find_hs300_file()

    df = pd.read_csv(
        file_path,
        dtype=str,
        encoding="utf-8-sig",
    )

    required = {"code"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"历史沪深300文件缺少字段：{missing}"
        )

    if "code_name" not in df.columns:
        df["code_name"] = ""

    if "queryDate" in df.columns:
        df["_query_date"] = pd.to_datetime(
            df["queryDate"],
            errors="coerce",
        )
    else:
        df["_query_date"] = pd.NaT

    df["symbol"] = df["code"].map(normalize_symbol)

    df = df.dropna(subset=["symbol"])

    # 按观察日期排序，保留每只股票最近一次出现时的名称
    df = df.sort_values("_query_date")

    latest = df.drop_duplicates(
        subset=["symbol"],
        keep="last",
    )

    # 周度快照不是官方调仓公告，不将不连续的观察区间直接合并
    intervals = {}

    for symbol, dates in (
        df.dropna(subset=["_query_date"])
        .groupby("symbol")["_query_date"]
    ):
        dates = sorted(
            pd.Timestamp(value).normalize()
            for value in dates.unique()
        )

        groups, current = [], []

        for value in dates:

            if current and (value - current[-1]).days > 14:
                groups.append(current)
                current = []

            current.append(value)

        if current:
            groups.append(current)

        intervals[symbol] = [
            {
                "start_date": group[0].date().isoformat(),
                "end_date": group[-1].date().isoformat(),
                "source": "hs300_weekly_snapshots"
            }
            for group in groups
        ]

    stocks = []

    for _, row in latest.iterrows():

        name = row["code_name"]

        if pd.isna(name):
            name = ""

        stock = make_stock(row["symbol"], name)

        member_intervals = intervals.get(row["symbol"])

        if member_intervals:
            stock["universe_mode"] = "historical_hs300"
            stock["membership_intervals"] = member_intervals

        stocks.append(stock)

    stocks = deduplicate_stocks(stocks)

    if not stocks:
        raise RuntimeError("历史沪深300股票池为空。")

    print(f"历史沪深300股票并集：{len(stocks)} 只")

    print(
        f"快照覆盖："
        f"{df['_query_date'].min()} 至 "
        f"{df['_query_date'].max()}"
    )

    return stocks


# ============================================================
# 4. 从项目根目录 CSV 文件读取股票池
# ============================================================

def get_csv_universe_interactive():
    """
    扫描项目根目录下的 CSV 文件，让用户选择一个文件作为股票池。

    CSV 至少需要包含一个可识别的股票代码列；
    股票名称列为可选。
    """

    project_dir = Path(PROJECT_ROOT)

    csv_files = sorted(
        path for path in project_dir.glob("*.csv")
        if path.is_file()
    )

    if not csv_files:
        raise FileNotFoundError(
            f"项目根目录中没有找到 CSV 文件：{project_dir}"
        )

    print("\n项目根目录中发现以下 CSV 文件：")

    for index, path in enumerate(csv_files, start=1):
        print(f"{index}. {path.name}")

    while True:

        choice = input(
            f"\n请选择 CSV 文件（1-{len(csv_files)}，输入 0 返回）："
        ).strip()

        if choice == "0":
            return None

        if (
            not choice.isdigit()
            or not (1 <= int(choice) <= len(csv_files))
        ):
            print("输入无效，请输入列表中的编号。")
            continue

        selected_file = csv_files[int(choice) - 1]
        break

    # 兼容常见 Windows 中文 CSV 编码
    df = None
    last_error = None

    for encoding in ("utf-8-sig", "utf-8", "gbk"):

        try:
            df = pd.read_csv(
                selected_file,
                dtype=str,
                encoding=encoding
            )
            break

        except UnicodeDecodeError as exc:
            last_error = exc

    if df is None:
        raise ValueError(
            f"无法识别 CSV 文件编码：{selected_file.name}"
        ) from last_error

    if df.empty:
        raise ValueError(
            f"CSV 文件为空：{selected_file.name}"
        )

    # 兼容常见中英文列名
    code_aliases = {
        "symbol",
        "code",
        "stock_code",
        "stockcode",
        "ts_code",
        "证券代码",
        "股票代码",
        "代码"
    }

    name_aliases = {
        "name",
        "stock_name",
        "stockname",
        "证券简称",
        "股票名称",
        "名称"
    }

    normalized_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    code_column = next(
        (
            normalized_columns[key]
            for key in code_aliases
            if key in normalized_columns
        ),
        None
    )

    name_column = next(
        (
            normalized_columns[key]
            for key in name_aliases
            if key in normalized_columns
        ),
        None
    )

    if code_column is None:
        raise ValueError(
            f"{selected_file.name} 中没有找到股票代码列。"
            "支持的列名包括：symbol、code、stock_code、ts_code、"
            "证券代码、股票代码、代码。"
        )

    stocks = []
    invalid_count = 0

    for _, row in df.iterrows():

        symbol = normalize_symbol(row[code_column])

        if symbol is None:
            invalid_count += 1
            continue

        name = row[name_column] if name_column else ""

        if pd.isna(name):
            name = ""

        stocks.append(
            make_stock(symbol, name)
        )

    stocks = deduplicate_stocks(stocks)

    if not stocks:
        raise ValueError(
            f"CSV 文件 {selected_file.name} 中没有有效的六位股票代码。"
        )

    print(f"\n已选择：{selected_file.name}")
    print(f"有效股票数量：{len(stocks)}")

    if invalid_count:
        print(f"忽略无效代码行数：{invalid_count}")

    return stocks


# ============================================================
# 5. 自定义股票池
# ============================================================

def get_custom_universe(symbols):
    """
    接收自定义股票代码。

    示例：
        ["600519", "000001", "300750"]

    也支持：
        ["sh.600000", "sz.000001"]
    """

    if not symbols:
        raise ValueError("自定义股票池不能为空。")

    stocks = []

    for value in symbols:

        symbol = normalize_symbol(value)

        if symbol is None:
            print(f"[忽略] 无效股票代码：{value}")
            continue

        stocks.append(
            make_stock(symbol)
        )

    stocks = deduplicate_stocks(stocks)

    if not stocks:
        raise ValueError("没有有效的自定义股票代码。")

    print(f"自定义股票池：{len(stocks)} 只")

    return stocks


# ============================================================
# 6. 统一股票池接口
# ============================================================

def get_universe(
    mode=None,
    custom_symbols=None,
):
    """
    获取指定股票池。

    mode:
        current_all
        historical_hs300
        custom

    custom_symbols:
        自定义股票代码列表。
    """

    if mode is None:
        mode = DEFAULT_UNIVERSE

    if mode == "current_all":
        stocks = get_current_all()

    elif mode == "historical_hs300":
        stocks = get_historical_hs300()

    elif mode == "custom":
        stocks = get_custom_universe(custom_symbols)

    else:
        raise ValueError(
            f"不支持的股票池模式：{mode}"
        )

    print("\n========== 股票池生成完成 ==========")
    print(f"股票池类型：{UNIVERSE_OPTIONS.get(mode, mode)}")
    print(f"股票数量：{len(stocks)}")

    return stocks


# ============================================================
# 7. 交互式股票池选择
# ============================================================

def select_universe_interactive():
    """
    通过终端让用户选择股票池。

    1 = 当前全市场 A 股
    2 = 从项目根目录选择 CSV 股票池
    3 = 自定义股票池
    """

    print("\n" + "=" * 55)
    print("AShare_Quant - 股票池选择")
    print("=" * 55)

    print("1. 当前全市场 A 股")
    print("2. 从当前项目文件夹选择 CSV 股票池")
    print("3. 自定义股票池")

    while True:

        choice = input(
            "\n请选择股票池（1/2/3）："
        ).strip()

        if choice == "1":

            return get_universe("current_all")

        elif choice == "2":

            stocks = get_csv_universe_interactive()

            if stocks is not None:
                return stocks

            print("已取消 CSV 选择，返回股票池菜单。")

        elif choice == "3":

            raw = input(
                "请输入股票代码，多个代码用逗号分隔：\n"
            )

            symbols = re.split(
                r"[,，;\s]+",
                raw.strip()
            )

            return get_universe(
                "custom",
                custom_symbols=symbols,
            )

        else:

            print("输入无效，请输入 1、2 或 3。")


# ============================================================
# 8. 独立测试入口
# ============================================================

if __name__ == "__main__":

    stocks = select_universe_interactive()

    print("\n前 10 只股票：")

    for stock in stocks[:10]:
        print(stock)

    print("\n股票池总数：", len(stocks))
