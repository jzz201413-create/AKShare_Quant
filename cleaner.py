import argparse
import shutil
from pathlib import Path

import duckdb
import pandas as pd

import config


ROOT = Path(__file__).resolve().parent

DATASETS = {
    "Raw": Path(config.RAW_DATA_DIR),
    "QFQ": Path(config.QFQ_DATA_DIR),
    "HFQ": Path(config.HFQ_DATA_DIR),
}

CLEAN_ROOT = ROOT / "Data" / "Cleaned"
QUARANTINE_ROOT = ROOT / "Data" / "Quarantine"
REPORT_DIR = Path(config.REPORT_DIR)

REQUIRED_COLUMNS = {
    "trade_date", "symbol",
    "open", "high", "low", "close"
}

PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_metadata():
    """读取股票上市和退市日期。"""
    db_path = Path(config.DATABASE_PATH)

    if not db_path.exists():
        print("警告：数据库不存在，跳过生命周期检查。")
        return {}

    con = duckdb.connect(str(db_path), read_only=True)

    try:
        df = con.execute("""
            SELECT symbol, list_date, delist_date
            FROM stock_basic
        """).fetchdf()
    finally:
        con.close()

    metadata = {}

    for _, row in df.iterrows():
        symbol = str(row["symbol"]).zfill(6)

        metadata[symbol] = {
            "list_date": pd.to_datetime(
                row["list_date"], errors="coerce"
            ),
            "delist_date": pd.to_datetime(
                row["delist_date"], errors="coerce"
            ),
        }

    return metadata


def get_output_dirs(layer, clean_root=None, quarantine_root=None, source_dir=None):
    """保留原始数据目录的层级结构。"""
    source = Path(source_dir or DATASETS[layer])

    try:
        relative = source.relative_to(ROOT / "Data")
    except ValueError:
        relative = Path(source.name)

    return (
        Path(clean_root or CLEAN_ROOT) / relative,
        Path(quarantine_root or QUARANTINE_ROOT) / relative
    )


def atomic_save(df, path):
    """安全写入 Parquet。"""
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.stem + ".tmp.parquet")

    try:
        df.to_parquet(
            temp,
            index=False,
            compression="snappy"
        )
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def add_issue(issues, layer, symbol, category, count, detail=""):
    issues.append({
        "dataset": layer,
        "symbol": symbol,
        "category": category,
        "count": int(count),
        "detail": str(detail)
    })


def clean_file(
    file_path,
    layer,
    metadata,
    price_jump_threshold,
    issues,
    clean_root=None,
    quarantine_root=None,
    source_dir=None,
):
    """清洗单只股票的数据，返回清洗后的 DataFrame。"""

    symbol = file_path.stem.zfill(6)
    clean_dir, quarantine_dir = get_output_dirs(layer, clean_root, quarantine_root, source_dir)

    quarantine_parts = []

    try:
        df = pd.read_parquet(file_path)
    except Exception as exc:
        add_issue(
            issues, layer, symbol,
            "unreadable_file", 1, str(exc)
        )

        quarantine_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            file_path,
            quarantine_dir / (file_path.stem + ".unreadable.parquet")
        )
        return None

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        add_issue(
            issues, layer, symbol,
            "missing_columns", len(missing),
            ", ".join(sorted(missing))
        )

        quarantine_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            file_path,
            quarantine_dir / file_path.name
        )
        return None

    # 文件代码一致性检查
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)

    mismatch = df["symbol"] != symbol

    if mismatch.any():
        add_issue(
            issues, layer, symbol,
            "file_symbol_mismatch",
            mismatch.sum()
        )

        quarantine_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            file_path,
            quarantine_dir / file_path.name
        )
        return None

    def isolate(mask, category, detail=""):
        nonlocal df

        mask = mask.fillna(False)

        if not mask.any():
            return

        count = int(mask.sum())

        part = df.loc[mask].copy()
        part["_cleaner_reason"] = category

        quarantine_parts.append(part)

        add_issue(
            issues, layer, symbol,
            category, count, detail
        )

        df = df.loc[~mask].copy()

    # 1. 日期检查
    df["trade_date"] = pd.to_datetime(
        df["trade_date"], errors="coerce"
    ).dt.normalize()

    isolate(
        df["trade_date"].isna(),
        "invalid_trade_date"
    )

    # 2. 价格数值检查
    for column in PRICE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    invalid_numeric = df[PRICE_COLUMNS].isna().any(axis=1)

    isolate(
        invalid_numeric,
        "invalid_price_value"
    )

    # 3. 非正价格
    zero_price = (df[PRICE_COLUMNS] == 0).any(axis=1)
    isolate(zero_price, "zero_price")

    if layer != "QFQ":
        negative_price = (df[PRICE_COLUMNS] < 0).any(axis=1)
        isolate(negative_price, "negative_price")
    elif (df[PRICE_COLUMNS] < 0).any(axis=1):
        add_issue(issues, layer, symbol, "negative_price_preserved",
                  int((df[PRICE_COLUMNS] < 0).any(axis=1).sum()),
                  "保留 QFQ 历史复权负价")

    # 4. OHLC 逻辑检查
    ohlc_invalid = (
        (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df["high"])
    )

    isolate(
        ohlc_invalid,
        "ohlc_invalid"
    )

    # 5. 完全重复记录
    exact_duplicates = df.duplicated(keep="first")

    if exact_duplicates.any():
        count = int(exact_duplicates.sum())

        df = df.loc[~exact_duplicates].copy()

        add_issue(
            issues, layer, symbol,
            "exact_duplicate_removed", count
        )

    # 6. 同一交易日存在冲突记录
    conflict_duplicates = df.duplicated(
        ["symbol", "trade_date"],
        keep=False
    )

    isolate(
        conflict_duplicates,
        "conflicting_duplicate"
    )

    # 7. 上市及退市生命周期检查
    info = metadata.get(symbol)

    if info is not None:
        list_date = info["list_date"]
        delist_date = info["delist_date"]

        if pd.notna(list_date):
            isolate(
                df["trade_date"] < list_date,
                "before_listing"
            )

        if pd.notna(delist_date):
            isolate(
                df["trade_date"] > delist_date,
                "after_delisting"
            )

    # 8. 价格跳变只预警，不删除
    df = df.sort_values("trade_date")

    jumps = (
        df["close"]
        .pct_change()
        .abs()
        .gt(price_jump_threshold)
    )

    if jumps.any():
        add_issue(
            issues, layer, symbol,
            "price_jump_preserved",
            jumps.sum(),
            "保留原始行情，需结合公司行为核查"
        )

    # 9. 保存清洗结果
    if not df.empty:
        clean_dir.mkdir(parents=True, exist_ok=True)

        atomic_save(
            df,
            clean_dir / file_path.name
        )

    # 10. 保存隔离数据
    if quarantine_parts:
        quarantine_dir.mkdir(
            parents=True, exist_ok=True
        )

        quarantine_df = pd.concat(
            quarantine_parts,
            ignore_index=True
        )

        atomic_save(
            quarantine_df,
            quarantine_dir / file_path.name
        )

    return df


def read_validator_report():
    """读取 Validator 分类报告，供清洗审计追踪。"""
    report = REPORT_DIR / "validator_issues.csv"

    if not report.exists():
        print(
            "提示：未找到 Validator 报告，"
            "Cleaner 将直接重新检查源数据。"
        )
        return {}

    df = pd.read_csv(report)

    if df.empty:
        return {}

    return (
        df.groupby("dataset")["category"]
        .apply(lambda x: sorted(set(x.dropna())))
        .to_dict()
    )


def run_cleaner(
    layers=None,
    price_jump_threshold=0.50,
    data_dirs=None,
    clean_root=None,
    quarantine_root=None,
    report_dir=None,
):
    """执行数据清洗。"""

    metadata = load_metadata()
    validator_categories = read_validator_report()
    datasets = data_dirs or DATASETS
    clean_root = Path(clean_root or CLEAN_ROOT)
    quarantine_root = Path(quarantine_root or QUARANTINE_ROOT)
    report_dir = Path(report_dir or REPORT_DIR)

    issues = []
    summary = []

    layers = layers or list(datasets.keys())

    for layer in layers:
        source_dir = Path(datasets[layer])

        print(f"\n========== 清洗 {layer} ==========")

        files = sorted(source_dir.glob("*.parquet"))

        if not files:
            print("没有找到 Parquet 文件。")
            continue

        total_rows = 0
        cleaned_rows = 0
        failed_files = 0

        print(
            "Validator 已报告的问题类别：",
            validator_categories.get(layer, "无报告")
        )

        for index, file_path in enumerate(files, 1):
            print(
                f"[{index}/{len(files)}] "
                f"{file_path.stem}"
            )

            try:
                df = clean_file(
                    file_path,
                    layer,
                    metadata,
                    price_jump_threshold,
                    issues,
                    clean_root,
                    quarantine_root,
                    source_dir,
                )

                if df is None:
                    failed_files += 1
                    continue

                cleaned_rows += len(df)

                # 单独读取源文件统计原始行数
                total_rows += len(
                    pd.read_parquet(file_path)
                )

            except Exception as exc:
                failed_files += 1

                add_issue(
                    issues, layer, file_path.stem,
                    "cleaning_exception", 1, str(exc)
                )

                print(f"清洗异常：{exc}")

        summary.append({
            "dataset": layer,
            "files": len(files),
            "failed_files": failed_files,
            "source_rows": total_rows,
            "cleaned_rows": cleaned_rows,
            "quarantined_or_rejected_rows": max(
                total_rows - cleaned_rows, 0
            )
        })

    # 输出报告
    report_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary).to_csv(
        report_dir / "cleaner_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        issues,
        columns=[
            "dataset", "symbol",
            "category", "count", "detail"
        ]
    ).to_csv(
        report_dir / "cleaner_issues.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== Cleaner 完成 ==========")

    if summary:
        print(pd.DataFrame(summary).to_string(index=False))

    print(f"\n清洗数据：{clean_root}")
    print(f"隔离数据：{quarantine_root}")
    print(f"审计报告：{report_dir}")
    return pd.DataFrame(summary), pd.DataFrame(issues)


def main():
    parser = argparse.ArgumentParser(
        description="A股行情数据清洗器"
    )

    parser.add_argument(
        "--layers",
        nargs="+",
        choices=["Raw", "QFQ", "HFQ"],
        default=["Raw", "QFQ", "HFQ"]
    )

    parser.add_argument(
        "--price-jump-threshold",
        type=float,
        default=0.50
    )

    args = parser.parse_args()

    if args.price_jump_threshold <= 0:
        raise ValueError("价格跳变阈值必须大于零")

    run_cleaner(
        args.layers,
        args.price_jump_threshold
    )


if __name__ == "__main__":
    main()

