
"""Export isolated BFQ/QFQ/HFQ Parquet layers to Qlib native binaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config


LAYERS = {
    "bfq": config.RAW_DATA_DIR,
    "qfq": config.QFQ_DATA_DIR,
    "hfq": config.HFQ_DATA_DIR
}

REQUIRED_COLUMNS = (
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume"
)

OPTIONAL_COLUMNS = (
    "amount",
    "change_pct",
    "change_amount",
    "turnover",
    "amplitude"
)

PRICE_COLUMNS = (
    "open",
    "high",
    "low",
    "close"
)


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConversionResult:
    layer: str
    status: str
    files: int = 0
    rows: int = 0
    dates: int = 0


# ============================================================
# 1. 基础工具
# ============================================================

def to_qlib_instrument(symbol: object) -> str:

    code = str(symbol).strip().zfill(6)

    if not code.isdigit() or len(code) != 6:
        raise ConversionError(
            f"Invalid A-share symbol: {symbol!r}"
        )

    if code.startswith(("6", "9")):
        return f"sh{code}"

    if code.startswith(("0", "2", "3")):
        return f"sz{code}"

    if code.startswith(("4", "8")):
        return f"bj{code}"

    raise ConversionError(
        f"Cannot infer exchange from A-share symbol: {code}"
    )


def _source_files(source_dir: Path) -> list[Path]:

    if not source_dir.exists():
        raise ConversionError(
            f"Source directory does not exist: {source_dir}"
        )

    files = sorted(
        source_dir.glob("*.parquet")
    )

    if not files:
        raise ConversionError(
            f"No source Parquet files in {source_dir}"
        )

    return files


def _fingerprint(files: list[Path]) -> str:

    state = [
        (
            file.name,
            file.stat().st_size,
            file.stat().st_mtime_ns
        )
        for file in files
    ]

    return hashlib.sha256(
        json.dumps(state).encode()
    ).hexdigest()


# ============================================================
# 2. 读取和验证单个 Parquet
# ============================================================

def _read_and_validate(
    file: Path,
    layer: str
) -> pd.DataFrame:

    if layer not in {"bfq", "qfq", "hfq"}:
        raise ConversionError(
            f"Unknown adjustment layer: {layer}"
        )

    try:
        frame = pd.read_parquet(file).copy()

    except Exception as exc:
        raise ConversionError(
            f"{file.name}: cannot read Parquet: {exc}"
        ) from exc

    if frame.empty:
        raise ConversionError(
            f"{file.name}: empty Parquet file"
        )

    missing = (
        set(REQUIRED_COLUMNS)
        - set(frame.columns)
    )

    if missing:
        raise ConversionError(
            f"{file.name}: missing columns {sorted(missing)}"
        )

    expected = file.stem.zfill(6)

    frame["symbol"] = (
        frame["symbol"]
        .astype(str)
        .str.zfill(6)
    )

    if not frame["symbol"].eq(expected).all():
        raise ConversionError(
            f"{file.name}: symbol column does not match filename"
        )

    frame["trade_date"] = pd.to_datetime(
        frame["trade_date"],
        errors="coerce"
    ).dt.normalize()

    if frame["trade_date"].isna().any():
        raise ConversionError(
            f"{file.name}: invalid trade_date"
        )

    if frame.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ConversionError(
            f"{file.name}: duplicate symbol/trade_date records"
        )

    numeric_columns = (
        *REQUIRED_COLUMNS[2:],
        *OPTIONAL_COLUMNS
    )

    for column in numeric_columns:

        if column in frame.columns:

            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce"
            )

    if frame[list(REQUIRED_COLUMNS[2:])].isna().any().any():
        raise ConversionError(
            f"{file.name}: null or non-numeric required market fields"
        )

    prices = frame.loc[:, PRICE_COLUMNS]

    invalid_ohlc = (
        (
            frame["low"]
            > frame[["open", "close"]].min(axis=1)
        )
        |
        (
            frame["high"]
            < frame[["open", "close"]].max(axis=1)
        )
        |
        (
            frame["low"] > frame["high"]
        )
    )

    zero_price = prices.eq(0).any(axis=1)

    negative_price = prices.lt(0).any(axis=1)

    # QFQ 历史复权价格允许出现负值。
    invalid_negative_price = (
        negative_price
        if layer != "qfq"
        else pd.Series(False, index=frame.index)
    )

    invalid_volume = frame["volume"] < 0

    if (
        zero_price.any()
        or invalid_negative_price.any()
        or invalid_ohlc.any()
        or invalid_volume.any()
    ):

        raise ConversionError(
            f"{file.name}: invalid OHLC or volume "
            f"(zero={int(zero_price.sum())}, "
            f"negative={int(invalid_negative_price.sum())}, "
            f"ohlc={int(invalid_ohlc.sum())}, "
            f"volume={int(invalid_volume.sum())})"
        )

    frame["instrument"] = frame["symbol"].map(
        to_qlib_instrument
    )

    return frame.sort_values(
        "trade_date"
    ).reset_index(drop=True)


# ============================================================
# 3. 第一轮扫描：建立日历和证券信息
# ============================================================

def _scan_sources(
    files: list[Path],
    layer: str
):

    started = time.perf_counter()

    all_dates = set()
    total_rows = 0

    feature_columns = None

    instruments = []
    source_audit = []

    total = len(files)

    print(
        f"\n[Qlib Converter] 开始扫描 {total} 个文件",
        flush=True
    )

    for index, file in enumerate(files, 1):

        frame = _read_and_validate(
            file,
            layer
        )

        current = [
            *REQUIRED_COLUMNS[2:],
            *[
                column
                for column in OPTIONAL_COLUMNS
                if column in frame.columns
            ]
        ]

        if feature_columns is None:

            feature_columns = current

        elif current != feature_columns:

            raise ConversionError(
                f"{file.name}: feature schema differs "
                "from other files in this layer"
            )

        dates = pd.DatetimeIndex(
            frame["trade_date"].drop_duplicates()
        )

        all_dates.update(dates)

        total_rows += len(frame)

        instrument = frame["instrument"].iat[0]

        instruments.append({
            "instrument": instrument,
            "start_date": frame["trade_date"].min(),
            "end_date": frame["trade_date"].max()
        })

        source_audit.append({
            "file": file.name,
            "symbol": frame["symbol"].iat[0],
            "instrument": instrument,
            "rows": len(frame),
            "start_date": frame["trade_date"].min().strftime(
                "%Y-%m-%d"
            ),
            "end_date": frame["trade_date"].max().strftime(
                "%Y-%m-%d"
            ),
            "fields": current
        })

        if index % 10 == 0 or index == total:

            print(
                f"[Qlib Converter] 扫描进度 "
                f"{index}/{total} | "
                f"累计记录 {total_rows}",
                flush=True
            )

    calendar = pd.DatetimeIndex(
        sorted(all_dates)
    )

    if calendar.empty:
        raise ConversionError(
            "No valid trading dates found"
        )

    elapsed = time.perf_counter() - started

    print(
        f"[Qlib Converter] 扫描完成 | "
        f"证券 {len(instruments)} | "
        f"交易日 {len(calendar)} | "
        f"记录 {total_rows} | "
        f"耗时 {elapsed:.2f}s",
        flush=True
    )

    return (
        calendar,
        instruments,
        feature_columns,
        total_rows,
        source_audit
    )


# ============================================================
# 4. 第二轮扫描：写入 Qlib 原生 feature bin
# ============================================================

def _write_layer(
    files: list[Path],
    destination: Path,
    layer: str
):

    started = time.perf_counter()

    (
        calendar,
        instruments,
        feature_columns,
        total_rows,
        source_audit
    ) = _scan_sources(
        files,
        layer
    )

    calendars_dir = destination / "calendars"
    instruments_dir = destination / "instruments"
    features_root = destination / "features"

    calendars_dir.mkdir(parents=True)
    instruments_dir.mkdir()
    features_root.mkdir()

    # --------------------------------------------------------
    # 1. 写入全局交易日历
    # --------------------------------------------------------

    calendar_strings = calendar.strftime(
        "%Y-%m-%d"
    )

    (
        calendars_dir / "day.txt"
    ).write_text(
        "\n".join(calendar_strings) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 2. 写入 instruments/all.txt
    # --------------------------------------------------------

    instrument_lines = []

    for item in instruments:

        instrument_lines.append(
            f"{item['instrument'].upper()}\t"
            f"{item['start_date']:%Y-%m-%d}\t"
            f"{item['end_date']:%Y-%m-%d}"
        )

    (
        instruments_dir / "all.txt"
    ).write_text(
        "\n".join(instrument_lines) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 3. 建立日历索引
    # --------------------------------------------------------

    calendar_index = {
        timestamp: index
        for index, timestamp in enumerate(calendar)
    }

    # --------------------------------------------------------
    # 4. 逐股票写入特征文件
    # --------------------------------------------------------

    total = len(files)
    written_rows = 0

    print(
        "\n[Qlib Converter] 开始写入 feature bin",
        flush=True
    )

    for index, file in enumerate(files, 1):

        frame = _read_and_validate(
            file,
            layer
        )

        instrument = frame["instrument"].iat[0]

        folder = features_root / instrument

        folder.mkdir()

        frame = frame.set_index(
            "trade_date"
        )

        frame = frame.sort_index()

        first_date = frame.index.min()
        last_date = frame.index.max()

        # Qlib 的 feature bin 只覆盖证券自身首末日期。
        # 中间缺失交易日以 NaN 对齐全局日历。
        aligned_calendar = calendar[
            (calendar >= first_date)
            & (calendar <= last_date)
        ]

        aligned = frame.reindex(
            aligned_calendar
        )

        start_index = calendar_index[
            aligned_calendar[0]
        ]

        for column in feature_columns:

            values = aligned[column].to_numpy(
                dtype="<f4"
            )

            # Qlib 原生格式：
            # 第一个 float32 = 全局交易日历起始索引
            # 后续 float32 = 对齐后的特征值
            output = np.concatenate((
                np.array(
                    [start_index],
                    dtype="<f4"
                ),
                values
            ))

            output.tofile(
                folder / f"{column.lower()}.day.bin"
            )

        written_rows += len(frame)

        if index % 5 == 0 or index == total:

            elapsed = time.perf_counter() - started

            print(
                f"[Qlib Converter] 写入进度 "
                f"{index}/{total} | "
                f"累计记录 {written_rows} | "
                f"耗时 {elapsed:.1f}s",
                flush=True
            )

    return (
        len(instruments),
        len(calendar),
        total_rows,
        source_audit
    )


# ============================================================
# 5. 输出格式验证
# ============================================================

def _validate_output(
    destination: Path
) -> None:

    calendar_path = (
        destination / "calendars" / "day.txt"
    )

    instruments_path = (
        destination / "instruments" / "all.txt"
    )

    features_root = (
        destination / "features"
    )

    if not calendar_path.exists():
        raise ConversionError(
            "Missing calendars/day.txt"
        )

    if not instruments_path.exists():
        raise ConversionError(
            "Missing instruments/all.txt"
        )

    if not features_root.exists():
        raise ConversionError(
            "Missing features directory"
        )

    calendar = calendar_path.read_text(
        encoding="utf-8"
    ).splitlines()

    instruments = instruments_path.read_text(
        encoding="utf-8"
    ).splitlines()

    if (
        not calendar
        or calendar != sorted(calendar)
        or len(calendar) != len(set(calendar))
        or not instruments
    ):
        raise ConversionError(
            "Generated Qlib calendar or instruments are invalid"
        )

    calendar_index = {
        pd.Timestamp(value): index
        for index, value in enumerate(calendar)
    }

    for row in instruments:

        fields = row.split("\t")

        if len(fields) != 3:
            raise ConversionError(
                f"Invalid instrument row: {row}"
            )

        instrument, start, end = fields

        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)

        if (
            start_date not in calendar_index
            or end_date not in calendar_index
            or start_date > end_date
        ):
            raise ConversionError(
                f"Invalid date range for {instrument}"
            )

        start_index = calendar_index[start_date]
        end_index = calendar_index[end_date]

        folder = (
            features_root / instrument.lower()
        )

        if not folder.exists():
            raise ConversionError(
                f"Missing feature directory for {instrument}"
            )

        bins = sorted(
            folder.glob("*.day.bin")
        )

        if not bins:
            raise ConversionError(
                f"No feature files for {instrument}"
            )

        expected_size = (
            1 + end_index - start_index + 1
        ) * 4

        for bin_file in bins:

            if bin_file.stat().st_size != expected_size:

                raise ConversionError(
                    f"Invalid feature size: {bin_file}"
                )

            data = np.fromfile(
                bin_file,
                dtype="<f4"
            )

            if len(data) == 0:
                raise ConversionError(
                    f"Empty feature file: {bin_file}"
                )

            if int(data[0]) != start_index:
                raise ConversionError(
                    f"Invalid start index: {bin_file}"
                )

            if len(data) != (
                end_index - start_index + 2
            ):
                raise ConversionError(
                    f"Invalid feature length: {bin_file}"
                )


# ============================================================
# 6. 原子替换与回滚
# ============================================================

def _replace_output(
    staging: Path,
    output: Path
):

    previous = output.with_name(
        output.name + ".previous"
    )

    if previous.exists():
        shutil.rmtree(previous)

    had_previous = output.exists()

    try:

        if had_previous:
            os.replace(
                output,
                previous
            )

        os.replace(
            staging,
            output
        )

    except Exception:

        # 新输出未能替换成功时恢复旧目录
        if output.exists():
            shutil.rmtree(
                output,
                ignore_errors=True
            )

        if had_previous and previous.exists():
            os.replace(
                previous,
                output
            )

        raise

    else:

        if previous.exists():
            shutil.rmtree(previous)


# ============================================================
# 7. 对外转换接口
# ============================================================

def convert_source(
    source_dir: Path,
    output: Path,
    layer: str,
    force: bool = False
) -> ConversionResult:
    """Convert an explicit Parquet directory into a Qlib provider."""

    started = time.perf_counter()

    source_dir = Path(source_dir)
    output = Path(output)

    if layer not in {"bfq", "qfq", "hfq"}:
        raise ConversionError(
            f"Unknown layer {layer!r}"
        )

    print("\n" + "=" * 65)
    print("Qlib Converter 启动")
    print(f"数据层：{layer}")
    print(f"数据源：{source_dir}")
    print(f"输出目录：{output}")
    print("=" * 65)

    files = _source_files(source_dir)

    digest = _fingerprint(files)

    manifest = (
        output / ".qlib_converter_manifest.json"
    )

    # --------------------------------------------------------
    # 缓存检查
    # --------------------------------------------------------

    if not force and manifest.exists():

        try:

            old_manifest = json.loads(
                manifest.read_text(
                    encoding="utf-8"
                )
            )

            if old_manifest.get("fingerprint") == digest:

                _validate_output(output)

                print(
                    "[Qlib Converter] 数据源未变化，"
                    "跳过转换。",
                    flush=True
                )

                return ConversionResult(
                    layer,
                    "skipped"
                )

        except Exception as exc:

            print(
                f"[Qlib Converter] 缓存无效，"
                f"重新转换：{exc}",
                flush=True
            )

    # --------------------------------------------------------
    # 创建临时输出目录
    # --------------------------------------------------------

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{layer}-qlib-",
            dir=output.parent
        )
    )

    try:

        count, dates, rows, source_audit = (
            _write_layer(
                files,
                staging,
                layer
            )
        )

        # ----------------------------------------------------
        # 写入 Manifest
        # ----------------------------------------------------

        manifest_data = {
            "layer": layer,
            "fingerprint": digest,
            "source_files": len(files),
            "rows": rows,
            "calendar_days": dates,
            "source_audit": source_audit
        }

        (
            staging / ".qlib_converter_manifest.json"
        ).write_text(
            json.dumps(
                manifest_data,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # ----------------------------------------------------
        # 输出验证
        # ----------------------------------------------------

        print(
            "\n[Qlib Converter] 正在验证输出格式",
            flush=True
        )

        _validate_output(staging)

        print(
            "[Qlib Converter] 输出格式验证通过",
            flush=True
        )

        # ----------------------------------------------------
        # 原子替换
        # ----------------------------------------------------

        _replace_output(
            staging,
            output
        )

    except Exception:

        shutil.rmtree(
            staging,
            ignore_errors=True
        )

        raise

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 65)
    print("Qlib Converter 转换完成")
    print(f"证券数量：{count}")
    print(f"数据记录：{rows}")
    print(f"交易日数：{dates}")
    print(f"总耗时：{elapsed:.2f}s")
    print(f"输出目录：{output}")
    print("=" * 65)

    return ConversionResult(
        layer,
        "converted",
        count,
        rows,
        dates
    )


# ============================================================
# 8. 兼容原有单层转换接口
# ============================================================

def convert_layer(
    layer: str,
    force: bool = False
) -> ConversionResult:

    if layer not in LAYERS:
        raise ConversionError(
            f"Unknown layer {layer!r}; "
            f"expected {sorted(LAYERS)}"
        )

    return convert_source(
        LAYERS[layer],
        Path(config.QLIB_DATA_DIR) / layer,
        layer,
        force
    )


# ============================================================
# 9. 命令行入口
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Convert A-share Parquet adjustment "
            "layers into Qlib native providers"
        )
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--layer",
        choices=sorted(LAYERS)
    )

    group.add_argument(
        "--all",
        action="store_true"
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    args = parser.parse_args()

    selected = (
        sorted(LAYERS)
        if args.all
        else [args.layer]
    )

    for layer in selected:

        result = convert_layer(
            layer,
            args.force
        )

        print(
            f"{result.layer}: {result.status}; "
            f"files={result.files}, "
            f"rows={result.rows}, "
            f"dates={result.dates}"
        )


if __name__ == "__main__":
    main()
