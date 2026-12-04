"""Export isolated BFQ/QFQ/HFQ Parquet layers to Qlib native binaries.

This is strictly a downstream reader: it never writes Collector inputs or Audit files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config

LAYERS = {"bfq": config.RAW_DATA_DIR, "qfq": config.QFQ_DATA_DIR, "hfq": config.HFQ_DATA_DIR}
REQUIRED_COLUMNS = ("trade_date", "symbol", "open", "high", "low", "close", "volume")
OPTIONAL_COLUMNS = ("amount", "change_pct", "change_amount", "turnover", "amplitude")


class ConversionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConversionResult:
    layer: str
    status: str
    files: int = 0
    rows: int = 0
    dates: int = 0


def to_qlib_instrument(symbol: object) -> str:
    code = str(symbol).strip().zfill(6)
    if not code.isdigit() or len(code) != 6:
        raise ConversionError(f"Invalid A-share symbol: {symbol!r}")
    if code.startswith(("6", "9")):
        return f"sh{code}"
    if code.startswith(("0", "2", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8")):
        return f"bj{code}"
    raise ConversionError(f"Cannot infer exchange from A-share symbol: {code}")


def _source_files(source_dir: Path) -> list[Path]:
    files = sorted(source_dir.glob("*.parquet"))
    if not files:
        raise ConversionError(f"No source Parquet files in {source_dir}")
    return files


def _fingerprint(files: list[Path]) -> str:
    state = [(file.name, file.stat().st_size, file.stat().st_mtime_ns) for file in files]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()


def _read_and_validate(file: Path) -> pd.DataFrame:
    frame = pd.read_parquet(file).copy()
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ConversionError(f"{file.name}: missing columns {sorted(missing)}")
    expected = file.stem.zfill(6)
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    if not frame["symbol"].eq(expected).all():
        raise ConversionError(f"{file.name}: symbol column does not match filename")
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce").dt.normalize()
    if frame["trade_date"].isna().any():
        raise ConversionError(f"{file.name}: invalid trade_date")
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ConversionError(f"{file.name}: duplicate symbol/trade_date records")
    for column in REQUIRED_COLUMNS[2:] + OPTIONAL_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(REQUIRED_COLUMNS[2:])].isna().any().any():
        raise ConversionError(f"{file.name}: null or non-numeric required market fields")
    prices = frame[["open", "high", "low", "close"]]
    invalid_ohlc = ((frame["low"] > frame[["open", "close"]].min(axis=1)) |
                    (frame["high"] < frame[["open", "close"]].max(axis=1)) |
                    (frame["low"] > frame["high"])).any()
    zero_price = prices.eq(0).any().any()
    negative_price = prices.lt(0).any().any()
    invalid_negative_price = negative_price and layer != "qfq"
    if zero_price or invalid_negative_price or (frame["volume"] < 0).any() or invalid_ohlc:
        raise ConversionError(f"{file.name}: invalid OHLC or volume")
    frame["instrument"] = frame["symbol"].map(to_qlib_instrument)
    return frame.sort_values("trade_date")


def _write_layer(files: list[Path], destination: Path) -> tuple[int, int, int, list[dict]]:
    """Write one file at a time; full history must not be held in memory."""
    all_dates_set: set[pd.Timestamp] = set()
    total_rows = 0
    feature_columns: list[str] | None = None
    source_audit: list[dict] = []
    for file in files:
        frame = _read_and_validate(file)
        all_dates_set.update(frame["trade_date"])
        total_rows += len(frame)
        current = [*REQUIRED_COLUMNS[2:], *[x for x in OPTIONAL_COLUMNS if x in frame.columns]]
        if feature_columns is None:
            feature_columns = current
        elif current != feature_columns:
            raise ConversionError(f"{file.name}: feature schema differs from other files in this layer")
        source_audit.append({
            "file": file.name,
            "symbol": frame["symbol"].iat[0],
            "instrument": frame["instrument"].iat[0],
            "rows": len(frame),
            "start_date": frame["trade_date"].min().strftime("%Y-%m-%d"),
            "end_date": frame["trade_date"].max().strftime("%Y-%m-%d"),
            "fields": current,
        })
    all_dates = pd.DatetimeIndex(sorted(all_dates_set))
    (destination / "calendars").mkdir(parents=True)
    (destination / "instruments").mkdir()
    features_root = destination / "features"
    features_root.mkdir()
    (destination / "calendars" / "day.txt").write_text("\n".join(pd.Series(all_dates).dt.strftime("%Y-%m-%d")) + "\n", encoding="utf-8")
    instruments: list[str] = []
    for file in files:
        frame = _read_and_validate(file)
        instrument = frame["instrument"].iat[0]
        instruments.append(f"{instrument}\t{frame['trade_date'].min():%Y-%m-%d}\t{frame['trade_date'].max():%Y-%m-%d}")
        folder = features_root / instrument
        folder.mkdir()
        indexed = frame.set_index("trade_date")
        for column in feature_columns:
            indexed[column].reindex(all_dates).to_numpy(dtype=np.float32).tofile(folder / f"{column}.day.bin")
    (destination / "instruments" / "all.txt").write_text("\n".join(instruments) + "\n", encoding="utf-8")
    return len(instruments), len(all_dates), total_rows, source_audit


def _validate_output(destination: Path) -> None:
    calendar = (destination / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()
    instruments = (destination / "instruments" / "all.txt").read_text(encoding="utf-8").splitlines()
    if not calendar or calendar != sorted(calendar) or len(calendar) != len(set(calendar)) or not instruments:
        raise ConversionError("Generated Qlib calendar or instruments are invalid")
    for row in instruments:
        instrument = row.split("\t", 1)[0]
        bins = list((destination / "features" / instrument).glob("*.day.bin"))
        if not bins or any(bin_file.stat().st_size != len(calendar) * 4 for bin_file in bins):
            raise ConversionError(f"Generated feature files are invalid for {instrument}")


def convert_source(source_dir: Path, output: Path, layer: str, force: bool = False) -> ConversionResult:
    """Convert an explicit Parquet directory into an explicit Qlib provider.

    This allows the Pipeline to convert only second-pass validated Cleaned data;
    the legacy :func:`convert_layer` defaults remain unchanged.
    """
    source_dir, output = Path(source_dir), Path(output)
    files = _source_files(source_dir)
    digest = _fingerprint(files)
    manifest = output / ".qlib_converter_manifest.json"
    if not force and manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") == digest:
        _validate_output(output)
        return ConversionResult(layer, "skipped")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{layer}-qlib-", dir=output.parent))
    try:
        count, dates, rows, source_audit = _write_layer(files, staging)
        (staging / ".qlib_converter_manifest.json").write_text(json.dumps({
            "layer": layer, "fingerprint": digest, "source_files": len(files),
            "rows": rows, "calendar_days": dates, "source_audit": source_audit,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        _validate_output(staging)
        previous = output.with_name(output.name + ".previous")
        if previous.exists(): shutil.rmtree(previous)
        if output.exists(): os.replace(output, previous)
        os.replace(staging, output)
        if previous.exists(): shutil.rmtree(previous)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return ConversionResult(layer, "converted", len(files), rows, dates)


def convert_layer(layer: str, force: bool = False) -> ConversionResult:
    if layer not in LAYERS:
        raise ConversionError(f"Unknown layer {layer!r}; expected {sorted(LAYERS)}")
    return convert_source(LAYERS[layer], config.QLIB_DATA_DIR / layer, layer, force)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert A-share Parquet adjustment layers into Qlib native providers")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--layer", choices=sorted(LAYERS))
    group.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for layer in (sorted(LAYERS) if args.all else [args.layer]):
        result = convert_layer(layer, args.force)
        print(f"{result.layer}: {result.status}; files={result.files}, rows={result.rows}, dates={result.dates}")


if __name__ == "__main__":
    main()
