"""Dataset manifest helpers for the opt-in daily-data pipeline.

This module is deliberately file based: it never alters Collector's DuckDB logs
and a manifest is trusted only after the corresponding Qlib files are checked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


MANIFEST_NAME = ".pipeline_manifest.json"


def stock_fingerprint(symbols: Iterable[str]) -> str:
    """Return a stable fingerprint for a normalized, order-independent pool."""
    normalized = sorted({str(item).strip().zfill(6) for item in symbols})
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def source_fingerprint(files: Iterable[Path]) -> str:
    """Fingerprint source file identity without loading market data into memory."""
    state = [(path.name, path.stat().st_size, path.stat().st_mtime_ns)
             for path in sorted(files)]
    return hashlib.sha256(json.dumps(state, ensure_ascii=False).encode("utf-8")).hexdigest()


def manifest_path(provider_dir: Path) -> Path:
    return Path(provider_dir) / MANIFEST_NAME


def load_manifest(provider_dir: Path) -> dict | None:
    path = manifest_path(provider_dir)
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def write_manifest(provider_dir: Path, manifest: dict) -> None:
    """Atomically write a manifest after the provider itself has been validated."""
    provider_dir = Path(provider_dir)
    provider_dir.mkdir(parents=True, exist_ok=True)
    target = manifest_path(provider_dir)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def validate_qlib_provider(provider_dir: Path) -> tuple[bool, str]:
    """Check Qlib's actual calendar, instruments, and every feature bin."""
    root = Path(provider_dir)
    calendar_file = root / "calendars" / "day.txt"
    instruments_file = root / "instruments" / "all.txt"
    if not calendar_file.exists() or not instruments_file.exists():
        return False, "缺少 Qlib calendar 或 instruments 文件"
    calendar = [line for line in calendar_file.read_text(encoding="utf-8").splitlines() if line]
    instruments = [line for line in instruments_file.read_text(encoding="utf-8").splitlines() if line]
    if not calendar or calendar != sorted(calendar) or len(calendar) != len(set(calendar)):
        return False, "Qlib calendar 无效"
    if not instruments:
        return False, "Qlib instruments 为空"
    for line in instruments:
        fields = line.split("\t")
        if len(fields) != 3:
            return False, f"无效 instrument 行：{line!r}"
        bins = list((root / "features" / fields[0]).glob("*.day.bin"))
        if not bins or any(item.stat().st_size != len(calendar) * 4 for item in bins):
            return False, f"{fields[0]} 的 feature bin 不完整"
    return True, "ok"


def can_reuse(provider_dir: Path, expected: dict) -> tuple[bool, list[str]]:
    """Manifest and physical-provider reuse gate; returns explicit mismatch reasons."""
    manifest = load_manifest(provider_dir)
    reasons: list[str] = []
    if manifest is None:
        reasons.append("缺少或无法读取 Pipeline manifest")
    else:
        for key in ("pool_fingerprint", "start_date", "end_date", "adjust", "frequency", "gap_policy", "excluded_symbols", "out_of_scope", "truncation", "source_fingerprint"):
            if manifest.get(key) != expected.get(key):
                reasons.append(f"{key} 不匹配")
    ok, message = validate_qlib_provider(provider_dir)
    if not ok:
        reasons.append(message)
    return not reasons, reasons
