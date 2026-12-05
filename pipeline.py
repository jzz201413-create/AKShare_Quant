
"""AShare_Quant - Daily Data Pipeline

流程：
Universe -> Trading Calendar -> Coverage Audit -> Collector -> Staging
-> Validator 1 -> Cleaner -> Validator 2 -> Qlib Converter

原始行情文件只读，Cleaner 输出写入隔离的临时目录。
"""

from __future__ import annotations

import argparse
import tempfile
import time

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import cleaner
import collector
import config
import pipeline_registry as registry
import qlib_converter
import universe
import validator


ADJUST_TO_LAYER = {
    "": "Raw",
    "qfq": "QFQ",
    "hfq": "HFQ"
}

ADJUST_TO_QLIB = {
    "": "bfq",
    "qfq": "qfq",
    "hfq": "hfq"
}


# ============================================================
# 1. Pipeline 进度工具
# ============================================================

def stage_start(name):
    started = time.perf_counter()

    print("\n" + "=" * 68, flush=True)
    print(f"[Pipeline] 开始：{name}", flush=True)
    print("=" * 68, flush=True)

    return started


def stage_done(name, started, detail=""):
    elapsed = time.perf_counter() - started

    print(
        f"[Pipeline] 完成：{name} | "
        f"耗时：{elapsed:.2f}s | {detail}",
        flush=True
    )


def stage_failed(name, started, error):
    elapsed = time.perf_counter() - started

    print(
        f"[Pipeline] 失败：{name} | "
        f"耗时：{elapsed:.2f}s | 原因：{error}",
        flush=True
    )


def print_validation_issues(issues, title):
    print(f"\n========== {title} ==========")

    if issues.empty:
        print("没有发现问题。")
        return

    summary = (
        issues.groupby(["severity", "category"])["count"]
        .sum()
        .reset_index()
    )

    print(summary.to_string(index=False))

    blocking = issues[
        issues["severity"].isin(["error", "critical"])
    ]

    if not blocking.empty:
        print("\n需要关注的证券：")

        print(
            blocking[
                ["symbol", "category", "severity", "count"]
            ].to_string(index=False)
        )


def _blocking(issues: pd.DataFrame) -> bool:
    """判断是否存在阻断性问题。"""

    if issues.empty:
        return False

    return issues["severity"].isin(
        ["error", "critical"]
    ).any()


# ============================================================
# 2. 请求数据结构
# ============================================================

@dataclass(frozen=True)
class PipelineRequest:
    stocks: list[dict]
    start_date: date
    end_date: date
    adjust: str
    frequency: str = "day"

    gap_policy: str = "per_security_history"
    excluded_symbols: tuple[str, ...] = ()

    truncated_from_start: date | None = None
    truncated_from_end: date | None = None

    truncation_calendar_source: str | None = None
    truncation_sessions: int | None = None


def _parse_date(value: str) -> date:
    return pd.to_datetime(value, errors="raise").date()


def _raw_dir(adjust: str) -> Path:
    return Path(config.get_adjustment_paths(adjust)[0])


# ============================================================
# 新增：Qlib 参数导出辅助函数
# ============================================================

def _export_qlib_config(
    request,
    provider_dir: Path,
    layer: str
) -> dict:
    """
    导出 Qlib 数据参数。

    导出失败只记录错误，不改变原 Pipeline 的数据处理结果。
    """

    started = stage_start("Qlib 数据参数导出")

    try:
        # 延迟导入，避免导出模块问题影响原有数据处理流程。
        import qlib_config_exporter

        qlib_config_exporter.export_qlib_config(
            request=request,
            provider_dir=provider_dir,
            layer=layer,
            benchmark_code="SH000300",
        )

        stage_done(
            "Qlib 数据参数导出",
            started,
            "配置文件已生成"
        )

        return {
            "status": "SUCCESS",
            "output_dir": (
                Path(__file__).resolve().parent
                / "Qlib_Data_Info"
            ),
        }

    except Exception as exc:
        stage_failed(
            "Qlib 数据参数导出",
            started,
            exc
        )

        return {
            "status": "FAILED",
            "error": str(exc),
        }


def _pool_symbols(stocks: list[dict]) -> list[str]:
    return sorted({
        universe.normalize_symbol(item["symbol"])
        for item in stocks
        if universe.normalize_symbol(item["symbol"])
    })


def _ensure_trading_calendar(request: PipelineRequest) -> dict:
    """根据本次 Pipeline 研究区间补齐并验证交易日历。"""

    started = stage_start("交易日历检查与补齐")

    try:
        import trading_calendar_collector

        result = trading_calendar_collector.collect_trading_calendar(
            start_date=request.start_date,
            end_date=request.end_date
        )

        if not result.get("complete", False):
            raise RuntimeError(
                "交易日历未通过完整性验证，停止 Pipeline。"
                f"验证结果：{result}"
            )

        stage_done(
            "交易日历检查与补齐",
            started,
            f"数据库日期：{result['database_count']} | "
            f"基准日期：{result['expected_count']} | "
            f"缺失：{result['missing_count']}"
        )

        return result

    except Exception as exc:
        stage_failed("交易日历检查与补齐", started, exc)
        raise


# ============================================================
# 3. 股票池排除
# ============================================================

def exclude_unavailable_stocks(
    request: PipelineRequest,
    coverage: dict
) -> PipelineRequest:

    excluded = sorted({
        task["symbol"]
        for task in coverage.get("repair_tasks", [])
    })

    if not excluded:
        raise ValueError("没有可排除的不可补齐证券。")

    retained = [
        stock for stock in request.stocks
        if universe.normalize_symbol(
            stock.get("symbol")
        ) not in excluded
    ]

    if not retained:
        raise ValueError("排除后股票池为空。")

    return PipelineRequest(
        stocks=retained,
        start_date=request.start_date,
        end_date=request.end_date,
        adjust=request.adjust,
        frequency=request.frequency,
        gap_policy="exclude_unavailable",
        excluded_symbols=tuple(
            sorted(set(request.excluded_symbols) | set(excluded))
        ),
        truncated_from_start=request.truncated_from_start,
        truncated_from_end=request.truncated_from_end,
        truncation_calendar_source=request.truncation_calendar_source,
        truncation_sessions=request.truncation_sessions
    )


# ============================================================
# 4. 有效交易区间
# ============================================================

def _active_intervals(
    stock: dict,
    request: PipelineRequest,
    metadata: pd.DataFrame
):
    symbol = universe.normalize_symbol(
        stock.get("symbol")
    )

    start = pd.Timestamp(request.start_date)
    end = pd.Timestamp(request.end_date)

    if not metadata.empty:
        record = metadata[
            metadata["symbol"] == symbol
        ]

        if not record.empty:
            listed = pd.to_datetime(
                record.iloc[-1].get("list_date"),
                errors="coerce"
            )

            delisted = pd.to_datetime(
                record.iloc[-1].get("delist_date"),
                errors="coerce"
            )

            if pd.notna(listed):
                start = max(start, listed.normalize())

            if pd.notna(delisted):
                end = min(end, delisted.normalize())

    scopes = stock.get("membership_intervals") or [
        {
            "start_date": start,
            "end_date": end
        }
    ]

    intervals = []

    for scope in scopes:
        scope_start = pd.to_datetime(
            scope.get("start_date"),
            errors="coerce"
        )

        scope_end = pd.to_datetime(
            scope.get("end_date"),
            errors="coerce"
        )

        left = (
            max(start, scope_start.normalize())
            if pd.notna(scope_start)
            else start
        )

        right = (
            min(end, scope_end.normalize())
            if pd.notna(scope_end)
            else end
        )

        if left <= right:
            intervals.append((left, right))

    return intervals


# ============================================================
# 5. 数据覆盖审计
# ============================================================

def inspect_parquet(request: PipelineRequest) -> dict:
    """只读审计指定股票池及复权层的数据覆盖情况。"""

    started = time.perf_counter()

    expected = _pool_symbols(request.stocks)
    directory = _raw_dir(request.adjust)

    metadata = validator.load_stock_metadata()

    metadata_available = (
        not metadata.empty
        and metadata[
            ["list_date", "delist_date"]
        ].notna().any().any()
    )

    observed_by_symbol = {}
    unreadable = []
    layer_errors = []

    total = len(expected)

    print(
        f"\n[Coverage] 开始检查 {total} 只股票",
        flush=True
    )

    for index, symbol in enumerate(expected, 1):

        path = directory / f"{symbol}.parquet"

        if path.exists():

            try:
                frame = pd.read_parquet(path)

                if "trade_date" not in frame:
                    layer_errors.append({
                        "symbol": symbol,
                        "category": "missing_trade_date",
                        "detail": str(path)
                    })

                else:
                    if "adjust" in frame:
                        labels = set(
                            frame["adjust"]
                            .dropna()
                            .astype(str)
                        )

                        if labels and labels != {request.adjust}:
                            layer_errors.append({
                                "symbol": symbol,
                                "category": "adjustment_layer_mismatch",
                                "detail": (
                                    f"expected {request.adjust!r}"
                                )
                            })
                        else:
                            observed_by_symbol[symbol] = set(
                                pd.to_datetime(
                                    frame["trade_date"],
                                    errors="coerce"
                                ).dropna().dt.normalize()
                            )

                    else:
                        observed_by_symbol[symbol] = set(
                            pd.to_datetime(
                                frame["trade_date"],
                                errors="coerce"
                            ).dropna().dt.normalize()
                        )

            except Exception as exc:
                unreadable.append({
                    "symbol": symbol,
                    "category": "unreadable_file",
                    "detail": str(exc)
                })

        if index % 10 == 0 or index == total:
            print(
                f"[Coverage] {index}/{total} | "
                f"已读取：{len(observed_by_symbol)} | "
                f"不可读取：{len(unreadable)} | "
                f"复权层错误：{len(layer_errors)}",
                flush=True
            )

    all_observed = (
        set().union(*observed_by_symbol.values())
        if observed_by_symbol
        else set()
    )

    calendar, calendar_source = validator.load_trading_calendar(
        request.start_date,
        request.end_date,
        fallback_dates=all_observed
    )

    rows = []
    repair_tasks = []
    warnings = []
    missing = []
    incomplete = []
    out_of_scope = []

    stock_map = {
        universe.normalize_symbol(s["symbol"]): s
        for s in request.stocks
        if universe.normalize_symbol(s.get("symbol"))
    }

    for index, symbol in enumerate(expected, 1):

        intervals = _active_intervals(
            stock_map[symbol],
            request,
            metadata
        )

        expected_dates = {
            d
            for start, end in intervals
            for d in calendar
            if start <= d <= end
        }

        observed = observed_by_symbol.get(
            symbol, set()
        )

        absent = sorted(
            expected_dates - observed
        )

        row = {
            "dataset": ADJUST_TO_LAYER[request.adjust],
            "adjust": request.adjust,
            "symbol": symbol,

            "intervals": [
                {
                    "start_date": a.date().isoformat(),
                    "end_date": b.date().isoformat()
                }
                for a, b in intervals
            ],

            "expected_trading_days": len(expected_dates),

            "observed_trading_days": len(
                observed & expected_dates
            ),

            "missing_trading_days": [
                d.date().isoformat()
                for d in absent
            ],

            "calendar_source": calendar_source
        }

        rows.append(row)

        if not intervals:
            out_of_scope.append({
                "symbol": symbol,
                "category": "no_active_research_interval",
                "detail": "上市/退市或股票池有效区间与研究区间无交集。",
                "source_file_exists": (
                    directory / f"{symbol}.parquet"
                ).exists()
            })

            continue

        if symbol not in observed_by_symbol:

            missing.append(symbol)

            repair_tasks.append({
                "symbol": symbol,
                "reason": "missing_file",
                "intervals": row["intervals"],
                "adjust": request.adjust
            })

        elif absent:

            incomplete.append(symbol)

            category = (
                "unverified_trading_gap"
                if calendar_source not in {
                    "trading_calendar",
                    "index_daily"
                }
                else "suspension_or_market_data_gap"
            )

            warnings.append({
                "symbol": symbol,
                "category": category,
                "dates": row["missing_trading_days"],
                "detail": "缺少停牌日历或停牌标记；不自动采集。"
            })

        if index % 20 == 0 or index == total:
            print(
                f"[Coverage] 日期审计：{index}/{total}",
                flush=True
            )

    if not metadata_available:
        warnings.append({
            "symbol": "",
            "category": "lifecycle_metadata_unavailable",
            "dates": [],
            "detail": "上市/退市日期缺失。"
        })

    if calendar_source == "unavailable":
        warnings.append({
            "symbol": "",
            "category": "trading_calendar_unavailable",
            "dates": [],
            "detail": "未找到可用交易日历。"
        })

    status = (
        "BLOCKED"
        if unreadable or layer_errors
        else "COLLECTION_REQUIRED"
        if repair_tasks
        else "WARNING"
        if warnings
        else "PASS"
    )

    elapsed = time.perf_counter() - started

    print(
        f"\n[Coverage] 完成：{status} | "
        f"缺失文件 {len(missing)} | "
        f"不完整证券 {len(incomplete)} | "
        f"耗时 {elapsed:.2f}s",
        flush=True
    )

    return {
        "directory": directory,
        "adjust": request.adjust,
        "calendar_source": calendar_source,
        "status": status,
        "missing": missing,
        "incomplete": incomplete,
        "unreadable": unreadable,
        "layer_errors": layer_errors,
        "warnings": warnings,
        "coverage_rows": rows,
        "repair_tasks": repair_tasks,
        "out_of_scope": out_of_scope
    }


# ============================================================
# 6. 数据暂存
# ============================================================

def _stage_requested_parquet(
    request: PipelineRequest,
    destination: Path
) -> Path:

    started = time.perf_counter()

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = validator.load_stock_metadata()

    stocks_by_symbol = {
        universe.normalize_symbol(item["symbol"]): item
        for item in request.stocks
    }

    symbols = _pool_symbols(request.stocks)

    staged = 0
    skipped = 0
    total = len(symbols)

    print(
        f"\n[Staging] 开始暂存 {total} 只股票",
        flush=True
    )

    for index, symbol in enumerate(symbols, 1):

        intervals = _active_intervals(
            stocks_by_symbol[symbol],
            request,
            metadata
        )

        if not intervals:
            skipped += 1
            continue

        source = (
            _raw_dir(request.adjust)
            / f"{symbol}.parquet"
        )

        frame = pd.read_parquet(source)

        dates = pd.to_datetime(
            frame["trade_date"],
            errors="coerce"
        )

        active = pd.Series(
            False,
            index=frame.index
        )

        for left, right in intervals:
            active |= dates.between(left, right)

        selected = frame.loc[
            (dates.dt.date >= request.start_date)
            & (dates.dt.date <= request.end_date)
            & active
        ].copy()

        if selected.empty:
            skipped += 1

        else:
            temporary = (
                destination / f".{symbol}.tmp.parquet"
            )

            selected.to_parquet(
                temporary,
                index=False,
                compression="snappy"
            )

            temporary.replace(
                destination / f"{symbol}.parquet"
            )

            staged += 1

        if index % 10 == 0 or index == total:
            print(
                f"[Staging] {index}/{total} | "
                f"暂存 {staged} | 跳过 {skipped}",
                flush=True
            )

    stage_done(
        "Parquet 数据暂存",
        started,
        f"成功 {staged} | 跳过 {skipped}"
    )

    return destination


# ============================================================
# 7. Manifest
# ============================================================

def _expected_manifest(
    request: PipelineRequest,
    raw_files: list[Path],
    coverage: dict | None = None
) -> dict:

    return {
        "pool_fingerprint": registry.stock_fingerprint(
            _pool_symbols(request.stocks)
        ),

        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),

        "adjust": request.adjust,
        "frequency": request.frequency,

        "gap_policy": request.gap_policy,
        "excluded_symbols": list(request.excluded_symbols),

        "out_of_scope": (
            coverage or {}
        ).get("out_of_scope", []),

        "truncation": {
            "from_start_date": (
                request.truncated_from_start
                or request.start_date
            ).isoformat(),

            "from_end_date": (
                request.truncated_from_end
                or request.end_date
            ).isoformat(),

            "calendar_source": request.truncation_calendar_source,
            "sessions": request.truncation_sessions
        },

        "source_fingerprint": registry.source_fingerprint(
            raw_files
        )
    }


# ============================================================
# 8. 主 Pipeline
# ============================================================

def run_pipeline(
    request: PipelineRequest,
    allow_collect: bool = False
) -> dict:

    pipeline_started = time.perf_counter()

    def finish(status, **kwargs):
        elapsed = time.perf_counter() - pipeline_started

        print("\n" + "=" * 68)
        print(f"[Pipeline] 最终状态：{status}")
        print(f"[Pipeline] 总耗时：{elapsed:.2f}s")
        print("=" * 68)

        return {
            "status": status,
            **kwargs
        }

    if request.frequency != "day":
        raise ValueError("第一版 Pipeline 仅支持日线。")

    if request.adjust not in ADJUST_TO_LAYER:
        raise ValueError("复权方式仅支持 bfq、qfq、hfq。")

    if request.start_date > request.end_date:
        raise ValueError("开始日期不能晚于结束日期。")

    layer = ADJUST_TO_LAYER[request.adjust]

    print("\n" + "#" * 68)
    print("AShare_Quant Pipeline")
    print("#" * 68)

    print(f"股票数量：{len(request.stocks)}")
    print(f"研究区间：{request.start_date} 至 {request.end_date}")
    print(f"复权方式：{request.adjust or 'bfq'}")
    print(f"数据层：{layer}")
    print(f"频率：{request.frequency}")

    print("#" * 68)

    # --------------------------------------------------------
    # 1. Coverage Audit
    # --------------------------------------------------------

    started = stage_start("数据覆盖审计")

    coverage = inspect_parquet(request)

    stage_done(
        "数据覆盖审计",
        started,
        f"状态：{coverage['status']} | "
        f"缺失：{len(coverage['missing'])} | "
        f"不完整：{len(coverage['incomplete'])}"
    )

    if coverage["status"] == "BLOCKED":
        print("\n不可读取文件：")
        print(coverage["unreadable"])

        print("\n复权层错误：")
        print(coverage["layer_errors"])

        return finish(
            "BLOCKED",
            coverage=coverage,
            message="数据文件不可读或复权层混写。"
        )

    # --------------------------------------------------------
    # 2. Collector
    # --------------------------------------------------------

    collection_outcomes = {}

    if coverage["repair_tasks"]:

        if not allow_collect:
            return finish(
                "COLLECTION_REQUIRED",
                coverage=coverage,
                message="存在缺失文件，但没有获得采集授权。"
            )

        started = stage_start("Collector 定向数据采集")

        tasks = coverage["repair_tasks"]

        by_symbol = {
            universe.normalize_symbol(item["symbol"]): item
            for item in request.stocks
        }

        for index, task in enumerate(tasks, 1):

            symbol = task["symbol"]

            print(
                f"\n[Collector 总进度 {index}/{len(tasks)}] "
                f"{symbol}",
                flush=True
            )

            stock = by_symbol[symbol]

            for interval in task["intervals"]:

                result = collector.collect_stocks(
                    [stock],
                    date.fromisoformat(interval["start_date"]),
                    date.fromisoformat(interval["end_date"]),
                    request.adjust
                )

                collection_outcomes[symbol] = result.get(
                    "outcomes", {}
                ).get(
                    symbol,
                    {
                        "status": "FAILED",
                        "message": "Collector 未返回单股结果"
                    }
                )

        coverage = inspect_parquet(request)

        remaining = {
            task["symbol"]
            for task in coverage["repair_tasks"]
        }

        unresolved = [
            {
                "symbol": task["symbol"],
                **collection_outcomes.get(
                    task["symbol"], {}
                )
            }
            for task in tasks
            if (
                task["symbol"] in remaining
                or collection_outcomes.get(
                    task["symbol"], {}
                ).get("status") != "SUCCESS"
            )
        ]

        stage_done(
            "Collector 定向数据采集",
            started,
            f"处理 {len(tasks)} | "
            f"剩余缺口 {len(remaining)}"
        )

        if unresolved:
            return finish(
                "COLLECTION_UNAVAILABLE",
                coverage=coverage,
                collection_outcomes=collection_outcomes,
                unresolved=unresolved,
                message="部分证券未能成功补齐。"
            )

        if coverage["status"] == "BLOCKED":
            return finish(
                "BLOCKED",
                coverage=coverage,
                message="采集后发现文件损坏或复权层混写。"
            )

    else:
        print(
            "\n[Collector] 跳过："
            "当前股票池没有需要补齐的缺失文件。",
            flush=True
        )

    # --------------------------------------------------------
    # 3. Manifest 和缓存检查
    # --------------------------------------------------------

    source_dir = _raw_dir(request.adjust)

    raw_files = sorted(
        source_dir.glob("*.parquet")
    )

    expected = _expected_manifest(
        request,
        raw_files,
        coverage
    )

    provider_dir = (
        Path(config.QLIB_DATA_DIR)
        / "pipeline"
        / ADJUST_TO_QLIB[request.adjust]
        / expected["pool_fingerprint"]
    )

    reusable, reasons = registry.can_reuse(
        provider_dir,
        expected
    )

    if reusable:

        # 新增：缓存命中时也生成 Qlib 参数文件
        qlib_config_export = _export_qlib_config(
            request=request,
            provider_dir=provider_dir,
            layer=layer,
        )

        return finish(
            "reused",
            provider_dir=provider_dir,
            coverage=coverage,
            qlib_config_export=qlib_config_export
        )

    reports_root = (
        Path(config.REPORT_DIR)
        / "pipeline"
        / expected["pool_fingerprint"]
    )

    # --------------------------------------------------------
    # 4. Staging
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="ashare-pipeline-"
    ) as temporary:

        stage = Path(temporary)

        started = stage_start("Parquet 数据暂存")

        staged_source = _stage_requested_parquet(
            request,
            stage / "source"
        )

        staged_files = sorted(
            staged_source.glob("*.parquet")
        )

        if not staged_files:
            return finish(
                "STAGING_EMPTY",
                coverage=coverage,
                message="暂存目录没有可用的 Parquet 文件。"
            )

        stage_done(
            "Parquet 数据暂存",
            started,
            f"文件数量：{len(staged_files)}"
        )

        # ----------------------------------------------------
        # 5. Validator 第一轮
        # ----------------------------------------------------

        started = stage_start("Validator 第一轮验证")

        summary, first_coverage, first_issues = (
            validator.run_audit(
                data_dirs={layer: staged_source}
            )
        )

        first_report_dir = reports_root / "first"

        validator.write_reports(
            summary,
            first_coverage,
            first_issues,
            first_report_dir
        )

        print_validation_issues(
            first_issues,
            "第一轮验证结果"
        )

        stage_done(
            "Validator 第一轮验证",
            started,
            f"问题记录：{len(first_issues)}"
        )

        # 结构性问题不能交给 Cleaner 掩盖
        structural_categories = {
            "unreadable_file",
            "missing_columns",
            "file_symbol_mismatch"
        }

        structural = first_issues[
            first_issues["category"].isin(
                structural_categories
            )
        ] if not first_issues.empty else pd.DataFrame()

        if not structural.empty:
            return finish(
                "BLOCKED_FIRST_VALIDATION",
                issues=first_issues,
                coverage=coverage,
                message="发现结构性错误，停止 Cleaner 和转换。"
            )

        # ----------------------------------------------------
        # 6. Cleaner
        # ----------------------------------------------------

        clean_root = stage / "clean"
        quarantine_root = stage / "quarantine"

        cleaned_dir = clean_root / staged_source.name

        started = stage_start("Cleaner 数据清洗")

        cleaner_summary, cleaner_issues = cleaner.run_cleaner(
            layers=[layer],
            data_dirs={layer: staged_source},
            clean_root=clean_root,
            quarantine_root=quarantine_root,
            report_dir=reports_root / "cleaner",
            validator_report=(
                first_report_dir / "validator_issues.csv"
            )
        )

        cleaned_files = (
            sorted(cleaned_dir.glob("*.parquet"))
            if cleaned_dir.exists()
            else []
        )

        cleaned_count = (
            int(cleaner_summary["cleaned_files"].sum())
            if not cleaner_summary.empty
            and "cleaned_files" in cleaner_summary
            else 0
        )

        stage_done(
            "Cleaner 数据清洗",
            started,
            f"清洗文件：{cleaned_count} | "
            f"问题记录：{len(cleaner_issues)}"
        )

        if not cleaned_files:
            return finish(
                "CLEANING_EMPTY",
                coverage=coverage,
                cleaner_issues=cleaner_issues,
                message="Cleaner 没有留下可用文件。"
            )

        # ----------------------------------------------------
        # 7. Validator 第二轮
        # ----------------------------------------------------

        started = stage_start("Validator 第二轮验证")

        second_summary, second_coverage, second_issues = (
            validator.run_audit(
                data_dirs={layer: cleaned_dir}
            )
        )

        validator.write_reports(
            second_summary,
            second_coverage,
            second_issues,
            reports_root / "second"
        )

        print_validation_issues(
            second_issues,
            "第二轮验证结果"
        )

        stage_done(
            "Validator 第二轮验证",
            started,
            f"问题记录：{len(second_issues)}"
        )

        if _blocking(second_issues):
            return finish(
                "BLOCKED_SECOND_VALIDATION",
                issues=second_issues,
                coverage=coverage,
                cleaner_issues=cleaner_issues,
                reuse_mismatch=reasons,
                message="清洗后仍存在阻断性错误。"
            )

        # ----------------------------------------------------
        # 8. Qlib Converter
        # ----------------------------------------------------

        started = stage_start("Qlib 数据转换")

        result = qlib_converter.convert_source(
            cleaned_dir,
            provider_dir,
            ADJUST_TO_QLIB[request.adjust]
        )

        stage_done(
            "Qlib 数据转换",
            started,
            f"文件：{result.files} | 状态：{result.status}"
        )

        registry.write_manifest(
            provider_dir,
            {
                **expected,
                "raw_layer_files": len(raw_files),
                "converted_source_files": result.files,
                "converter_status": result.status
            }
        )

    final_status = (
        "WARNING"
        if (
            coverage["status"] == "WARNING"
            or not first_issues.empty
            or not cleaner_issues.empty
            or not second_issues.empty
        )
        else "PASS"
    )

    # 新增：正常转换成功后生成 Qlib 参数文件
    qlib_config_export = None

    if final_status in {"PASS", "WARNING"}:
        qlib_config_export = _export_qlib_config(
            request=request,
            provider_dir=provider_dir,
            layer=layer,
        )

    return finish(
        final_status,
        provider_dir=provider_dir,
        coverage=coverage,
        qlib_config_export=qlib_config_export,
        conversion=result,
        first_issues=first_issues,
        cleaner_issues=cleaner_issues,
        second_issues=second_issues,
        reuse_mismatch=reasons
    )


# ============================================================
# 9. 用户交互
# ============================================================

def prompt_request() -> PipelineRequest:

    print("Pipeline 第一版仅支持日线（day）。")

    stocks = universe.select_universe_interactive()

    if not stocks:
        raise ValueError("股票池为空。")

    has_membership = any(
        stock.get("membership_intervals")
        for stock in stocks
    )

    if has_membership:
        print(
            "历史股票池：按成分股有效区间审计。"
        )
    else:
        print(
            "当前/自定义股票池：按研究区间及上市、退市日期审计。"
        )

    start = _parse_date(
        input("研究开始日期（YYYY-MM-DD）：").strip()
    )

    end = _parse_date(
        input("研究结束日期（YYYY-MM-DD）：").strip()
    )

    if start > end:
        raise ValueError("开始日期不能晚于结束日期。")

    choice = (
        input("复权方式（bfq/qfq/hfq，默认 bfq）：")
        .strip()
        .lower()
        or "bfq"
    )

    adjust = {
        "bfq": "",
        "qfq": "qfq",
        "hfq": "hfq"
    }.get(choice)

    if adjust is None:
        raise ValueError("复权方式仅支持 bfq、qfq、hfq。")

    return PipelineRequest(
        stocks=stocks,
        start_date=start,
        end_date=end,
        adjust=adjust
    )


# ============================================================
# 10. 主程序
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="A股日线 Pipeline"
    )

    parser.add_argument(
        "--yes-collect",
        action="store_true",
        help="允许 Pipeline 自动调用 Collector"
    )

    args = parser.parse_args()

    request = prompt_request()

    # 先根据用户输入的研究区间补齐并验证交易日历
    try:
        _ensure_trading_calendar(request)
    except Exception as exc:
        print(f"\n[Pipeline] 交易日历准备失败，停止运行：{exc}")
        return

    # 交易日历准备完成后，再执行数据覆盖审计
    initial = inspect_parquet(request)

    if initial["out_of_scope"]:
        print(
            f"\n审计排除：{len(initial['out_of_scope'])} "
            "只股票与研究区间无有效交集。"
        )

    allow_collect = False

    if initial["status"] == "COLLECTION_REQUIRED":

        print(
            f"\n需要补齐文件：{len(initial['repair_tasks'])}"
        )

        allow_collect = (
            args.yes_collect
            or input(
                "是否调用 Collector 补齐缺口？[y/N] "
            ).strip().lower() in {"y", "yes"}
        )

        if not allow_collect:

            missing = ", ".join(
                task["symbol"]
                for task in initial["repair_tasks"]
            )

            print(f"\n未采集证券：{missing}")

            choice = input(
                "请选择："
                "1=按现有有效历史继续；"
                "2=排除缺失证券后继续；"
                "3/回车=停止："
            ).strip()

            if choice == "1":

                request = PipelineRequest(
                    stocks=request.stocks,
                    start_date=request.start_date,
                    end_date=request.end_date,
                    adjust=request.adjust,
                    frequency=request.frequency,
                    gap_policy="per_security_history"
                )

            elif choice == "2":

                request = exclude_unavailable_stocks(
                    request,
                    initial
                )

                print(
                    f"本次排除：{request.excluded_symbols}"
                )

            else:
                print("已停止。")
                return

    result = run_pipeline(
        request,
        allow_collect=allow_collect
    )

    print(f"\nPipeline 结果：{result['status']}")

    if "provider_dir" in result:
        print(f"Qlib Provider：{result['provider_dir']}")

    if result["status"] == "COLLECTION_UNAVAILABLE":
        print("\n未能补齐的证券：")
        print(result.get("unresolved", []))


if __name__ == "__main__":
    main()
