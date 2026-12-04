"""Opt-in daily-data Pipeline; it leaves legacy commands and raw prices untouched."""
from __future__ import annotations

import argparse
import tempfile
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


ADJUST_TO_LAYER = {"": "Raw", "qfq": "QFQ", "hfq": "HFQ"}
ADJUST_TO_QLIB = {"": "bfq", "qfq": "qfq", "hfq": "hfq"}


@dataclass(frozen=True)
class PipelineRequest:
    stocks: list[dict]
    start_date: date
    end_date: date
    adjust: str
    frequency: str = "day"
    # A Qlib calendar is the union of the retained securities' actual dates.
    # Never reduce every security to one shared, fully-populated window.
    gap_policy: str = "per_security_history"
    excluded_symbols: tuple[str, ...] = ()
    truncated_from_start: date | None = None
    truncated_from_end: date | None = None
    truncation_calendar_source: str | None = None
    truncation_sessions: int | None = None


def _parse_date(value: str) -> date:
    parsed = pd.to_datetime(value, errors="raise").date()
    return parsed


def _raw_dir(adjust: str) -> Path:
    return Path(config.get_adjustment_paths(adjust)[0])


def _pool_symbols(stocks: list[dict]) -> list[str]:
    return sorted({universe.normalize_symbol(item["symbol"]) for item in stocks if universe.normalize_symbol(item["symbol"])})


def exclude_unavailable_stocks(request: PipelineRequest, coverage: dict) -> PipelineRequest:
    """Return an explicitly reduced research pool after a user decision.

    This never alters source Parquet.  Excluded symbols are retained in the
    manifest so a downstream analysis cannot mistake the reduced pool for the
    original request.
    """
    excluded = sorted({task["symbol"] for task in coverage.get("repair_tasks", [])})
    if not excluded:
        raise ValueError("没有可排除的不可补齐证券。")
    retained = [stock for stock in request.stocks if universe.normalize_symbol(stock.get("symbol")) not in excluded]
    if not retained:
        raise ValueError("排除后股票池为空，不能生成分析数据集。")
    return PipelineRequest(
        stocks=retained,
        start_date=request.start_date,
        end_date=request.end_date,
        adjust=request.adjust,
        frequency=request.frequency,
        gap_policy="exclude_unavailable",
        excluded_symbols=tuple(sorted(set(request.excluded_symbols) | set(excluded))),
        truncated_from_start=request.truncated_from_start,
        truncated_from_end=request.truncated_from_end,
        truncation_calendar_source=request.truncation_calendar_source,
        truncation_sessions=request.truncation_sessions,
    )


def _find_complete_window_legacy(request: PipelineRequest) -> tuple[PipelineRequest, dict]:
    """Keep the longest contiguous known-complete session window.

    This is an explicit analysis-time reduction: it never edits raw files.  A
    local index calendar is authoritative; an observed-union calendar is kept
    visibly marked as a weaker fallback rather than presented as proof.
    """
    metadata = validator.load_stock_metadata()
    stocks_by_symbol = {
        universe.normalize_symbol(stock.get("symbol")): stock
        for stock in request.stocks
        if universe.normalize_symbol(stock.get("symbol"))
    }
    def read_dates(path: Path) -> pd.DatetimeIndex:
        dates = pd.to_datetime(
            pd.read_parquet(path, columns=["trade_date"])["trade_date"], errors="coerce"
        ).dropna()
        return pd.DatetimeIndex(dates).normalize().unique()

    def merge_intervals(intervals: list[tuple[pd.Timestamp, pd.Timestamp]]):
        merged = []
        for left, right in sorted(intervals):
            if not merged or left > merged[-1][1] + pd.Timedelta(days=1):
                merged.append([left, right])
            else:
                merged[-1][1] = max(merged[-1][1], right)
        return [(left, right) for left, right in merged]

    # Avoid retaining every stock's full history in Python sets.  With 940
    # securities that can consume gigabytes and appear to freeze the terminal.
    calendar, calendar_source = validator.load_trading_calendar(request.start_date, request.end_date)
    if calendar_source != "index_daily":
        print("正在建立已观测交易日历（第 1/2 阶段）…", flush=True)
        observed_union: set[pd.Timestamp] = set()
        for number, symbol in enumerate(stocks_by_symbol, 1):
            path = _raw_dir(request.adjust) / f"{symbol}.parquet"
            if path.exists():
                try:
                    observed_union.update(read_dates(path))
                except Exception:
                    pass
            if number % 50 == 0 or number == len(stocks_by_symbol):
                print(f"  已读取日期列：{number}/{len(stocks_by_symbol)}", flush=True)
        calendar, calendar_source = validator.load_trading_calendar(
            request.start_date, request.end_date, fallback_dates=observed_union
        )
    sessions = pd.DatetimeIndex(sorted(calendar))
    if sessions.empty:
        raise ValueError("没有可用交易日历，无法安全截取完整区间。")

    active_by_symbol = {
        symbol: merge_intervals(_active_intervals(stock, request, metadata))
        for symbol, stock in stocks_by_symbol.items()
    }
    session_index = {session: position for position, session in enumerate(sessions)}
    active_delta = np.zeros(len(sessions) + 1, dtype=np.int32)
    for intervals in active_by_symbol.values():
        for left, right in intervals:
            first = int(sessions.searchsorted(left, side="left"))
            last = int(sessions.searchsorted(right, side="right"))
            if first < last:
                active_delta[first] += 1
                active_delta[last] -= 1

    print("正在核对每只股票的有效交易日（第 2/2 阶段）…", flush=True)
    observed_counts = np.zeros(len(sessions), dtype=np.int32)
    readable_symbols: set[str] = set()
    for number, symbol in enumerate(stocks_by_symbol, 1):
        path = _raw_dir(request.adjust) / f"{symbol}.parquet"
        if path.exists():
            try:
                dates = read_dates(path)
                readable_symbols.add(symbol)
                for left, right in active_by_symbol[symbol]:
                    eligible = dates[(dates >= left) & (dates <= right)]
                    positions = [session_index[item] for item in eligible if item in session_index]
                    if positions:
                        np.add.at(observed_counts, positions, 1)
            except Exception:
                pass
        if number % 50 == 0 or number == len(stocks_by_symbol):
            print(f"  已核对：{number}/{len(stocks_by_symbol)}", flush=True)

    active_counts = np.cumsum(active_delta[:-1])
    complete = (active_counts > 0) & (observed_counts == active_counts)
    best_start = best_end = current_start = None
    for index, usable in enumerate(complete):
        if usable:
            current_start = index if current_start is None else current_start
            if best_start is None or index - current_start >= best_end - best_start:
                best_start, best_end = current_start, index
        else:
            current_start = None
    if best_start is None or best_end - best_start + 1 < 2:
        raise ValueError("找不到所有当期有效证券都有行情的连续交易区间。")

    start, end = sessions[best_start].date(), sessions[best_end].date()
    retained = []
    for symbol, stock in stocks_by_symbol.items():
        active = _active_intervals(stock, request, metadata)
        if symbol in readable_symbols and any(left.date() <= end and right.date() >= start for left, right in active):
            retained.append(stock)
    if not retained:
        raise ValueError("截取后股票池为空。")
    retained_symbols = set(_pool_symbols(retained))
    excluded = tuple(sorted(set(request.excluded_symbols) | (set(stocks_by_symbol) - retained_symbols)))
    reduced = PipelineRequest(
        stocks=retained,
        start_date=start,
        end_date=end,
        adjust=request.adjust,
        frequency=request.frequency,
        gap_policy="truncate_complete_window",
        excluded_symbols=excluded,
        truncated_from_start=request.truncated_from_start or request.start_date,
        truncated_from_end=request.truncated_from_end or request.end_date,
        truncation_calendar_source=calendar_source,
        truncation_sessions=best_end - best_start + 1,
    )
    return reduced, {"start_date": start.isoformat(), "end_date": end.isoformat(),
                     "sessions": best_end - best_start + 1, "calendar_source": calendar_source,
                     "excluded_symbols": list(excluded)}


def truncate_to_complete_window(request: PipelineRequest) -> tuple[PipelineRequest, dict]:
    """Compatibility shim for the retired shared-window policy.

    Older interactive runs offered a "common complete window" option.  That
    option let one incomplete security shorten the calendar and remove other
    securities' valid history.  Keep the public helper for callers, but make
    it preserve every security's own valid interval instead.
    """
    preserved = PipelineRequest(
        stocks=request.stocks,
        start_date=request.start_date,
        end_date=request.end_date,
        adjust=request.adjust,
        frequency=request.frequency,
        gap_policy="per_security_history",
        excluded_symbols=request.excluded_symbols,
    )
    return preserved, {
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
        "sessions": None,
        "calendar_source": "per_security_history",
        "excluded_symbols": list(request.excluded_symbols),
    }


def _active_intervals(stock: dict, request: PipelineRequest, metadata: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Intersect research period, security lifecycle and pool membership.

    A historical-universe snapshot is an eligibility boundary, not a request
    for data before the index itself was observed.  Stocks without membership
    metadata (current/custom pools and legacy callers) use the full research
    period, still constrained by listing/delisting dates.
    """
    symbol = universe.normalize_symbol(stock.get("symbol"))
    start, end = pd.Timestamp(request.start_date), pd.Timestamp(request.end_date)
    if not metadata.empty:
        record = metadata[metadata["symbol"] == symbol]
        if not record.empty:
            listed = pd.to_datetime(record.iloc[-1].get("list_date"), errors="coerce")
            delisted = pd.to_datetime(record.iloc[-1].get("delist_date"), errors="coerce")
            if pd.notna(listed): start = max(start, listed.normalize())
            if pd.notna(delisted): end = min(end, delisted.normalize())
    scopes = stock.get("membership_intervals") or [{"start_date": start, "end_date": end}]
    intervals = []
    for scope in scopes:
        scope_start = pd.to_datetime(scope.get("start_date"), errors="coerce")
        scope_end = pd.to_datetime(scope.get("end_date"), errors="coerce")
        left = max(start, scope_start.normalize()) if pd.notna(scope_start) else start
        right = min(end, scope_end.normalize()) if pd.notna(scope_end) else end
        if left <= right:
            intervals.append((left, right))
    return intervals


def inspect_parquet(request: PipelineRequest) -> dict:
    """Read-only, lifecycle-aware coverage audit for exactly one adjustment layer."""
    expected = _pool_symbols(request.stocks)
    directory = _raw_dir(request.adjust)
    metadata = validator.load_stock_metadata()
    metadata_available = not metadata.empty and metadata[["list_date", "delist_date"]].notna().any().any()
    observed_by_symbol, unreadable, layer_errors = {}, [], []
    for symbol in expected:
        path = directory / f"{symbol}.parquet"
        if not path.exists():
            continue
        try:
            frame = pd.read_parquet(path, columns=None)
            if "trade_date" not in frame:
                layer_errors.append({"symbol": symbol, "category": "missing_trade_date", "detail": str(path)})
                continue
            if "adjust" in frame and set(frame["adjust"].dropna().astype(str)) not in ({request.adjust}, set()):
                layer_errors.append({"symbol": symbol, "category": "adjustment_layer_mismatch", "detail": f"expected {request.adjust!r}"})
                continue
            observed_by_symbol[symbol] = set(pd.to_datetime(frame["trade_date"], errors="coerce").dropna().dt.normalize())
        except Exception as exc:
            unreadable.append({"symbol": symbol, "category": "unreadable_file", "detail": str(exc)})
    all_observed = set().union(*observed_by_symbol.values()) if observed_by_symbol else set()
    calendar, calendar_source = validator.load_trading_calendar(request.start_date, request.end_date, fallback_dates=all_observed)
    rows, repair_tasks, warnings, missing, incomplete, out_of_scope = [], [], [], [], [], []
    stock_map = {universe.normalize_symbol(s["symbol"]): s for s in request.stocks if universe.normalize_symbol(s.get("symbol"))}
    for symbol in expected:
        intervals = _active_intervals(stock_map[symbol], request, metadata)
        expected_dates = {d for start, end in intervals for d in calendar if start <= d <= end}
        observed = observed_by_symbol.get(symbol, set())
        absent = sorted(expected_dates - observed)
        row = {"dataset": ADJUST_TO_LAYER[request.adjust], "adjust": request.adjust, "symbol": symbol,
               "intervals": [{"start_date": a.date().isoformat(), "end_date": b.date().isoformat()} for a, b in intervals],
               "expected_trading_days": len(expected_dates), "observed_trading_days": len(observed & expected_dates),
               "missing_trading_days": [d.date().isoformat() for d in absent], "calendar_source": calendar_source}
        rows.append(row)
        if not intervals:
            # The security belongs to the historical union, but not to this
            # request's effective research window.  This is an explicit
            # audit exclusion, never a data-collection repair task.
            out_of_scope.append({
                "symbol": symbol,
                "category": "no_active_research_interval",
                "detail": "上市/退市或股票池有效区间与研究区间无交集。",
                "source_file_exists": (directory / f"{symbol}.parquet").exists(),
            })
            continue
        if symbol not in observed_by_symbol:
            missing.append(symbol)
            repair_tasks.append({"symbol": symbol, "reason": "missing_file", "intervals": row["intervals"], "adjust": request.adjust})
        elif absent:
            incomplete.append(symbol)
            category = "unverified_trading_gap" if calendar_source != "index_daily" else "suspension_or_market_data_gap"
            warnings.append({"symbol": symbol, "category": category, "dates": row["missing_trading_days"],
                             "detail": "缺少停牌日历或停牌标记；不自动采集以免把正常停牌当缺口。"})
    if not metadata_available:
        warnings.append({"symbol": "", "category": "lifecycle_metadata_unavailable", "dates": [],
                         "detail": "上市/退市日期缺失；仅能按研究区间和股票池有效期审计。"})
    if calendar_source == "unavailable":
        warnings.append({"symbol": "", "category": "trading_calendar_unavailable", "dates": [],
                         "detail": "未找到本地指数交易日历或可用行情联合日历；不推断日线缺口。"})
    status = "BLOCKED" if unreadable or layer_errors else "COLLECTION_REQUIRED" if repair_tasks else "WARNING" if warnings else "PASS"
    return {"directory": directory, "adjust": request.adjust, "calendar_source": calendar_source,
            "status": status, "missing": missing, "incomplete": incomplete, "unreadable": unreadable,
            "layer_errors": layer_errors, "warnings": warnings, "coverage_rows": rows,
            "repair_tasks": repair_tasks, "out_of_scope": out_of_scope}


def _blocking(issues: pd.DataFrame) -> bool:
    return not issues.empty and issues["severity"].eq("error").any()


def _expected_manifest(request: PipelineRequest, raw_files: list[Path], coverage: dict | None = None) -> dict:
    return {
        "pool_fingerprint": registry.stock_fingerprint(_pool_symbols(request.stocks)),
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
        "adjust": request.adjust,
        "frequency": request.frequency,
        "gap_policy": request.gap_policy,
        "excluded_symbols": list(request.excluded_symbols),
        # A historical-union member may have no overlap with this research
        # window.  Retain that decision in the provider manifest so it is not
        # mistaken for a silently missing source file on reuse.
        "out_of_scope": (coverage or {}).get("out_of_scope", []),
        "truncation": {
            "from_start_date": (request.truncated_from_start or request.start_date).isoformat(),
            "from_end_date": (request.truncated_from_end or request.end_date).isoformat(),
            "calendar_source": request.truncation_calendar_source,
            "sessions": request.truncation_sessions,
        },
        "source_fingerprint": registry.source_fingerprint(raw_files),
    }


def _stage_requested_parquet(request: PipelineRequest, destination: Path) -> Path:
    """Create an isolated, date-bounded Pipeline input; raw Parquet is read only.

    Callers must audit via :func:`inspect_parquet` first.  Securities without
    an active interval are intentionally absent from the staged set; their
    reason is retained in ``coverage['out_of_scope']`` rather than concealed
    as a missing-file read error.
    """
    destination.mkdir(parents=True, exist_ok=True)
    metadata = validator.load_stock_metadata()
    stocks_by_symbol = {universe.normalize_symbol(item["symbol"]): item for item in request.stocks}
    for symbol in _pool_symbols(request.stocks):
        intervals = _active_intervals(stocks_by_symbol[symbol], request, metadata)
        if not intervals:
            continue
        source = _raw_dir(request.adjust) / f"{symbol}.parquet"
        frame = pd.read_parquet(source)
        dates = pd.to_datetime(frame["trade_date"], errors="coerce")
        active = pd.Series(False, index=frame.index)
        for left, right in intervals:
            active |= dates.between(left, right)
        selected = frame.loc[(dates.dt.date >= request.start_date) & (dates.dt.date <= request.end_date) & active].copy()
        if selected.empty:
            continue
        temporary = destination / f".{symbol}.tmp.parquet"
        selected.to_parquet(temporary, index=False, compression="snappy")
        temporary.replace(destination / f"{symbol}.parquet")
    return destination


def run_pipeline(request: PipelineRequest, allow_collect: bool = False) -> dict:
    """Run the guarded daily pipeline.  Collection is impossible without opt-in."""
    if request.frequency != "day":
        raise ValueError("第一版 Pipeline 仅支持 day；当前没有分钟线采集或转换支持。")
    if request.adjust not in ADJUST_TO_LAYER:
        raise ValueError("复权方式仅支持 bfq（不复权）、qfq、hfq。")
    if request.start_date > request.end_date:
        raise ValueError("开始日期不能晚于结束日期。")
    coverage = inspect_parquet(request)
    if coverage["status"] == "BLOCKED":
        return {"status": "BLOCKED", "coverage": coverage,
                "message": "发现不可读文件或复权层混写；请先修复数据质量，未调用 Collector。"}
    if coverage["repair_tasks"] and not allow_collect:
        return {"status": "COLLECTION_REQUIRED", "coverage": coverage,
                "message": "存在可补齐的缺失文件；未获得许可，未调用 Collector。"}
    if coverage["repair_tasks"]:
        by_symbol = {universe.normalize_symbol(item["symbol"]): item for item in request.stocks}
        collection_outcomes = {}
        for task in coverage["repair_tasks"]:
            stock = by_symbol[task["symbol"]]
            # Never turn a targeted repair into a full-pool recollection.
            for interval in task["intervals"]:
                result = collector.collect_stocks(
                    [stock], date.fromisoformat(interval["start_date"]),
                    date.fromisoformat(interval["end_date"]), request.adjust,
                )
                collection_outcomes[task["symbol"]] = result.get("outcomes", {}).get(
                    task["symbol"], {"status": "FAILED", "message": "Collector 未返回单股结果"}
                )
        coverage = inspect_parquet(request)
        unresolved = [
            {"symbol": task["symbol"], **collection_outcomes.get(task["symbol"], {})}
            for task in coverage["repair_tasks"]
            if collection_outcomes.get(task["symbol"], {}).get("status") != "SUCCESS"
        ]
        if unresolved:
            return {"status": "COLLECTION_UNAVAILABLE", "coverage": coverage,
                    "collection_outcomes": collection_outcomes, "unresolved": unresolved,
                    "message": "定向采集已完成，但数据源未返回部分缺失证券；请更换数据源或明确排除后再继续。"}
        if coverage["status"] in {"BLOCKED", "COLLECTION_REQUIRED"}:
            return {"status": coverage["status"], "coverage": coverage,
                    "message": "定向采集后仍存在阻断性问题，已阻止后续转换。"}

    source_dir = _raw_dir(request.adjust)
    raw_files = sorted(source_dir.glob("*.parquet"))
    expected = _expected_manifest(request, raw_files, coverage)
    provider_dir = Path(config.QLIB_DATA_DIR) / "pipeline" / ADJUST_TO_QLIB[request.adjust] / expected["pool_fingerprint"]
    reusable, reasons = registry.can_reuse(provider_dir, expected)
    if reusable:
        return {"status": "reused", "provider_dir": provider_dir, "coverage": coverage}

    layer = ADJUST_TO_LAYER[request.adjust]
    reports_root = Path(config.REPORT_DIR) / "pipeline" / expected["pool_fingerprint"]
    # Keep each run's selected input and Cleaned output outside project data.
    # This makes retries unable to consume stale files from an earlier run.
    with tempfile.TemporaryDirectory(prefix="ashare-pipeline-") as temporary:
        stage = Path(temporary)
        staged_source = _stage_requested_parquet(request, stage / "source")
        summary, first_coverage, first_issues = validator.run_audit(data_dirs={layer: staged_source})
        validator.write_reports(summary, first_coverage, first_issues, reports_root / "first")
        if _blocking(first_issues):
            return {"status": "blocked_first_validation", "issues": first_issues,
                    "coverage": coverage, "reuse_mismatch": reasons}
        clean_root, quarantine_root = stage / "clean", stage / "quarantine"
        cleaner.run_cleaner(layers=[layer], data_dirs={layer: staged_source}, clean_root=clean_root,
                            quarantine_root=quarantine_root, report_dir=reports_root / "cleaner")
        cleaned_dir = clean_root / staged_source.name
        second_summary, second_coverage, second_issues = validator.run_audit(data_dirs={layer: cleaned_dir})
        validator.write_reports(second_summary, second_coverage, second_issues, reports_root / "second")
        if _blocking(second_issues):
            return {"status": "blocked_second_validation", "issues": second_issues,
                    "coverage": coverage, "reuse_mismatch": reasons}
        result = qlib_converter.convert_source(cleaned_dir, provider_dir, ADJUST_TO_QLIB[request.adjust])
        # ``raw_files`` describes the whole collector layer.  The pipeline
        # converter receives the staged subset, so record both counts instead
        # of falsely labelling all raw files as converted inputs.
        registry.write_manifest(provider_dir, {**expected, "raw_layer_files": len(raw_files),
                                               "converted_source_files": result.files,
                                               "converter_status": result.status})
    return {"status": "WARNING" if coverage["status"] == "WARNING" else "PASS", "provider_dir": provider_dir, "coverage": coverage,
            "conversion": result, "reuse_mismatch": reasons}


def prompt_request() -> PipelineRequest:
    print("Pipeline 第一版仅支持日线（day），不支持分钟线。")
    stocks = universe.select_universe_interactive()
    print("历史沪深300按周度快照有效区间审计；研究区间不会强加给尚未纳入的股票。")
    start = _parse_date(input("研究开始日期（YYYY-MM-DD）：").strip())
    end = _parse_date(input("研究结束日期（YYYY-MM-DD）：").strip())
    choice = input("复权方式（bfq/qfq/hfq，默认 bfq）：").strip().lower() or "bfq"
    adjust = {"bfq": "", "qfq": "qfq", "hfq": "hfq"}.get(choice)
    if adjust is None:
        raise ValueError("复权方式仅支持 bfq、qfq、hfq。")
    return PipelineRequest(stocks, start, end, adjust)


def main() -> None:
    parser = argparse.ArgumentParser(description="A股日线 Pipeline（Collector 需交互确认）")
    parser.add_argument("--yes-collect", action="store_true", help="在已交互确认配置后允许调用 Collector")
    args = parser.parse_args()
    request = prompt_request()
    initial = inspect_parquet(request)
    if initial["out_of_scope"]:
        without_source = [
            item["symbol"] for item in initial["out_of_scope"]
            if not item["source_file_exists"]
        ]
        print(
            f"审计排除：{len(initial['out_of_scope'])} 只股票与本次研究区间无有效交集；"
            "它们不会进入暂存或转换。"
        )
        if without_source:
            print(f"其中缺少原始文件：{', '.join(without_source)}（已按无有效区间记录，不自动采集）。")
    allow_collect = False
    if initial["status"] == "COLLECTION_REQUIRED":
        print(f"审计结果：{initial['status']}；可定向修复文件 {len(initial['repair_tasks'])} 个，未验证交易日缺口 {len(initial['incomplete'])} 个。")
        allow_collect = args.yes_collect or input("是否调用 Collector 补齐缺口？[y/N] ").strip().lower() in {"y", "yes"}
        if not allow_collect:
            missing = ", ".join(task["symbol"] for task in initial["repair_tasks"])
            choice = input(
                f"未采集。可补齐缺口证券：{missing}。请选择："
                "1=按每只股票现有有效历史继续；2=仅本次排除这些证券后继续；3/回车=停止："
            ).strip()
            if choice == "1":
                request, _ = truncate_to_complete_window(request)
                print("将保留每只股票在其上市、退市及股票池有效期内的实际记录；不会截断市场日历。")
            elif choice == "2":
                try:
                    request = exclude_unavailable_stocks(request, initial)
                except ValueError as exc:
                    print(f"无法排除后继续：{exc}；已按严格模式停止。")
                else:
                    print(f"已排除 {', '.join(request.excluded_symbols)}；将写入 manifest，最终分析不会包含它们。")
            elif choice not in {"", "3"}:
                print("输入无效；已按严格模式停止。")
    result = run_pipeline(request, allow_collect=allow_collect)
    if result["status"] == "COLLECTION_UNAVAILABLE":
        unavailable = ", ".join(item["symbol"] for item in result["unresolved"])
        print(f"数据源未返回以下证券：{unavailable}")
        choice = input("请选择：1=按每只股票现有有效历史继续；2=仅本次排除这些证券后继续；3/回车=停止：").strip()
        if choice == "1":
            request, _ = truncate_to_complete_window(request)
            print("将保留每只股票在其上市、退市及股票池有效期内的实际记录；不会截断市场日历。")
            result = run_pipeline(request, allow_collect=False)
        elif choice == "2":
            try:
                request = exclude_unavailable_stocks(request, result["coverage"])
            except ValueError as exc:
                print(f"无法排除后继续：{exc}；已按严格模式停止。")
            else:
                print(f"已排除 {', '.join(request.excluded_symbols)}；将写入 manifest，最终分析不会包含它们。")
                result = run_pipeline(request, allow_collect=False)
        elif choice not in {"", "3"}:
            print("输入无效；已按严格模式停止。")
    print(f"Pipeline 结果：{result['status']}")
    if "provider_dir" in result:
        print(f"Qlib Provider：{result['provider_dir']}")


if __name__ == "__main__":
    main()
