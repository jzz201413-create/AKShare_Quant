"""Regression tests for Pipeline Parquet coverage checks."""

from datetime import date
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import config
import pipeline


class PipelineCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self.temp_dir.name) / "Raw" / "Stock_Daily"
        self.raw_dir.mkdir(parents=True)
        self.original_dirs = config.ADJUST_DATA_DIRS.copy()
        config.ADJUST_DATA_DIRS = {"": self.raw_dir, "qfq": self.raw_dir, "hfq": self.raw_dir}
        pd.DataFrame({"trade_date": pd.to_datetime(["2005-01-04", "2024-12-31"])}).to_parquet(
            self.raw_dir / "000001.parquet", index=False
        )
        self.request = pipeline.PipelineRequest(
            stocks=[{"symbol": "000001"}],
            start_date=date(1990, 1, 1),
            end_date=date(2024, 12, 31),
            adjust="",
        )

    def tearDown(self):
        config.ADJUST_DATA_DIRS = self.original_dirs
        self.temp_dir.cleanup()

    @patch("pipeline.validator.load_stock_metadata")
    def test_listing_date_is_the_effective_coverage_start(self, load_metadata):
        load_metadata.return_value = pd.DataFrame({
            "symbol": ["000001"],
            "list_date": [pd.Timestamp("2005-01-04")],
            "delist_date": [pd.NaT],
        })

        coverage = pipeline.inspect_parquet(self.request)

        self.assertEqual(coverage["incomplete"], [])

    @patch("pipeline.validator.load_stock_metadata")
    def test_missing_listing_metadata_does_not_invent_pre_file_calendar(self, load_metadata):
        load_metadata.return_value = pd.DataFrame(
            columns=["symbol", "list_date", "delist_date"]
        )

        coverage = pipeline.inspect_parquet(self.request)

        self.assertEqual(coverage["incomplete"], [])
        self.assertEqual(coverage["status"], "WARNING")

    @patch("pipeline.validator.load_trading_calendar")
    @patch("pipeline.validator.load_stock_metadata")
    def test_listing_date_does_not_relax_required_end(self, load_metadata, calendar):
        load_metadata.return_value = pd.DataFrame({
            "symbol": ["000001"],
            "list_date": [pd.Timestamp("2005-01-04")],
            "delist_date": [pd.NaT],
        })
        request = pipeline.PipelineRequest(
            stocks=self.request.stocks,
            start_date=self.request.start_date,
            end_date=date(2025, 1, 2),
            adjust=self.request.adjust,
        )
        calendar.return_value = ({pd.Timestamp("2005-01-04"), pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-02")}, "index_daily")

        coverage = pipeline.inspect_parquet(request)

        self.assertEqual(coverage["incomplete"], ["000001"])

    @patch("pipeline.validator.load_trading_calendar")
    @patch("pipeline.validator.load_stock_metadata")
    def test_historical_membership_limits_expected_dates(self, load_metadata, calendar):
        pd.DataFrame({"trade_date": pd.to_datetime(["2006-01-02"])}).to_parquet(
            self.raw_dir / "000001.parquet", index=False
        )
        load_metadata.return_value = pd.DataFrame({"symbol": ["000001"], "list_date": [pd.Timestamp("2005-01-04")], "delist_date": [pd.NaT]})
        calendar.return_value = ({pd.Timestamp("2006-01-02"), pd.Timestamp("2024-12-31")}, "index_daily")
        request = pipeline.PipelineRequest(
            stocks=[{"symbol": "000001", "membership_intervals": [{"start_date": "2006-01-02", "end_date": "2006-01-02"}]}],
            start_date=date(1990, 1, 1), end_date=date(2024, 12, 31), adjust="",
        )
        coverage = pipeline.inspect_parquet(request)
        self.assertEqual(coverage["coverage_rows"][0]["expected_trading_days"], 1)
        self.assertEqual(coverage["incomplete"], [])

    @patch("pipeline.validator.load_trading_calendar")
    @patch("pipeline.validator.load_stock_metadata")
    def test_trading_gap_is_warning_not_blind_collection(self, load_metadata, calendar):
        load_metadata.return_value = pd.DataFrame({"symbol": ["000001"], "list_date": [pd.Timestamp("2005-01-04")], "delist_date": [pd.NaT]})
        calendar.return_value = ({pd.Timestamp("2005-01-04"), pd.Timestamp("2005-01-05"), pd.Timestamp("2024-12-31")}, "index_daily")
        coverage = pipeline.inspect_parquet(self.request)
        self.assertEqual(coverage["status"], "WARNING")
        self.assertEqual(coverage["repair_tasks"], [])
        self.assertEqual(coverage["warnings"][0]["category"], "suspension_or_market_data_gap")

    @patch("pipeline.validator.load_stock_metadata")
    def test_adjustment_layer_mismatch_blocks_pipeline(self, load_metadata):
        load_metadata.return_value = pd.DataFrame(columns=["symbol", "list_date", "delist_date"])
        pd.DataFrame({"trade_date": pd.to_datetime(["2024-12-31"]), "adjust": ["hfq"]}).to_parquet(
            self.raw_dir / "000001.parquet", index=False
        )
        request = pipeline.PipelineRequest(self.request.stocks, self.request.start_date, self.request.end_date, "qfq")
        coverage = pipeline.inspect_parquet(request)
        self.assertEqual(coverage["status"], "BLOCKED")
        self.assertEqual(coverage["layer_errors"][0]["category"], "adjustment_layer_mismatch")

    @patch("pipeline.inspect_parquet")
    @patch("pipeline.collector.collect_stocks")
    def test_empty_targeted_repair_is_reported_as_unavailable_not_required(self, collect, inspect):
        """A source-confirmed empty result must not be reported as another opt-in request."""
        pending = {
            "status": "COLLECTION_REQUIRED", "repair_tasks": [{
                "symbol": "000001", "intervals": [{"start_date": "1990-01-01", "end_date": "2024-12-31"}],
                "adjust": "",
            }],
        }
        inspect.side_effect = [pending, pending]
        collect.return_value = {
            "SUCCESS": 0, "EMPTY": 1, "FAILED": 0, "SKIPPED": 0,
            "outcomes": {"000001": {"status": "EMPTY", "row_count": 0, "message": "no data"}},
        }

        result = pipeline.run_pipeline(self.request, allow_collect=True)

        self.assertEqual(result["status"], "COLLECTION_UNAVAILABLE")
        self.assertEqual(result["unresolved"][0]["symbol"], "000001")
        self.assertEqual(result["unresolved"][0]["status"], "EMPTY")

    @patch("pipeline.validator.load_stock_metadata")
    def test_legacy_shared_window_helper_preserves_individual_histories(self, load_metadata):
        """A short-lived security must not shorten another security's history."""
        load_metadata.return_value = pd.DataFrame(columns=["symbol", "list_date", "delist_date"])
        request = pipeline.PipelineRequest(
            stocks=[{"symbol": "000001"}, {"symbol": "000002"}],
            start_date=date(2006, 1, 2), end_date=date(2024, 12, 31), adjust="",
        )
        preserved, detail = pipeline.truncate_to_complete_window(request)
        self.assertEqual(preserved.start_date, request.start_date)
        self.assertEqual(preserved.end_date, request.end_date)
        self.assertEqual(preserved.stocks, request.stocks)
        self.assertEqual(preserved.gap_policy, "per_security_history")
        self.assertEqual(detail["calendar_source"], "per_security_history")

    @patch("pipeline.validator.load_stock_metadata")
    def test_stage_preserves_delisted_and_newer_security_records(self, load_metadata):
        load_metadata.return_value = pd.DataFrame({
            "symbol": ["000001", "000002"],
            "list_date": [pd.Timestamp("2005-01-04"), pd.Timestamp("2024-01-02")],
            "delist_date": [pd.Timestamp("2010-01-04"), pd.NaT],
        })
        pd.DataFrame({"trade_date": pd.to_datetime(["2006-01-02", "2010-01-04"]), "symbol": ["000001", "000001"]}).to_parquet(self.raw_dir / "000001.parquet", index=False)
        pd.DataFrame({"trade_date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "symbol": ["000002", "000002"]}).to_parquet(self.raw_dir / "000002.parquet", index=False)
        request = pipeline.PipelineRequest(
            stocks=[{"symbol": "000001"}, {"symbol": "000002"}],
            start_date=date(2006, 1, 2), end_date=date(2024, 12, 31), adjust="",
        )
        with tempfile.TemporaryDirectory() as destination:
            stage = pipeline._stage_requested_parquet(request, Path(destination))
            self.assertEqual(len(pd.read_parquet(stage / "000001.parquet")), 2)
            self.assertEqual(len(pd.read_parquet(stage / "000002.parquet")), 2)

    @patch("pipeline.validator.load_stock_metadata")
    def test_missing_historical_member_outside_research_window_is_audited_not_staged(self, load_metadata):
        """A delisted historical member must not cause an unguarded source read."""
        load_metadata.return_value = pd.DataFrame(
            columns=["symbol", "list_date", "delist_date"]
        )
        request = pipeline.PipelineRequest(
            stocks=[{
                "symbol": "000022",
                "membership_intervals": [{"start_date": "2006-01-02", "end_date": "2007-06-25"}],
            }],
            start_date=date(2008, 12, 2), end_date=date(2026, 12, 2), adjust="",
        )

        coverage = pipeline.inspect_parquet(request)

        self.assertEqual(coverage["repair_tasks"], [])
        self.assertEqual(coverage["out_of_scope"][0]["symbol"], "000022")
        self.assertEqual(coverage["out_of_scope"][0]["category"], "no_active_research_interval")
        self.assertFalse(coverage["out_of_scope"][0]["source_file_exists"])
        with tempfile.TemporaryDirectory() as destination:
            stage = pipeline._stage_requested_parquet(request, Path(destination))
            self.assertFalse((stage / "000022.parquet").exists())


if __name__ == "__main__":
    unittest.main()
