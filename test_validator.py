"""validator.py 的离线回归测试。"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import validator


def make_frame(symbol, dates, multiplier=1.0):
    return pd.DataFrame({"trade_date": pd.to_datetime(dates), "symbol": symbol,
                         "open": [10 * multiplier] * len(dates), "high": [11 * multiplier] * len(dates), "low": [9 * multiplier] * len(dates), "close": [10.5 * multiplier] * len(dates), "volume": [100] * len(dates), "amount": [1050] * len(dates)})


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(); root = Path(self.temp_dir.name)
        self.dirs = {name: root / name / "Stock_Daily" for name in ("Raw", "QFQ", "HFQ")}
        for directory in self.dirs.values(): directory.mkdir(parents=True)
        dates = ["2024-01-02", "2024-01-03"]
        make_frame("000001", dates).to_parquet(self.dirs["Raw"] / "000001.parquet", index=False)
        make_frame("000001", dates, 0.5).to_parquet(self.dirs["QFQ"] / "000001.parquet", index=False)
        make_frame("000001", dates, 2.0).to_parquet(self.dirs["HFQ"] / "000001.parquet", index=False)

    def tearDown(self): self.temp_dir.cleanup()

    def test_clean_adjusted_data_has_no_error_or_critical_issues(self):
        _, _, issues = validator.run_audit(data_dirs=self.dirs, database_path=Path("missing.duckdb"))
        serious = issues[issues["severity"].isin(["error", "critical"])]
        self.assertTrue(serious.empty, serious.to_string())

    def test_detects_duplicate_and_ohlc_error(self):
        path = self.dirs["Raw"] / "000001.parquet"; frame = pd.read_parquet(path)
        frame.loc[0, "low"] = 12
        pd.concat([frame, frame.iloc[[1]]], ignore_index=True).to_parquet(path, index=False)
        _, _, issues = validator.run_audit(data_dirs=self.dirs, database_path=Path("missing.duckdb"))
        self.assertIn("duplicate_record", set(issues["category"]))
        self.assertIn("ohlc_invalid", set(issues["category"]))

    def test_uncollected_qfq_is_status_not_quality_error(self):
        for path in self.dirs["QFQ"].glob("*.parquet"):
            path.unlink()
        _, _, issues = validator.run_audit(
            data_dirs=self.dirs, database_path=Path("missing.duckdb")
        )
        qfq = issues[issues["dataset"] == "QFQ"]
        self.assertEqual(set(qfq["category"]), {"not_collected"})
        self.assertEqual(set(qfq["severity"]), {"info"})

    def test_negative_qfq_prices_are_warnings_but_zero_prices_are_errors(self):
        path = self.dirs["QFQ"] / "000001.parquet"
        frame = pd.read_parquet(path)
        frame.loc[0, ["open", "high", "low", "close"]] = [-2.0, -1.0, -3.0, -2.5]
        frame.loc[1, ["open", "high", "low", "close"]] = [0.0, 1.0, -1.0, 0.5]
        frame.to_parquet(path, index=False)
        _, _, issues = validator.run_audit(
            data_dirs={"QFQ": self.dirs["QFQ"]},
            database_path=Path("missing.duckdb"),
        )
        qfq = issues[issues["symbol"] == "000001"].set_index("category")
        self.assertEqual(qfq.loc["negative_price", "severity"], "warning")
        self.assertEqual(qfq.loc["zero_price", "severity"], "error")

    def test_calendar_falls_back_to_observed_dates_without_database_calendar(self):
        dates, source = validator.load_trading_calendar(
            "2024-01-01", "2024-01-05", database_path=Path("missing.duckdb"),
            fallback_dates=[pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")],
        )
        self.assertEqual(source, "observed_union")
        self.assertEqual(dates, {pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")})


if __name__ == "__main__":
    unittest.main()
