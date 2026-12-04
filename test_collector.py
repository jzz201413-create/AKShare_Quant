"""离线验证日线采集器的复权参数和存储隔离。"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import collector
import config


class CollectorAdjustmentTests(unittest.TestCase):
    def setUp(self):
        self.original_api = collector.ak.stock_zh_a_hist_em
        self.original_dirs = config.ADJUST_DATA_DIRS.copy()
        self.requested_adjustments = []
        self.source = pd.DataFrame({
            "日期": ["2024-01-02", "2024-01-03"],
            "开盘": [1.0, 2.0], "收盘": [1.1, 2.1],
            "最高": [1.2, 2.2], "最低": [0.9, 1.9],
            "成交量": [10, 20], "成交额": [11, 22],
        })

        def fake_api(**kwargs):
            self.requested_adjustments.append(kwargs["adjust"])
            return self.source.copy()

        collector.ak.stock_zh_a_hist_em = fake_api

    def tearDown(self):
        collector.ak.stock_zh_a_hist_em = self.original_api
        config.ADJUST_DATA_DIRS = self.original_dirs

    def test_fetch_passes_all_supported_adjustments(self):
        for adjust in ("", "qfq", "hfq"):
            result = collector.fetch_stock_daily(
                "000001", "20240101", "20240131", adjust
            )
            self.assertEqual(set(result["adjust"]), {adjust})

        self.assertEqual(self.requested_adjustments, ["", "qfq", "hfq"])

    def test_parquet_merge_isolated_by_adjustment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config.ADJUST_DATA_DIRS = {
                "": root / "Raw" / "Stock_Daily",
                "qfq": root / "QFQ" / "Stock_Daily",
                "hfq": root / "HFQ" / "Stock_Daily",
            }
            qfq_path = config.ADJUST_DATA_DIRS["qfq"] / "000001.parquet"
            raw_path = config.ADJUST_DATA_DIRS[""] / "000001.parquet"
            qfq = collector.fetch_stock_daily(
                "000001", "20240101", "20240131", "qfq"
            )

            self.assertEqual(
                collector.save_data(qfq, qfq_path, "000001", "qfq"), 2
            )
            replacement = qfq.copy()
            replacement.loc[replacement.index[-1], "close"] = 9.9
            self.assertEqual(
                collector.save_data(
                    replacement, qfq_path, "000001", "qfq"
                ), 2
            )

            saved = pd.read_parquet(qfq_path)
            self.assertEqual(len(saved), 2)
            self.assertEqual(set(saved["adjust"]), {"qfq"})
            self.assertEqual(
                saved.loc[
                    saved["trade_date"] == pd.Timestamp("2024-01-03"), "close"
                ].iat[0],
                9.9,
            )
            with self.assertRaises(ValueError):
                collector.save_data(qfq, raw_path, "000001", "qfq")

            saved.loc[0, "adjust"] = "hfq"
            saved.to_parquet(qfq_path, index=False)
            with self.assertRaises(ValueError):
                collector.save_data(qfq, qfq_path, "000001", "qfq")


if __name__ == "__main__":
    unittest.main()
