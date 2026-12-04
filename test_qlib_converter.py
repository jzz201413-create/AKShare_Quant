import numpy as np
import pandas as pd
import pytest
import json

import qlib_converter


def make_frame(symbol="000001"):
    return pd.DataFrame({
        "trade_date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "symbol": [symbol, symbol],
        "open": [10.0, 11.0], "high": [11.0, 12.0], "low": [9.0, 10.0], "close": [10.5, 11.5],
        "volume": [100, 120], "amount": [1000.0, 1200.0],
    })


@pytest.fixture
def isolated_paths(tmp_path, monkeypatch):
    sources = {layer: tmp_path / layer / "Stock_Daily" for layer in qlib_converter.LAYERS}
    for path in sources.values():
        path.mkdir(parents=True)
    monkeypatch.setattr(qlib_converter, "LAYERS", sources)
    monkeypatch.setattr(qlib_converter.config, "QLIB_DATA_DIR", tmp_path / "Qlib")
    return sources


def test_conversion_is_repeatable_and_layer_isolated(isolated_paths):
    make_frame().to_parquet(isolated_paths["bfq"] / "000001.parquet", index=False)
    result = qlib_converter.convert_layer("bfq")
    assert result.status == "converted" and result.dates == 2
    assert qlib_converter.convert_layer("bfq").status == "skipped"
    root = qlib_converter.config.QLIB_DATA_DIR / "bfq"
    assert (root / "calendars" / "day.txt").read_text().splitlines() == ["2024-01-02", "2024-01-03"]
    assert (root / "instruments" / "all.txt").read_text().splitlines() == ["sz000001\t2024-01-02\t2024-01-03"]
    assert np.fromfile(root / "features" / "sz000001" / "close.day.bin", dtype=np.float32).tolist() == pytest.approx([10.5, 11.5])
    assert not (qlib_converter.config.QLIB_DATA_DIR / "hfq").exists()
    manifest = json.loads((root / ".qlib_converter_manifest.json").read_text())
    assert manifest["calendar_days"] == 2
    assert manifest["source_audit"] == [{
        "file": "000001.parquet", "symbol": "000001", "instrument": "sz000001",
        "rows": 2, "start_date": "2024-01-02", "end_date": "2024-01-03",
        "fields": ["open", "high", "low", "close", "volume", "amount"],
    }]


def test_duplicate_source_rows_are_rejected(isolated_paths):
    data = pd.concat([make_frame(), make_frame().iloc[[0]]], ignore_index=True)
    data.to_parquet(isolated_paths["hfq"] / "000001.parquet", index=False)
    with pytest.raises(qlib_converter.ConversionError, match="duplicate"):
        qlib_converter.convert_layer("hfq")


def test_stock_code_mapping():
    assert qlib_converter.to_qlib_instrument("000001") == "sz000001"
    assert qlib_converter.to_qlib_instrument("600000") == "sh600000"
    assert qlib_converter.to_qlib_instrument("830001") == "bj830001"


def test_qfq_negative_prices_are_convertible_but_zero_and_bfq_negative_are_not(isolated_paths):
    qfq = make_frame()
    qfq.loc[0, ["open", "high", "low", "close"]] = [-10.0, -9.0, -11.0, -10.5]
    qfq.to_parquet(isolated_paths["qfq"] / "000001.parquet", index=False)
    assert qlib_converter.convert_layer("qfq").status == "converted"

    zero = make_frame()
    zero.loc[0, "close"] = 0.0
    zero.to_parquet(isolated_paths["qfq"] / "000001.parquet", index=False)
    with pytest.raises(qlib_converter.ConversionError, match="invalid OHLC"):
        qlib_converter.convert_layer("qfq", force=True)

    qfq.to_parquet(isolated_paths["bfq"] / "000001.parquet", index=False)
    with pytest.raises(qlib_converter.ConversionError, match="invalid OHLC"):
        qlib_converter.convert_layer("bfq")
