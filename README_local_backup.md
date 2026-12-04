# AShare_Quant

A 股量化研究数据基础设施。

本项目旨在建立一套完整的 A 股历史行情数据处理流程，为后续基于 Microsoft Qlib 的量化研究提供标准化数据。

## 1. 项目数据处理架构

整个数据处理流程分为三个核心阶段：

```text
数据源
  │
  ▼
Collector（数据采集）
  │
  ▼
原始行情数据库
  │
  ▼
Validator（数据质量验证）
  │
  ▼
通过验证的数据
  │
  ▼
Qlib Converter（格式转换）
  │
  ▼
Qlib 标准数据集
```

## 2. 核心模块

### 2.1 Collector — 数据采集

文件：`collector.py`

负责从外部数据源获取 A 股历史行情数据，并按照项目数据库结构进行存储。

项目数据库分为三个复权层级：

- `Data/`：具体目录以项目实际结构为准
- 不复权数据
- 前复权数据
- 后复权数据

采集模块需要保证数据完整性，并尽可能支持重复采集的幂等性。

### 2.2 Validator — 数据质量验证

文件：`validator.py`

负责检查采集数据是否满足后续量化研究的基本要求。

主要检查内容包括：

- 数据字段及数据类型
- 缺失数据
- 重复记录
- OHLC 价格关系
- 成交量及成交额异常
- 日期连续性及数据覆盖范围

验证通过后，数据进入格式转换阶段。

### 2.3 Qlib Converter — 数据格式转换

文件：`qlib_converter.py`

负责将项目内部的 Parquet 行情数据库转换为 Microsoft Qlib 所需的数据格式。

转换过程需要处理：

- 股票代码映射
- 交易日期标准化
- OHLCV 等行情字段映射
- 不同复权数据的转换
- Qlib 数据文件组织及输出

本阶段结束后，完成 Qlib 数据集的准备工作。

## 3. 自动化测试

项目包含以下测试文件：

| 测试文件 | 对应模块 |
|---|---|
| `test_collector.py` | Collector |
| `test_validator.py` | Validator |
| `test_qlib_converter.py` | Qlib Converter |

安装测试依赖：

```bash
python -m pip install pytest
```

运行单个模块测试：

```bash
python -m pytest test_collector.py -v
python -m pytest test_validator.py -v
python -m pytest test_qlib_converter.py -v
```

运行全部测试：

```bash
python -m pytest -v
```

## 4. 推荐执行顺序

1. 运行 Collector，采集行情数据。
2. 运行 Validator，检查数据质量。
3. 处理验证中发现的数据问题。
4. 运行 Qlib Converter，完成数据格式转换。
5. 检查转换结果，确认 Qlib 数据集结构完整。

注意：自动化测试与正式数据处理是两个不同的流程。测试用于验证代码功能，正式执行则用于处理实际行情数据。

## 5. 当前项目阶段

当前开发目标：完成 A 股历史行情数据的采集、质量验证和 Qlib 格式转换。

下一阶段再研究 Qlib 的数据加载、Alpha158 等因子库、模型训练、预测和策略回测。

**当前阶段的交付标准：能够将经过质量验证的 A 股历史行情数据库，稳定转换为 Qlib 可读取的数据集。**