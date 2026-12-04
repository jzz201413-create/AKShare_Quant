# AKShare_Quant

**A-share Quantitative Data Infrastructure**

A modular quantitative data engineering framework for the Chinese A-share market, built on [AKShare](https://github.com/akfamily/akshare) and designed to support downstream quantitative research with [Microsoft Qlib](https://github.com/microsoft/qlib).

---

## 1. Overview

AKShare_Quant is a modular data infrastructure project designed to collect, validate, clean, organize, and transform historical A-share market data.

The project focuses on building a reliable and reusable data processing workflow for quantitative research. It separates individual data processing components from the overall pipeline, allowing each component to operate independently or as part of an integrated workflow.

The processed data can be exported into Qlib-compatible formats for further research, including factor analysis, machine learning, and quantitative strategy development.

### Core Workflow

```text
       AKShare
          |
          v
   Data Collection
          |
          v
   Data Validation
          |
          v
    Data Cleaning
          |
          v
   Data Organization
          |
     +----+----+
     |    |    |
    Raw  QFQ  HFQ
     |    |    |
     +----+----+
          |
          v
   Qlib Conversion
          |
          v
  Quantitative Research
```

---

## 2. Key Features

### 2.1 Market Data Collection

- Historical A-share daily market data collection.
- Configurable stock universe.
- Customizable historical date ranges.
- Data acquisition through AKShare interfaces.
- Local storage for collected datasets.

### 2.2 Data Validation

- Historical data completeness checks.
- Missing values and duplicate record detection.
- Price and return anomaly detection.
- Data integrity assessment.
- Automated validation reports.

### 2.3 Data Cleaning

- Data normalization and standardization.
- Abnormal record handling.
- Configurable cleaning procedures.
- Preparation of datasets for downstream processing.

### 2.4 Corporate Action Adjustment Layers

The framework maintains three separate data layers:

| Layer | Description |
|---|---|
| Raw | Unadjusted historical market data |
| QFQ | Forward-adjusted market data |
| HFQ | Backward-adjusted market data |

Keeping these layers separate allows different research tasks to use the appropriate price series without mixing adjustment conventions.

### 2.5 Qlib Data Conversion

- Conversion of standardized market data into Qlib-compatible formats.
- Generation of structured instrument data.
- Preparation of datasets for Qlib-based quantitative research.

---

## 3. System Architecture

The framework follows a modular architecture.

| Component | Responsibility |
|---|---|
| Collector | Market data acquisition |
| Validator | Data quality assessment |
| Cleaner | Data cleaning and normalization |
| Converter | Qlib format conversion |
| Universe | Stock universe management |
| Pipeline | Workflow orchestration |

Each component is designed to be independently executable.

The Pipeline module integrates these components into a unified workflow, while preserving the ability to execute individual operations without running the entire pipeline.

---

## 4. Data Organization

The local data storage system separates datasets according to their adjustment methods.

```text
data/
├── Raw/
│   └── Stock_Daily/
├── QFQ/
│   └── Stock_Daily/
└── HFQ/
    └── Stock_Daily/
```

Historical data is stored locally, with individual securities organized into separate files.

The framework uses structured data formats such as CSV and Parquet to support data processing and storage.

---

## 5. Installation

### Requirements

- Python 3.12
- AKShare
- pandas
- numpy
- pyarrow
- Microsoft Qlib (for Qlib integration)

### Setup

```bash
git clone https://github.com/jzz201413-create/AKShare_Quant.git

cd AKShare_Quant

pip install -r requirements.txt
```

---

## 6. Usage

The framework supports two execution modes.

### 6.1 Independent Component Execution

Individual components can be executed independently.

```bash
python scripts/collect.py
python scripts/validate.py
python scripts/clean.py
python scripts/convert_qlib.py
```

This mode is useful for debugging, selective data processing, and custom research workflows.

### 6.2 Integrated Pipeline Execution

The Pipeline module coordinates the complete data processing workflow.

```bash
python scripts/run_pipeline.py
```

The pipeline manages execution order, configuration parameters, and processing status.

---

## 7. Qlib Integration

AKShare_Quant provides a data preparation layer for Microsoft Qlib.

The conversion module transforms standardized historical market data into Qlib-compatible datasets.

The resulting data can be used in downstream Qlib workflows, including:

- Alpha factor research.
- Machine learning-based forecasting.
- Quantitative strategy development.
- Backtesting and performance evaluation.

AKShare_Quant focuses on data infrastructure rather than implementing the quantitative strategies themselves.

---

## 8. Project Structure

```text
AKShare_Quant/
├── config/
├── universe/
├── src/
│   └── akshare_quant/
│       ├── collector/
│       ├── validator/
│       ├── cleaner/
│       ├── converter/
│       ├── pipeline/
│       └── utils/
├── scripts/
├── data/
│   ├── Raw/
│   ├── QFQ/
│   └── HFQ/
├── reports/
├── tests/
├── docs/
├── README.md
└── requirements.txt
```

---

## 9. Development Roadmap

- [x] Historical A-share market data collection.
- [x] Modular data validation.
- [x] Raw, QFQ, and HFQ data organization.
- [x] Data quality reporting.
- [x] Qlib data conversion module.
- [ ] Improve pipeline reliability and error handling.
- [ ] Expand automated testing.
- [ ] Improve incremental data updates.
- [ ] Add more comprehensive documentation.

*Development status is subject to change as individual components evolve.*

---

## 10. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| AKShare | Financial market data acquisition |
| Pandas / NumPy | Data processing |
| Parquet / PyArrow | Data storage |
| Microsoft Qlib | Downstream quantitative research |
| Git / GitHub | Version control |

---

## License

MIT License.
