# MLOps Technical Assessment

## Overview

This project loads OHLCV data from a CSV file, computes a rolling mean on the close column, generates binary signals, and outputs metrics and logs.

## Requirements

- Python 3.9+
- pandas
- numpy
- PyYAML

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Local Run

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build

```bash
docker build -t mlops-task .
```

## Docker Run

```bash
docker run --rm mlops-task
```

## Signal Logic

signal = 1 if close > rolling_mean else 0

## Rolling Mean Handling

The first window-1 rows have insufficient observations for a rolling mean and are excluded from signal-rate computation.

## Example Output

```json
{
    "version": "v1",
    "rows_processed": 10000,
    "metric": "signal_rate",
    "value": 0.4991,
    "latency_ms": 154,
    "seed": 42,
    "status": "success"
}
```