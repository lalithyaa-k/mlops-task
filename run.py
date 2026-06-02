import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def write_metrics(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def load_dataset(file_path):

    try:
        df = pd.read_csv(file_path)

        # Handle quoted single-column CSV format
        if len(df.columns) == 1:

            raw_df = pd.read_csv(
                file_path,
                header=None
            )

            split_df = raw_df[0].str.split(
                ",",
                expand=True
            )

            split_df.columns = (
                split_df.iloc[0]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            df = (
                split_df
                .iloc[1:]
                .reset_index(drop=True)
            )

        df.columns = (
            df.columns
            .astype(str)
            .str.strip()
            .str.lower()
        )

        return df

    except Exception:
        raise ValueError(
            "Invalid CSV format"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--log-file",
        required=True
    )

    args = parser.parse_args()

    logging.basicConfig(
        filename=args.log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    start_time = time.time()

    version = "v1"

    try:

        logging.info("Job started")

        # ==========================
        # CONFIG VALIDATION
        # ==========================

        if not Path(args.config).exists():
            raise FileNotFoundError(
                "Config file not found"
            )

        with open(args.config, "r") as f:
            config = yaml.safe_load(f)

        required_fields = [
            "seed",
            "window",
            "version"
        ]

        for field in required_fields:

            if field not in config:
                raise ValueError(
                    f"Missing config field: {field}"
                )

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)

        logging.info(
            f"Config loaded "
            f"(seed={seed}, "
            f"window={window}, "
            f"version={version})"
        )

        # ==========================
        # DATASET VALIDATION
        # ==========================

        if not Path(args.input).exists():
            raise FileNotFoundError(
                "Input file not found"
            )

        df = load_dataset(args.input)

        if df.empty:
            raise ValueError(
                "CSV file is empty"
            )

        if "close" not in df.columns:
            raise ValueError(
                "Missing required column: close"
            )

        df["close"] = pd.to_numeric(
            df["close"],
            errors="coerce"
        )

        if df["close"].isna().all():
            raise ValueError(
                "Close column contains invalid values"
            )

        logging.info(
            f"Rows loaded: {len(df)}"
        )

        # ==========================
        # ROLLING MEAN
        # ==========================

        logging.info(
            "Computing rolling mean"
        )

        df["rolling_mean"] = (
            df["close"]
            .rolling(window=window)
            .mean()
        )

        # ==========================
        # SIGNAL GENERATION
        # ==========================

        logging.info(
            "Generating signals"
        )

        valid_rows = (
            df["rolling_mean"]
            .notna()
        )

        df.loc[
            valid_rows,
            "signal"
        ] = (
            df.loc[
                valid_rows,
                "close"
            ]
            >
            df.loc[
                valid_rows,
                "rolling_mean"
            ]
        ).astype(int)

        signal_rate = round(
            float(
                df.loc[
                    valid_rows,
                    "signal"
                ].mean()
            ),
            4
        )

        latency_ms = int(
            (time.time() - start_time)
            * 1000
        )

        result = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        write_metrics(
            args.output,
            result
        )

        logging.info(
            f"Signal rate: {signal_rate}"
        )

        logging.info(
            f"Latency: {latency_ms} ms"
        )

        logging.info(
            "Job completed successfully"
        )

        print(
            json.dumps(
                result,
                indent=4
            )
        )

    except Exception as e:

        error_result = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }

        write_metrics(
            args.output,
            error_result
        )

        logging.error(
            str(e)
        )

        print(
            json.dumps(
                error_result,
                indent=4
            )
        )

        raise


if __name__ == "__main__":
    main()