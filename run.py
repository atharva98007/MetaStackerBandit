import argparse
import io
import json
import logging
import os
import sys
import time
import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str):
    """Configures logging to write to a file."""
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def write_error_metrics(
    output_path: str, error_msg: str, version: str = "v1"
):
    """Fallback mechanism to write error json in case of script failure."""
    error_payload = {
        "version": version,
        "status": "error",
        "error_message": error_msg,
    }
    try:
        with open(output_path, "w") as f:
            json.dump(error_payload, f, indent=2)
    except Exception as e:
        print(
            f"Fatal: Could not write error metrics file: {e}", file=sys.stderr
        )


def main():
    start_time = time.time()

    # 1. Parse Arguments
    parser = argparse.ArgumentParser(
        description="MLOps Batch Job Trading Signals"
    )
    parser.add_argument(
        "--input", required=True, help="Path to input data.csv"
    )
    parser.add_argument(
        "--config", required=True, help="Path to config.yaml"
    )
    parser.add_argument(
        "--output", required=True, help="Path to output metrics.json"
    )
    parser.add_argument(
        "--log-file", required=True, help="Path to output run.log"
    )
    args = parser.parse_args()

    # Setup Logging immediately after arg parsing
    setup_logging(args.log_file)
    logging.info("Job execution started.")

    # Placeholders for global state in case of early failure
    config_version = "v1"
    config_seed = 42

    try:
        # 2. Load and Validate Config
        logging.info(f"Loading configuration from: {args.config}")
        if not os.path.exists(args.config):
            raise FileNotFoundError(
                f"Configuration file not found: {args.config}"
            )

        with open(args.config, "r") as f:
            try:
                config = yaml.safe_load(f)
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML format in config: {e}")

        if not config:
            raise ValueError("Configuration file is empty.")

        # Ensure required fields exist
        required_fields = ["seed", "window", "version"]
        for field in required_fields:
            if field not in config:
                raise KeyError(
                    f"Missing required configuration key: '{field}'"
                )

        config_version = str(config["version"])
        config_seed = int(config["seed"])
        window = int(config["window"])

        if window <= 0:
            raise ValueError(f"Config 'window' must be a positive integer.")

        # Set deterministic state
        np.random.seed(config_seed)
        logging.info(
            f"Config loaded successfully. Version: {config_version}, Window: {window}, Seed: {config_seed}"
        )

        # 3. Load and Validate Dataset
        logging.info(f"Loading dataset from: {args.input}")
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"Dataset file not found: {args.input}")

        if os.path.getsize(args.input) == 0:
            raise ValueError("The dataset file is empty.")

        try:
            # FIX: Check if entire rows are wrapped in literal double-quotes
            with open(args.input, "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()

            if (
                first_line.startswith('"')
                and first_line.endswith('"')
                and first_line.count('"') == 2
            ):
                logging.info(
                    "Detected fully quote-enclosed CSV rows. Cleaning quotes..."
                )
                with open(
                    args.input, "r", encoding="utf-8", errors="ignore"
                ) as f:
                    lines = [
                        line.strip().strip('"') for line in f if line.strip()
                    ]
                df = pd.read_csv(io.StringIO("\n".join(lines)))
            else:
                df = pd.read_csv(args.input)

            # Standardize headers (removes tracking spaces, lowercases everything)
            df.columns = df.columns.str.strip().str.lower()
        except Exception as e:
            raise ValueError(f"Failed to parse CSV dataset: {e}")

        logging.info(f"Dataset loaded with {len(df)} initial rows.")

        if "close" not in df.columns:
            raise KeyError(
                f"Missing required column 'close' in input dataset. Found columns: {list(df.columns)}"
            )

        # 4. Processing Steps
        logging.info("Computing rolling mean...")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()

        logging.info("Generating binary signals...")
        # Filter out NaN values from the initial window rows (e.g. window-1 rows dropped)
        processed_df = df.dropna(subset=["rolling_mean"]).copy()

        if processed_df.empty:
            raise ValueError(
                f"Dataset size is smaller than the window size ({window}). Processing aborted."
            )

        # Vectorized signal computation
        processed_df["signal"] = (
            processed_df["close"] > processed_df["rolling_mean"]
        ).astype(int)

        # 5. Metrics Extraction
        rows_processed = len(processed_df)
        signal_rate = float(processed_df["signal"].mean())

        # Measure elapsed time before building final output payload
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": config_version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config_seed,
            "status": "success",
        }

        # Save Metrics File
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)

        # Mandated Docker behavior: Print final JSON payload to stdout
        print(json.dumps(metrics, indent=2))

        logging.info(
            f"Job completed successfully. Rows processed: {rows_processed}, Signal Rate: {metrics['value']}"
        )
        sys.exit(0)

    except Exception as e:
        error_msg = str(e)
        logging.error(f"Execution failed: {error_msg}", exc_info=True)

        # Write error metrics block matching prompt expectations
        write_error_metrics(
            args.output, error_msg=error_msg, version=config_version
        )

        # Print failure response to stdout
        err_payload = {
            "version": config_version,
            "status": "error",
            "error_message": error_msg,
        }
        print(json.dumps(err_payload, indent=2))

        sys.exit(1)


if __name__ == "__main__":
    main()