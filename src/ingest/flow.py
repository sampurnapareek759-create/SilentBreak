"""Prefect workflow for daily batch ingestion.

Defines the daily_ingest flow and CLI to orchestrate batch discovery,
pre-load data profiling, resilient loading with retries, logging,
and multi-layer anomaly detection (schema, drift, ML).
"""

import argparse
import pandas as pd
from prefect import flow, get_run_logger, task

from src.config import active_batch_dir
from src.detect.run import detect
from src.ingest.load import load_batch, next_unloaded_date
from src.profile.profiler import profile_batch


@task(name="find_next_date")
def find_next_date_task() -> str | None:
    """Find the earliest batch date not yet loaded into DuckDB.

    Returns:
        Date string ('YYYY-MM-DD') or None if all batches are loaded.
    """
    return next_unloaded_date()


@task(name="profile")
def profile_task(batch_date: str) -> dict:
    """Read and profile a daily batch Parquet file before database insertion.

    Runs before the load task so structural profile metrics are captured even
    if the batch is subsequently rejected by the loader.

    Args:
        batch_date: Target batch date string.

    Returns:
        Computed profile metrics dictionary.
    """
    batch_file = active_batch_dir() / f"{batch_date}.parquet"
    df = pd.read_parquet(batch_file)
    return profile_batch(df, batch_date)


@task(name="load", retries=2, retry_delay_seconds=1)
def load_task(batch_date: str) -> int:
    """Load a single daily batch Parquet file into the DuckDB database.

    Args:
        batch_date: Date string ('YYYY-MM-DD') to load.

    Returns:
        Number of rows loaded.
    """
    return load_batch(batch_date)


@task(name="report")
def report_task(batch_date: str, rows_loaded: int) -> None:
    """Log the outcome of the batch load.

    Args:
        batch_date: Loaded batch date string.
        rows_loaded: Number of rows successfully inserted.
    """
    logger = get_run_logger()
    if rows_loaded == 0:
        logger.warning(
            f"Batch {batch_date} was rejected or empty (0 rows loaded)."
        )
    else:
        logger.info(
            f"Successfully loaded batch {batch_date}: {rows_loaded} rows."
        )


@task(name="detect")
def detect_task(batch_date: str) -> dict | None:
    """Run multi-layer anomaly detection and generate incident report for batch.

    Args:
        batch_date: Ingested batch date string.

    Returns:
        Synthesized incident dictionary or None.
    """
    logger = get_run_logger()
    incident = detect(batch_date)
    if incident and incident["finding_count"] > 0:
        logger.warning(
            f"Incident flagged for {batch_date} [{incident['severity'].upper()}]: {incident['summary']}"
        )
    return incident


@flow(name="daily_ingest")
def daily_ingest() -> str | None:
    """Orchestrate loading the next available daily batch into DuckDB and running detection.

    Returns:
        The date string loaded, or None if no batches remain.
    """
    logger = get_run_logger()
    batch_date = find_next_date_task()

    if batch_date is None:
        logger.info("All batches loaded")
        return None

    # 1. Profile runs BEFORE load, capturing metrics even for rejected batches
    profile_task(batch_date)

    # 2. Resilient load into DuckDB
    rows_loaded = load_task(batch_date)
    report_task(batch_date, rows_loaded)

    # 3. Anomaly detection (Schema, Drift, ML) and incident synthesis
    detect_task(batch_date)

    return batch_date


def run_pipeline(days: int = 1) -> None:
    """Run daily_ingest for a specified number of days sequentially.

    Args:
        days: Number of days to simulate/ingest.
    """
    for day_idx in range(1, days + 1):
        loaded_date = daily_ingest()
        if loaded_date is None:
            break


def main() -> None:
    """Parse command line arguments and execute the flow runner."""
    parser = argparse.ArgumentParser(
        description="Run daily batch ingestion pipeline using Prefect."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Number of days (batches) to ingest in sequence (default: 1)",
    )
    args = parser.parse_args()
    run_pipeline(days=args.days)


if __name__ == "__main__":
    main()
