"""Dataset acquisition, loading, and schema validation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from src.config import (
    DATASET_URLS,
    EXPECTED_COL_COUNT,
    EXPECTED_COLUMNS,
    EXPECTED_ROW_COUNT,
    RAW_DATA_PATH,
    TARGET_COL,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate row count, column count, column names, and target column."""
    if df.shape[0] != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ROW_COUNT} rows, got {df.shape[0]}."
        )
    if df.shape[1] != EXPECTED_COL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COL_COUNT} columns, got {df.shape[1]}."
        )
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")


def download_dataset(
    destination: Path = RAW_DATA_PATH,
    urls: Iterable[str] = DATASET_URLS,
    timeout: int = 30,
) -> Path:
    """Download the IBM Telco Customer Churn CSV from public raw mirrors."""
    ensure_directories()
    errors: list[str] = []

    for url in urls:
        logger.info("Attempting dataset download from %s", url)
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            destination.write_bytes(response.content)
            df = pd.read_csv(destination)
            validate_raw_schema(df)
            logger.info(
                "Successfully downloaded and validated dataset (%d rows, %d cols) to %s",
                df.shape[0],
                df.shape[1],
                destination,
            )
            return destination
        except Exception as exc:  # noqa: BLE001
            logger.warning("Download/validation failed for %s: %s", url, exc)
            errors.append(f"{url}: {exc}")
            if destination.exists():
                destination.unlink()

    error_details = "\n".join(errors)
    raise RuntimeError(
        "All dataset download attempts failed. Please manually download the IBM Telco "
        f"Customer Churn CSV and place it at '{destination}'.\nDetails:\n{error_details}"
    )


def load_raw_data(path: Path = RAW_DATA_PATH, auto_download: bool = True) -> pd.DataFrame:
    """Load the raw Telco Customer Churn dataset, downloading it if missing."""
    ensure_directories()
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(
                f"Raw dataset not found at {path} and auto_download=False."
            )
        download_dataset(destination=path)

    df = pd.read_csv(path)
    validate_raw_schema(df)
    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df
