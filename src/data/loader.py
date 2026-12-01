
from pathlib import Path

import kagglehub
import pandas as pd


DATASET_HANDLE = "megancrenshaw/home-credit-default-risk"

RAW_TABLES = [
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",
    "sample_submission",
    "HomeCredit_columns_description"
]


def download_dataset(dataset_handle: str = DATASET_HANDLE) -> Path:
    """
    Downloads the Home Credit dataset using KaggleHub.

    Returns:
        Path to the downloaded dataset directory.
    """
    dataset_path = kagglehub.dataset_download(dataset_handle)

    return Path(dataset_path)


def load_raw_data(
    dataset_dir: str | Path,
    tables: list[str] | None = None,
    encoding: str = "latin1",
) -> dict[str, pd.DataFrame]:
    """
    Loads raw CSV files from the dataset directory.

    Args:
        dataset_dir: Directory containing CSV files.
        tables: Names of tables to load. If None, loads RAW_TABLES.
        encoding: CSV encoding.

    Returns:
        Dictionary with table names as keys and DataFrames as values.
    """
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {dataset_dir}"
        )

    if tables is None:
        tables = RAW_TABLES

    available_files = {
        file.name: file
        for file in dataset_dir.rglob("*.csv")
    }

    missing_files = [
        f"{table}.csv"
        for table in tables
        if f"{table}.csv" not in available_files
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing required CSV files: {missing_files}"
        )

    data = {}

    for table in tables:
        file_path = available_files[f"{table}.csv"]

        data[table] = pd.read_csv(
            file_path,
            encoding=encoding,
        )

    return data


def download_and_load_data() -> dict[str, pd.DataFrame]:
    """
    Downloads the dataset and loads all required tables.
    """
    dataset_dir = download_dataset()

    return load_raw_data(dataset_dir)
