
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import pandas as pd
import logging


logger = logging.getLogger(__name__)


# ============================================================
# PATHS
# ============================================================

# loader.py находится в root/src/data/
# Поднимаемся на два уровня вверх до корня проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "archive(5).zip"


# ============================================================
# RAW TABLES
# ============================================================
RAW_TABLES = [
    "application_train",
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",
]


# ============================================================
# DATA LOADING
# ============================================================

def load_raw_data(
    archive_path: str | Path = ARCHIVE_PATH,
    tables: list[str] | None = None,
    encoding: str = "latin1",
) -> dict[str, pd.DataFrame]:

    archive_path = Path(archive_path)

    # Относительные пути интерпретируем относительно корня проекта
    if not archive_path.is_absolute():
        archive_path = PROJECT_ROOT / archive_path

    archive_path = archive_path.resolve()

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}"
        )

    if not archive_path.is_file():
        raise ValueError(
            f"Archive path is not a file: {archive_path}"
        )

    if tables is None:
        tables = RAW_TABLES

    logger.info(
        "Starting loading raw data from %s",
        archive_path
    )

    try:
        with ZipFile(archive_path, "r") as archive:

            # Собираем CSV-файлы из архива по названиям таблиц
            available_files = {}

            for file_name in archive.namelist():

                if file_name.lower().endswith(".csv"):

                    table_name = Path(file_name).stem

                    available_files.setdefault(
                        table_name, []
                    ).append(file_name)

            # Проверяем наличие необходимых таблиц
            missing_files = [
                table
                for table in tables
                if table not in available_files
            ]

            if missing_files:
                raise FileNotFoundError(
                    f"Missing required CSV files in archive: "
                    f"{missing_files}"
                )

            # Загружаем таблицы
            data = {}

            for table in tables:

                matching_files = available_files[table]

                # Проверяем дубликаты нужных таблиц
                if len(matching_files) > 1:
                    raise ValueError(
                        f"Multiple CSV files found for table "
                        f"'{table}': {matching_files}"
                    )

                file_path = matching_files[0]

                logger.info("Loading table: %s", table)

                with archive.open(file_path) as file:
                    data[table] = pd.read_csv(
                        file,
                        encoding=encoding
                    )

                logger.info(
                    "Table %s loaded successfully. Shape: %s",
                    table,
                    data[table].shape
                )

            logger.info("All raw tables loaded successfully")

            return data

    except BadZipFile as error:
        raise ValueError(
            f"Invalid ZIP archive: {archive_path}"
        ) from error


# ============================================================
# MAIN LOADING FUNCTION
# ============================================================

def download_and_load_data() -> dict[str, pd.DataFrame]:

    logger.info("Starting data loading")

    data = load_raw_data()

    logger.info("Data loading completed successfully")

    return data
