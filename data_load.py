
from pathlib import Path

from src.data.loader import download_and_load_data
from src.features.add_tables import add_all_tables

import logging

logger = logging.getLogger(__name__)


def main():

    logger.info("Starting data preparation")

    # 1. Load raw data
    data = download_and_load_data()

    application_train = data.get("application_train")
    burea = data.get("bureau")
    burea_balance = data.get("bureau_balance")
    previous_application = data.get("previous_application")
    POS_CASH_balance = data.get("POS_CASH_balance")
    installments_payments = data.get("installments_payments")
    credit_card_balance = data.get("credit_card_balance")

    logger.info("Raw data loaded successfully")

    # 2. Feature Engineering / Table Aggregation
    application_train = add_all_tables(
        application=application_train,
        bureau=burea,
        bureau_balance=burea_balance,
        previous_application=previous_application,
        installments_payments=installments_payments,
        credit_card_balance=credit_card_balance,
        pos_cash_balance=POS_CASH_balance,
    )

    logger.info("All tables merged successfully")

    # 3. Save processed data
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    output_path = processed_dir / "application_train.parquet"

    application_train.to_parquet(
        output_path,
        index=False
    )

    logger.info("Processed data saved to %s", output_path)


if __name__ == "__main__":
    main()
