
import logging
from pathlib import Path


def setup_logging(config):

    logging_config = config["logging"]

    log_dir = Path(logging_config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    handlers = []

    # Console handler
    if logging_config["console"]:
        handlers.append(logging.StreamHandler())

    # File handler
    if logging_config["file"]:
        log_path = log_dir / logging_config["log_file"]

        handlers.append(
            logging.FileHandler(
                log_path,
                encoding="utf-8"
            )
        )

    logging.basicConfig(
        level=getattr(logging, logging_config["level"].upper()),
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True
    )
