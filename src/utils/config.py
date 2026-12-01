import yaml
from pathlib import Path


def load_config():

    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config