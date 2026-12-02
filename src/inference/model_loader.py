
from pathlib import Path

from catboost import CatBoostClassifier
from src.utils.config import load_config

config = load_config()

# model_loader.py находится в root/src/inference/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_model():

    models_dir = Path(config["artifacts"]["models_dir"])

    # Если путь относительный, привязываем его к корню проекта
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir

    catboost_path = (
        models_dir / "catboost_model.cbm"
    ).resolve()

    if not catboost_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {catboost_path}"
        )

    model = CatBoostClassifier()
    model.load_model(str(catboost_path))

    return model
