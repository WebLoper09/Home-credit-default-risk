import logging
from pathlib import Path

logger = logging.getLogger(__name__)
from src.utils.config import load_config
config = load_config()

def save_models(catboost):

    models_dir = Path(config["artifacts"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    catboost_path = models_dir / "catboost_model.cbm"

    catboost.save_model(str(catboost_path))

    logger.info("CatBoost model saved to %s", catboost_path)
    
    return catboost_path
# Инструкция по тому, как загружать скаченные модели 
# model = CatBoostClassifier()
# model.load_model("artifacts/models/catboost_model.cbm")