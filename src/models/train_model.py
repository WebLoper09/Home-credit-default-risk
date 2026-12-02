from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from src.utils.config import load_config
import logging

logger = logging.getLogger(__name__)

config = load_config()

def train_model_lgbm(X_train, y_train):
    logger.info("Starting train lgbm")
    lgbm = LGBMClassifier(
        **config['lightgbm']
    )
    
    lgbm.fit(X_train, y_train)

    logger.info("End train lgbm")
    
    return lgbm

def train_model_catboost(X_train, y_train, cat_cols, X_val, y_val):
    
    logger.info("Starting train catboost")
    
    catboost_params = config["catboost"].copy()
    early_stopping_rounds = catboost_params.pop("early_stopping_rounds")
    
    catboost = CatBoostClassifier(
    **catboost_params
    )
    catboost.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_val, y_val), early_stopping_rounds=early_stopping_rounds)
    logger.info("End train catboost")
    return catboost