from src.preprocessing.preprocessing import (split_data, create_features, prepare_lightgbm, prepare_catboost)
from src.models.train_model import train_model_lgbm
from src.evaluation.evaluation import evaluate_model
from src.models.train_model import train_model_catboost
import logging

import pandas as pd
from src.utils.config import load_config
from src.utils.logging_config import setup_logging
from src.models.save_model import save_models
from src.inference.model_loader import load_model

def main():
    config = load_config()
    setup_logging(config)

    logger = logging.getLogger(__name__)

    logger.info("Starting ML Pipeline")
     
    data_path = "data/processed/application_train.parquet"
    application_train = pd.read_parquet(data_path)
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(application_train, target = 'TARGET')
    X_train = create_features(X_train)
    X_val = create_features(X_val)
    X_test = create_features(X_test)

    X_train_lgbm, X_val_lgbm, X_test_lgbm = prepare_lightgbm(X_train, X_val, X_test)
    X_train_ctb, X_val_ctb, X_test_ctb, cat_cols  = prepare_catboost(X_train, X_val, X_test)


    lgbm = train_model_lgbm(X_train_lgbm, y_train)
    metrics_lgbm = evaluate_model(lgbm, X_val_lgbm, y_val)

    catboost = train_model_catboost(X_train_ctb, y_train, cat_cols, X_val_ctb, y_val)
    metrics_ctb = evaluate_model(catboost, X_val_ctb, y_val)
    
    save_models(catboost)
    
    loaded_model = load_model()
    
    predictions_original = catboost.predict(X_val_ctb)
    predictions_loaded = loaded_model.predict(X_val_ctb)
    
    assert (predictions_original == predictions_loaded).all()
    
    logger.info("ML Pipeline completed successfully")
    
    return metrics_lgbm, metrics_ctb


if __name__ == "__main__":
    metrics_lgbm, metrics_ctb = main()
    print("LightGBM metrics:", metrics_lgbm)
    print("\nCatBoost metrics:", metrics_ctb)