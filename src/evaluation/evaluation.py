from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    brier_score_loss
)
import logging

logger = logging.getLogger(__name__)

def evaluate_model(model, X_test, y_test):
    logger.info("Starting calculate metrics")
    predictions = model.predict(X_test)
    predictions_proba = model.predict_proba(X_test)

    metrics = {
        "roc_auc_score": roc_auc_score(y_test, predictions_proba[:, 1]),
        "precision": precision_score(y_test, predictions),
        "brier_score_loss": brier_score_loss(y_test, predictions_proba)
    }

    logger.info("End calculate metrics")
    
    return metrics