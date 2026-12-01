from src.data.loader import download_and_load_data
from src.features.add_tables import add_all_tables
from src.preprocessing.preprocessing import (split_data, create_features, prepare_logistic_regression, prepare_lightgbm, prepare_catboost)
from src.models.train_model import train_model_lgbm
from src.evaluation.evaluation import evaluate_model
from src.models.train_model import train_model_catboost
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def main(): 
    data = download_and_load_data()


    application_train = data.get("application_train")
    burea = data.get("bureau")
    burea_balance = data.get("bureau_balance")
    previous_application = data.get("previous_application")
    POS_CASH_balance = data.get("POS_CASH_balance")
    installments_payments = data.get("installments_payments")
    credit_card_balance = data.get("credit_card_balance")

    application_train = add_all_tables(
        application= application_train,
        bureau=burea,
        bureau_balance=burea_balance,
        previous_application=previous_application,
        installments_payments=installments_payments,
        credit_card_balance=credit_card_balance,
        pos_cash_balance=POS_CASH_balance,
    )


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
    
    return metrics_lgbm, metrics_ctb


if __name__ == "__main__":
    metrics_lgbm, metrics_ctb = main()
    print("LightGBM metrics:", metrics_lgbm)
    print("\nCatBoost metrics:", metrics_ctb)