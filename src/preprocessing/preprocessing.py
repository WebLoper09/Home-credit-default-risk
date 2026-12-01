
import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def split_data(df, target="TARGET", random_state=42):
    X = df.drop(columns=[target, "SK_ID_CURR"])
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ПРОВЕРИТЬ ПРИЗНАКИ НА УТЧЕКУ ДАННЫХ

def create_features(df):
    result = df.copy()
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    
    result["CREDIT_INCOME_RATIO"] = result["AMT_CREDIT"] / result["AMT_INCOME_TOTAL"]
    result["ANNUITY_INCOME_RATIO"] = result["AMT_ANNUITY"] / result["AMT_INCOME_TOTAL"]
    result["GOODS_CREDIT_RATIO"] = result["AMT_GOODS_PRICE"] / result["AMT_CREDIT"]
    result["CREDIT_ANNUITY_RATIO"] = result["AMT_CREDIT"] / result["AMT_ANNUITY"]
    result["INCOME_PER_ANNUITY"] = result["AMT_INCOME_TOTAL"] / result["AMT_ANNUITY"]
    result["INCOME_PER_FAMILY_MEMBER"] = result["AMT_INCOME_TOTAL"] / result["CNT_FAM_MEMBERS"]
    result["IS_EMPLOYED_UNKNOWN"] = (result["DAYS_EMPLOYED"] == 365243).astype(int)
    result["EMPLOYMENT_YEARS"] = (-result["DAYS_EMPLOYED"]/ 365.25)
    result["EMPLOYMENT_AGE_RATIO"] = (result["EMPLOYMENT_YEARS"] / result["AGE"])
    result["EXT_SOURCE_MEAN"] = result[ext_cols].mean(axis=1)
    result["EXT_SOURCE_MIN"] = result[ext_cols].min(axis=1)
    result["EXT_SOURCE_MAX"] = result[ext_cols].max(axis=1)
    result["EXT_SOURCE_STD"] = result[ext_cols].std(axis=1)

    return result


def prepare_logistic_regression(
    X_train,
    X_valid,
    X_test,
):
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_valid_processed = preprocessor.transform(X_valid)
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_valid_processed,
        X_test_processed
    )

def prepare_lightgbm(
    X_train,
    X_valid,
    X_test,
):
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Missing",
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_valid_processed = preprocessor.transform(X_valid)
    X_test_processed = preprocessor.transform(X_test)

    # Convert categorical columns to pandas category
    for column in categorical_features:
        categories = X_train_processed[column].astype("category").cat.categories

        X_train_processed[column] = X_train_processed[column].astype(
            pd.CategoricalDtype(categories=categories)
        )

        X_valid_processed[column] = X_valid_processed[column].astype(
            pd.CategoricalDtype(categories=categories)
        )

        X_test_processed[column] = X_test_processed[column].astype(
            pd.CategoricalDtype(categories=categories)
        )

    return (
        X_train_processed,
        X_valid_processed,
        X_test_processed
    )
    
    

def prepare_catboost(
    X_train,
    X_valid,
    X_test,
):
    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    X_train_processed = X_train.copy()
    X_valid_processed = X_valid.copy()
    X_test_processed = X_test.copy()

    for df in [
        X_train_processed,
        X_valid_processed,
        X_test_processed,
    ]:
        df[categorical_features] = (
            df[categorical_features]
            .fillna("Missing")
            .astype(str)
        )

    return (
        X_train_processed,
        X_valid_processed,
        X_test_processed,
        categorical_features
    )
