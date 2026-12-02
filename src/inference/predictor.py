import pandas as pd
from catboost import CatBoostClassifier


def predict(
    model: CatBoostClassifier,
    features: pd.DataFrame
) -> pd.DataFrame:

    if features.empty:
        raise ValueError("Input features are empty")

    # Получаем вероятность дефолта
    probabilities = model.predict_proba(features)[:, 1]

    # Получаем предсказанный класс
    predictions = model.predict(features).reshape(-1).astype(int)

    # Формируем результат
    results = pd.DataFrame({
        "default_probability": probabilities,
        "prediction": predictions
    }, index=features.index)

    return results
