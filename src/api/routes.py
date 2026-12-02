
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from src.inference.predictor import predict as run_prediction
from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"]
)
def predict_client(
    payload: PredictionRequest,
    request: Request
):
    # Получаем загруженную модель из приложения
    model = getattr(request.app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    # Преобразуем признаки клиента в DataFrame
    features = pd.DataFrame([payload.features])

    # Проверяем соответствие признаков обученной модели
    expected_features = model.feature_names_

    if expected_features:
        missing_features = [
            name for name in expected_features
            if name not in features.columns
        ]

        unexpected_features = [
            name for name in features.columns
            if name not in expected_features
        ]

        if missing_features or unexpected_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Input features do not match model features",
                    "missing_features": missing_features,
                    "unexpected_features": unexpected_features
                }
            )

        # Приводим признаки к порядку, использованному при обучении
        features = features[expected_features]

    # Выполняем прогнозирование
    result = run_prediction(model, features)

    # Получаем результат для одного клиента
    result = result.iloc[0]

    return PredictionResponse(
        default_probability=float(result["default_probability"]),
        prediction=int(result["prediction"])
    )


@router.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    tags=["Predictions"]
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request
):
    # Получаем загруженную модель
    model = getattr(request.app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    # Извлекаем признаки всех клиентов
    clients_features = [
        client.features
        for client in payload.clients
    ]

    # Получаем названия признаков обученной модели
    expected_features = list(model.feature_names_)

    if expected_features:

        errors = []

        # Проверяем каждого клиента отдельно
        for index, client_features in enumerate(clients_features):

            missing_features = [
                name for name in expected_features
                if name not in client_features
            ]

            unexpected_features = [
                name for name in client_features
                if name not in expected_features
            ]

            if missing_features or unexpected_features:
                errors.append({
                    "client_index": index,
                    "missing_features": missing_features,
                    "unexpected_features": unexpected_features
                })

        if errors:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Input features do not match model features",
                    "errors": errors
                }
            )

        # Создаём DataFrame с правильным порядком колонок
        features = pd.DataFrame(
            clients_features,
            columns=expected_features
        )

    else:
        # Если модель не содержит имён признаков,
        # проверяем одинаковую структуру всех запросов
        expected_columns = list(clients_features[0].keys())

        for index, client_features in enumerate(clients_features):

            if set(client_features) != set(expected_columns):
                raise HTTPException(
                    status_code=422,
                    detail=f"Inconsistent features for client {index}"
                )

        features = pd.DataFrame(
            clients_features,
            columns=expected_columns
        )

    # Выполняем пакетное прогнозирование
    result = run_prediction(model, features)

    # Формируем список ответов
    predictions = [
        PredictionResponse(
            default_probability=float(row.default_probability),
            prediction=int(row.prediction)
        )
        for row in result.itertuples(index=False)
    ]

    return BatchPredictionResponse(
        predictions=predictions
    )
