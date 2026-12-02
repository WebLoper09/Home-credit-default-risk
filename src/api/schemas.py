
from typing import Any

from pydantic import BaseModel, Field, validator


class PredictionRequest(BaseModel):
    """Формат входящего запроса на прогнозирование."""

    features: dict[str, Any] = Field(
        ...,
        description="Словарь подготовленных признаков клиента"
    )

    @validator("features")
    def validate_features(cls, value):

        if not value:
            raise ValueError("Features cannot be empty")

        # CatBoost должен получать скалярные значения,
        # а не вложенные словари или списки.
        invalid_features = [
            name
            for name, feature_value in value.items()
            if not isinstance(
                feature_value,
                (str, int, float, bool)
            ) and feature_value is not None
        ]

        if invalid_features:
            raise ValueError(
                f"Invalid feature values: {invalid_features}"
            )

        return value


class PredictionResponse(BaseModel):
    """Формат ответа API."""

    default_probability: float = Field(
        ...,
        ge=0,
        le=1,
        description="Probability of credit default"
    )

    prediction: int = Field(
        ...,
        ge=0,
        le=1,
        description="Predicted class: 0 or 1"
    )

class BatchPredictionRequest(BaseModel):
    """Формат запроса для пакетного прогнозирования."""

    clients: list[PredictionRequest] = Field(
        ...,
        description="Список клиентов для прогнозирования"
    )

    @validator("clients")
    def validate_clients(cls, value):

        if not value:
            raise ValueError("Clients list cannot be empty")

        return value


class BatchPredictionResponse(BaseModel):
    """Формат ответа для пакетного прогнозирования."""

    predictions: list[PredictionResponse]