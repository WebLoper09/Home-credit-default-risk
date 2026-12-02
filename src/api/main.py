
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from src.inference.model_loader import load_model

from src.api.routes import router

# Загружаем модель при запуске приложения
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading CatBoost model...")

    app.state.model = load_model()

    print("CatBoost model loaded successfully!")

    yield

    # Освобождаем ссылку на модель при остановке
    app.state.model = None

    print("Application shutdown")


# Создаём FastAPI приложение
app = FastAPI(
    title="Home Credit Default Risk API",
    description="API for predicting credit default risk",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)


# Проверяем работоспособность API
@app.get("/health")
def health_check(request: Request):

    model_loaded = request.app.state.model is not None

    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded
    }
