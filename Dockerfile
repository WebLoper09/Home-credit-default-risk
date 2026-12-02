
# Базовый образ Python
FROM python:3.12-slim

# Настройки Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Рабочая директория внутри контейнера
WORKDIR /app

# Устанавливаем системную библиотеку для CatBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Копируем зависимости
COPY requirements-api.txt .

# Устанавливаем Python-зависимости
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-api.txt

# Копируем проект
COPY . .

# Порт FastAPI
EXPOSE 8000

# Запускаем приложение
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
