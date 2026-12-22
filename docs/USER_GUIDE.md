# Инструкция пользователя

Проект: https://github.com/d0ndar/pressure

## Установка

    git clone https://github.com/d0ndar/pressure
    cd pressure
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Запуск

    python -m src.train --config config.yaml      # обучение, один раз
    python -m src.evaluate --config config.yaml   # метрики на test
    python -m src.predict --config config.yaml    # прогноз на 24 часа

## Аргументы predict

- `--forecast-start "2024-01-01 00:00"` — дата старта (по умолчанию `max(dt)+1h`)
- `--horizon 24` — горизонт в часах
- `--output forecasts.csv` — путь к выходному CSV

## Выход

`forecasts.csv` с колонками `datetime,station_id,input_pressure,output_pressure`. 96 строк = 4 станции × 24 часа, без пропусков.

## Артефакты

`artifacts/input_pressure.txt`, `artifacts/output_pressure.txt`, `metadata.json`, `metrics.json`, `history.csv`.

---
