# Руководство по развёртыванию

Проект: https://github.com/d0ndar/pressure

## Требования

Python 3.9+, 8 ГБ ОЗУ, CPU (GPU не нужен).

## Развёртывание

    git clone https://github.com/d0ndar/pressure
    cd pressure
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Положить CSV в `data/`.

## Первичный запуск

    python -m src.train --config config.yaml      # ≤ 10 мин на CPU
    python -m src.evaluate --config config.yaml
    python -m src.predict --config config.yaml

Ожидаемо: MAE ≤ 0.5, MAPE ≤ 5% на test; `forecasts.csv` — 96 строк; инференс ≤ 2 с.

## Эксплуатация

- Прогноз: `python -m src.predict --config config.yaml` (старт по умолчанию — следующий час после последней даты в `history.csv`).
- Обновление данных: добавить CSV в `data/` и перезапустить `train.py`.
- Автопереобучения нет — запуск ручной, по мере поступления данных.

## Проверка приёмки

1. `pip install -r requirements.txt` — без ошибок.
2. `train.py` — создал артефакты в `artifacts/`.
3. `evaluate.py` — MAE ≤ 0.5, MAPE ≤ 5% (hourly и real 2h).
4. `predict.py` — `forecasts.csv` 96 строк, ≤ 2 с.

## Troubleshooting

- `FileNotFoundError: Не найдено CSV` — поправить `raw_stations_glob` в `config.yaml`.
- `[skip] <station>: нет истории до <start>` — сдвинуть `--forecast-start` вправо.
- `key ... not in categories` — новая станция в `history.csv`, перезапустить `train.py`.