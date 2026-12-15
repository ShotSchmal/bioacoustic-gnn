---
name: ml-experiment-tracker
description: >
  Дисциплина ML-экспериментов для bioacoustic-gnn: формулировка проверяемой
  гипотезы до правок, обязательное логирование результатов каждого прогона в
  EXPERIMENTS.md (Macro F1, per-class F1 для 5 видов, params, CPU latency) и
  диагностика ошибок по confusion_matrix.png и train.log. Использовать перед
  изменением модели, гиперпараметров, аугментаций или пайплайна данных и после
  каждого обучения.
---

# ML Experiment Tracker

Строгий цикл итераций для достижения Target KPIs (`Macro F1 >= 0.90`, `< 100,000` params, `CPU latency < 500 ms`) без утечек данных и деградации редких классов.

## 1. Перед изменением (Hypothesis-First)

Перед любым изменением `src/model.py`, `src/graph_builder.py`, `src/data_pipeline.py` или `src/train.py`:
1. Проверь соответствие инвариантам в `AGENTS.md` (bandpass `250–8000 Hz` до RMS/нарезки, `MAX_CHUNKS_PER_REC = 8`, `mel_bin >= 2`, zero-leakage split по `rec_id`, `(max_count / count) ** 0.5`, `label_smoothing = 0.05`).
2. Сформулируй ровно **1 проверяемую гипотезу**: что меняем, почему это должно улучшить `Macro F1` или per-class F1, и какой бюджет параметров/latency сохраняется.
3. Не смешивай несколько несвязанных архитектурных правок в одной итерации.

## 2. После прогона (Обязательное логирование в `EXPERIMENTS.md`)

После получения `artifacts/metrics.json`, `artifacts/train.log` и `artifacts/confusion_matrix.png` добавь строку в таблицу `EXPERIMENTS.md`:

| Колонка | Требование к заполнению |
| :--- | :--- |
| `Version` | Уникальный ID итерации (например, `v0.2-kaggle-t4`) |
| `Date` | `YYYY-MM-DD` |
| `Hypothesis / Changes` | Кратко: гипотеза и точные изменения |
| `Params` | Число обучаемых параметров (`< 100,000`) |
| `CPU Latency (ms)` | Среднее / p95 время инференса на 1 чанк (`< 500 ms`) |
| `Macro F1` | Итоговый Macro F1 на hold-out test (`цель >= 0.90`) |
| `Per-Class F1 (5 species)` | F1 для всех 5 видов: `Strix`, `Nucifraga`, `Dryocopus`, `Parus`, `Phylloscopus` |
| `Status / Notes` | `passed` / `improved` / `regressed` / `overfit` + ключевой вывод |

## 3. Диагностика и следующий шаг

При падении метрик, стагнации или переобучении:
1. Изучи `artifacts/confusion_matrix.png` — определи пары классов с наибольшей путаницей и проверь просадку по редким видам (*Dryocopus martius*, *Strix nebulosa*).
2. Проверь `artifacts/train.log` / `history` в `metrics.json` — сравни динамику `train_loss` / `val_loss` и `val_f1` (признаки underfitting vs overfitting, раннее срабатывание lr scheduler или early stopping).
3. Предложи ровно **1 конкретный следующий шаг** и зафиксируй его как гипотезу для следующей строки в `EXPERIMENTS.md`.
