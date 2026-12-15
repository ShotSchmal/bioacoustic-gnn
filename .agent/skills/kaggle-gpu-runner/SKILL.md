---
name: kaggle-gpu-runner
description: >
  Двухступенчатый протокол облачного обучения 25-видовой BioacousticGNN через
  Kaggle Notebooks CLI (.\.venv\Scripts\kaggle.exe): (1) pre-flight проверка API
  Xeno-canto, (2) CPU Dataset Builder -> приватный Kaggle Dataset (dataset.pt),
  (3) GPU T4 Trainer + Edge MCU Profiler, скачивание артефактов и логирование.
  Использовать при любом запуске сборки датасета или обучения на Kaggle.
---

# Kaggle Two-Stage Runner Protocol (25 Species)

Все CLI-команды выполняются строго из корня проекта через `.\.venv\Scripts\python.exe` и `.\.venv\Scripts\kaggle.exe`.

## 0. Pre-flight проверка Xeno-canto API (перед сборкой датасета)

```powershell
.\.venv\Scripts\python.exe scripts/check_taxonomy_api.py
```
Убедись, что все 25 видов имеют статус `PASS` (`>= 40` записей `q:A+q:B`, для редких `>= 25`). При `LOW` замени вид внутри того же рода в `src/taxonomy.py`.

## 1. Стадия A — CPU Dataset Builder (`dataset_pt` без траты GPU-квоты)

1. Собери CPU-скрипт:
   ```powershell
   .\.venv\Scripts\python.exe kaggle_runner/build_dataset_kernel.py --limit 60
   ```
2. Отправь CPU-kernel и дождись `COMPLETE`:
   ```powershell
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner/dataset_builder
   .\.venv\Scripts\kaggle.exe kernels status <KAGGLE_USERNAME>/bioacoustic-gnn-dataset-25sp
   ```
3. Выгрузи `dataset.pt` и манифесты в `kaggle_runner/dataset_publish/`:
   ```powershell
   .\.venv\Scripts\kaggle.exe kernels output <KAGGLE_USERNAME>/bioacoustic-gnn-dataset-25sp -p kaggle_runner/dataset_publish/
   ```
4. Опубликуй приватный Kaggle Dataset (первый раз `create`, при обновлении `version`):
   ```powershell
   .\.venv\Scripts\kaggle.exe datasets create -p kaggle_runner/dataset_publish
   .\.venv\Scripts\kaggle.exe datasets version -p kaggle_runner/dataset_publish -m "Update 25sp dataset.pt"
   ```

## 2. Стадия B — GPU T4 Trainer + MCU Edge Profiler

1. Убедись, что в `kaggle_runner/kernel-metadata.json` подключён `"kernel_sources": ["<KAGGLE_USERNAME>/bioacoustic-gnn-dataset-25sp"]` (либо `"dataset_sources"`).
2. Собери GPU-скрипт под нужную гипотезу (пример для `v1.0-25sp-baseline`):
   ```powershell
   .\.venv\Scripts\python.exe kaggle_runner/build_kernel.py --feature-mode base --genus-aux-weight 0.0
   ```
3. Отправь GPU-kernel и дождись `COMPLETE` / `ERROR`:
   ```powershell
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner
   .\.venv\Scripts\kaggle.exe kernels status <KAGGLE_USERNAME>/bioacoustic-gnn-train
   ```
4. Выгрузи артефакты (`best_model.pt`, `model_config.json`, `confusion_matrix.png`, `training_curves.png`, `metrics.json`, `edge_readiness_report.json`, `train.log`) в `artifacts/`:
   ```powershell
   .\.venv\Scripts\kaggle.exe kernels output <KAGGLE_USERNAME>/bioacoustic-gnn-train -p artifacts/
   ```
5. Зафиксируй результаты в `EXPERIMENTS.md` по скиллу `ml-experiment-tracker`.

## 3. Fallback при блокировке песочницы

Если встроенная песочница блокирует `.exe`, DLL или сеть — не зависай и сразу выдай пользователю точную однострочную команду для системного PowerShell.
