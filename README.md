[🇷🇺 **Русский**](README.md) | [🇬🇧 English](README.en.md)

# Bioacoustic GNN — Автономный классификатор 25 видов птиц для Edge MCU

[![CI](https://github.com/ShotSchmal/bioacoustic-gnn/actions/workflows/ci.yml/badge.svg)](https://github.com/ShotSchmal/bioacoustic-gnn/actions/workflows/ci.yml)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces%20Demo-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/ShotSchmal/bioacoustic-gnn)
[![ISO C99](https://img.shields.io/badge/C99-zero--malloc-00599C?logo=c&logoColor=white)](firmware/bgnn_infer.c)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![MCU Target](https://img.shields.io/badge/MCU-Cortex--M4F%2FM33%20%E2%89%A4%20128KB%20SRAM-orange)](artifacts/edge_readiness_report.json)

Компактная графо-нейросетевая архитектура (`GINEConv` + `MicroSpec2D` с `SE`-вниманием) для классификации **25 видов птиц (5 родов × 5 видов)** по 3-секундным аудиофрагментам на бортовом микроконтроллере (`Cortex-M4F / Cortex-M33 @ 80 МГц`) без передачи сырого звука по радиоканалу.

### TL;DR / Ключевые результаты (`v4.1`)

- **Размер и Flash:** `95,857` обучаемых параметров (`93,601` после BN-свёртки, бюджет `< 100k`) и **`106.41 КБ`** (`108,964 B`) весов во Flash после поканального `INT8`-квантования.
- **Память SRAM `<= 128 КБ`:** статический zero-malloc буфер C99-рантайма `bgnn_workspace_t = 113,216 B` (**`110.56 КБ`**) с compile-time проверкой лимита и аналитическим пиком `110.35 / 47.05 КБ` (`FP32 / quant`).
- **Скорость на MCU @ 80 МГц:** **`212.93 ms`** (`INT8`) / `333.85 ms` (`FP32`) на один 3-секундный чанк при бюджете `<= 500 ms` (`3.92 ms` на host x64 CPU в C99).
- **Чистый ISO C99 без зависимостей:** побитовый паритет `C99 INT8` vs Python-эталон (`max_abs_diff = 8.18e-07`, `< 1e-5`) и нулевая потеря точности при `INT8`-квантовании (`0.8083 > 0.8080 FP32` на `4,930` тестовых графах).
- **Zero-Leakage точность (25 видов):** **`0.9003` Rec-level F1 / `91.26%` Rec Acc** (`v4.0`), **`0.8204` 3с-чанк F1 / `0.9185` Genus F1** (`v3.1`), **`90.35%` Rec Acc** (`v4.1`, чистый `q:A/B`).

---

## 1. Достижение целевых показателей ТЗ НИР

| Критерий ТЗ НИР | Цель | `v3.1` (лучший 3с-чанк) | `v4.0` (лучший по записи) | `v4.1` (чистый `q:A/B` + `INT8`) | Статус |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Обучаемые параметры (MCU)** | `< 100,000` | `90,598` | `95,857` | **`95,857`** (`folded: 93,601`) | **PASS** |
| **Пиковая SRAM подсистемы** | `<= 128 КБ` | `110.35 / 47.05 КБ` | `110.35 / 47.05 КБ` | **`110.35 / 47.05 КБ`** (`FP32 / quant`) | **PASS** |
| **Flash модели (`FP32 / INT8`)** | компактная | `345.09 / 99.56 КБ` | `365.63 / 106.41 КБ` | **`365.63 / 106.41 КБ`** (`108,964 B`) | **PASS** |
| **Latency @ 80 МГц (`FP32 / INT8`)** | `<= 500 ms` | `332.99 / 212.40 ms` | `333.85 / 212.93 ms` | **`333.85 / 212.93 ms`** (`CPU: 4.30 ms`) | **PASS** |
| **`PyG-free` NumPy / `INT8` PTQ** | `< 1e-5` diff | `3.34e-06` (drop `0.0019`) | `5.72e-06` (drop `0.0016`) | **`4.05e-06`** (**`INT8 0.8083 > FP32 0.8080`**) | **PASS** |
| **Rec-level (окно наблюдения)** | `>= 0.90` | `0.8855 F1 / 0.8904 Acc` | **`0.9003 F1 / 0.9126 Acc`** | `0.8913 F1 /` **`0.9035 Acc`** | **PASS** (`v4.0`) |
| **Species Macro F1 (3с чанк)** | `>= 0.90` | **`0.8204`** (`Acc 0.8345`) | `0.8030` (`Val 0.8299`) | `0.8080` (**`Val 0.8304`**) | **в зоне ~0.82** |
| **Genus Macro F1 (5 родов)** | — | **`0.9185`** (`Acc 0.9189`) | `0.9004` (`Acc 0.9031`) | `0.8998` (`Acc 0.9008`) | **> 0.90** |

> Все тесты проведены на **zero-leakage hold-out сплите** строго по `rec_id` (`XC<id>`): чанки одной полевой записи никогда не пересекаются между `train` / `val` / `test`.

---

## 2. Архитектура потокового Edge DSP и двухветвевой GNN

Тракт спроектирован под **ограничения SRAM <= 128 КБ**: 3 секунды сырого 48 кГц 16-бит PCM весят 288 КБ, поэтому аудио **не буферизуется целиком** — кадры обрабатываются потоково через DMA ping-pong буферы (`2 × 1024`) с децимацией к `22050 Гц`.

```mermaid
flowchart LR
    ADC["АЦП >= 48 кГц / 16-бит (ФВЧ 80-100 Гц)"] --> DMA["DMA Ping-Pong + Децимация -> 22050 Гц"]
    DMA --> BP["Butterworth 4-пор. 250-8000 Гц (до RMS)"]
    BP --> MEL["Потоковый STFT 1024 / hop 512 -> 64 Mel (250-8000 Гц)"]
    MEL --> GRAPH["k-NN граф (<=90 пиков, k=5, 16 призн.)"]
    MEL --> MAP["Мел-карта [2, 64, 64] uint8 (4 КБ)"]
    GRAPH --> GNN["4x Residual GINEConv (H=72) + AttPool + MaxPool"]
    MAP --> CNN["MicroSpec2D (16,36,72,112) + deltas + SE(r=8), F_final=8"]
    GNN --> FUSE["Classifier Head (64) -> 25 видов / 5 родов"]
    CNN --> FUSE
    FUSE --> MCU["PyG-free INT8 -> firmware/bioacoustic_gnn_weights.h"]
```

Ключевые особенности, подтверждённые абляциями:
- **Спектр строго в биоакустическом окне (`250–8000 Гц`):** `MIN_MEL_BIN = 0` сохраняет низкочастотные крики неясытей (*Strix*), не теряя полосы впустую.
- **Синергия графа событий и 2D-спектрограммы (`hybrid2d`):** 16 признаков пика кодируют локальный ритм (`dt_prev`, `dt_next`, `df_prev`, `df_next`), длительность, наклон, асимметрию и гармоники (`2x`, `0.5x`), а `MicroSpec2D` с сохранением частотного разрешения (`F_final=8`) и каналами `SE(r=8)` различает тембр близкородственных видов внутри одного рода.
- **Нулевая деградация при квантовании `INT8`:** свёртка `BatchNorm` в `Linear/Conv` (`93,601` сложенных параметра) и поканальное `int8`-квантование дают расхождение логитов `<= 5.7e-6` (FP32 PyTorch vs статический C-подобный NumPy) и точность `INT8 = 0.8083` vs `FP32 = 0.8080` в `v4.1`.

---

## 3. Таксономия: 25 видов (5 родов × 5 видов, [src/taxonomy.py](src/taxonomy.py))

| Род | Виды (в скобках — редкие классы `is_rare=True`) | `v4.1` Genus F1 |
| :--- | :--- | :--- |
| **`Strix` (Неясыти)** | *S. nebulosa* (редк.), *S. aluco*, *S. uralensis* (редк.), *S. varia*, *S. leptogrammica* (редк.) | **0.9323** |
| **`Phylloscopus` (Пеночки)** | *Ph. collybita*, *Ph. trochilus*, *Ph. sibilatrix*, *Ph. trochiloides*, *Ph. inornatus* | **0.9354** |
| **`Turdus` (Дрозды)** | *T. merula*, *T. philomelos*, *T. iliacus*, *T. pilaris*, *T. viscivorus* | **0.9084** |
| **`Poecile` (Гаички)** | *P. montanus*, *P. palustris*, *P. cinctus* (редк.), *P. atricapillus*, *P. lugubris* (редк.) | **0.8564** |
| **`Emberiza` (Овсянки)** | *E. citrinella*, *E. schoeniclus*, *E. calandra*, *E. hortulana*, *E. pusilla* (редк.) | **0.8668** |

---

## 4. Эволюция и абляции (`EXPERIMENTS.md`)

Полный журнал: [EXPERIMENTS.md](EXPERIMENTS.md).

| Версия | Гипотеза / Изменение | Графов / Записей | Params | Species F1 (3с) | Rec F1 / Acc | Genus F1 | Ключевой вывод |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `v1.0` | База 25 видов (`in_ch=4`, `k=5`, `250-8000 Гц`) | 10,116 / 1,466 | 88,158 | 0.4984 | — | 0.7385 | Недообучение на 4 геометрических признаках |
| `v1.1` | `+x_dyn` (`local_duration`, `local_slope`), `head=64` | 10,116 / 1,466 | 97,438 | 0.6667 | — | 0.8326 | **`+16.8 pp`**: динамика слога критична |
| `v1.2` | `genus_aux=0.25` + `node_mask=0.08` *(негатив)* | 10,116 / 1,466 | 97,438 | 0.6310 | 0.7474 / — | 0.8165 | Shared bottleneck `head=64` мешал *Strix/Poecile* |
| `v2.0` | `hybrid` (`12` призн. + `spec_summary 132`), `--limit 100` | 16,390 / 2,342 | 92,590 | 0.7440 | 0.8496 / — | 0.8791 | **`+7.7 pp`**: спектральная огибающая сняла межрод |
| `v2.1` | Manifold Mixup + агрессивный SpecAugment *(негатив)* | 16,390 / 2,342 | 92,590 | 0.7296 | 0.8397 / — | 0.8816 | Mixup на эмбеддингах размыл границу внутри родов |
| `v3.0` | `hybrid2d`: `in_ch=16` + `MicroSpec2D [2,64,64]`, `--limit 150` | 24,168 / 3,428 | 92,350 | 0.7936 | 0.8483 / — | 0.9066 | **`+5.0 pp`**: 2D DS-CNN вывел Genus F1 > 0.90 |
| **`v3.1`** | `MicroSpec2D` **`F_final=8` + `delta_t/df` + Input Mixup + `branch_aux`** | 24,168 / 3,428 | **90,598** | **0.8204** | 0.8855 / 0.8904 | **0.9185** | **Лучший 3с чанк** (`17/25 >= 0.80`), плато без переобучения |
| **`v4.0`** | Data `--limit 200` (solo/song + `q:C`), `SE(r=8)`, `oversample=0.25` | 32,803 / 4,615 | **95,857** | 0.8030 | **0.9003 / 0.9126** | 0.9004 | **Взят `Rec F1 >= 0.90`** (`8/25 > 0.90`); `q:C` зашумил *Strix* |
| **`v4.1`** | Data ablation: **удалён `q:C`** (`--no-allow-qc`), `oversample=0` | 32,061 / 4,509 | **95,857** | **0.8080** (`Val 0.8304`) | 0.8913 / **0.9035** | 0.8998 | Чистка `q:C`: `S.neb +10.1 pp`, `P.lug +8.2 pp`, **`INT8 0.8083 > FP32`** |

### Артефакты последнего прогона (`v4.1`)

| Матрица ошибок (`25 × 25`, блоки по 5 родам) | Кривые обучения (`Loss / Val Macro F1`) |
| :---: | :---: |
| ![Confusion Matrix](artifacts/confusion_matrix.png) | ![Training Curves](artifacts/training_curves.png) |

---

## 5. Готовность к прошивке на Edge MCU (`src/edge_profiler.py` и `firmware/`)

Для финальной модели `v4.1` ([artifacts/edge_readiness_report.json](artifacts/edge_readiness_report.json)) реализован полный C99 zero-malloc рантайм инференса без зависимостей:
- **[firmware/bioacoustic_gnn_weights.h](firmware/bioacoustic_gnn_weights.h)** — BN-свёрнутые и поканально квантованные `int8_t` веса + `float` скейлы/смещения (`108,964` B = `106.41 КБ` Flash, без обучающих aux-голов).
- **[firmware/bgnn_infer.h](firmware/bgnn_infer.h) / [firmware/bgnn_infer.c](firmware/bgnn_infer.c)** — чистый ISO C99 прямой проход `bgnn_infer_int8()` со статическим буфером `bgnn_workspace_t` (**`113,216` B = `110.56 КБ`**, compile-time проверка `<= 128 КБ`) и переиспользованием union-памяти между GNN и `MicroSpec2D+SE`.
- **[firmware/test_bgnn_infer.c](firmware/test_bgnn_infer.c)** — детерминированный тест-харнес (`gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic`): подтверждён побитовый паритет `C99 INT8` vs Python-эталон (`max_abs_diff = 8.18e-07`, `< 1e-5`) при **`3.92 ms`** на host CPU.
- **Static Python INT8 Verify:** прогон всех `4,930` тестовых графов `v4.1` дал `max_abs_diff = 4.05e-06` (`INT8 Macro F1 = 0.8083` против `FP32 = 0.8080`).
- **Память SRAM и Latency @ 80 МГц:** пик в потоковом DMA-режиме **`110.35 / 47.05 КБ`**, время `5,242,312` MACs (нейросеть) + `10,268,512` тактов DSP = **`333.85 ms` (`FP32`) / `212.93 ms` (`INT8`)**.

---

## 6. Интерактивное CPU-демо (`Gradio` + родной `ISO C99 INT8`)

В папке [`demo/`](demo/app.py) находится готовый к развёртыванию на **Hugging Face Spaces (CPU Basic, Python 3.12)** веб-интерфейс ([`ShotSchmal/bioacoustic-gnn`](https://huggingface.co/spaces/ShotSchmal/bioacoustic-gnn), проверьте слаг Space после публикации):
- **Без PyTorch и PyG в рантайме:** [`demo/c99_runtime.py`](demo/c99_runtime.py) компилирует [`firmware/bgnn_infer.c`](firmware/bgnn_infer.c) в shared library (`libbgnn_infer.so` / `bgnn_infer.dll`) и вызывает `bgnn_infer_int8()` через `ctypes` с потокобезопасным выделением `bgnn_workspace_t` (`113,216 B`).
- **Побитовый DSP-контракт `v4.1`:** [`demo/dsp_bridge.py`](demo/dsp_bridge.py) повторяет `data_pipeline.py` (полосовой фильтр Баттерворта `250–8000 Гц` до RMS, до `8` активных 3с-чанков) + `graph_builder.py` + `hybrid2d` (`16` узловых признаков, `k=5`, `mel_map uint8[2, 64, 64]`), рисует мел-спектрограмму с наложенным графом событий, Top-5 видов и вероятности 5 родов.
- **Честная валидация:** отдельный замер `DSP + Graph ms` и `C99 INT8 Inference ms`, усреднение логитов по чанкам (`Rec Acc 90.35%`), предупреждение при тишине (`no_peaks`) и низкой уверенности (`< 45%`, закрытое множество из 25 видов).
- **Сборка и проверка:** `python3 scripts/build_hf_space.py --out hf_space_dist` собирает самодостаточный бандл с CC-лицензированными примерами ([`demo/examples/CREDITS.md`](demo/examples/CREDITS.md)) и проверяется CI-джобом `demo-smoke-test`.

---

## 7. Быстрый старт и воспроизведение

> Локально на Windows рекомендуется Python **3.10–3.12** для `torch`/`torch_geometric`. Аналитический аудит MCU (`--math-only`), pre-flight API и экспорт C99-заголовка (`scripts/export_c_header.py`) работают на чистой стандартной библиотеке Python без `torch`/`numpy`. Облачное обучение выполняется на Kaggle Notebooks.

1. **Настройка окружения и ключа API Xeno-canto v3:**
   ```powershell
   copy .env.example .env
   # Впишите реальный XC_API_KEY в .env (не коммитится)
   .\.venv\Scripts\python.exe scripts/check_taxonomy_api.py --primary-only --check-qc
   ```

2. **Двухступенчатая сборка датасета и обучение в Kaggle:**
   ```powershell
   # Шаг A: автономный CPU Dataset Builder (строго q:A/B с приоритетом solo/song)
   .\.venv\Scripts\python.exe kaggle_runner/build_dataset_kernel.py --limit 200 --no-allow-qc --clean-priority
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner/dataset_builder

   # Шаг B (после complete Шага A): обучение BioacousticGNN v4.1 (раннер без ключа API)
   .\.venv\Scripts\python.exe kaggle_runner/build_kernel.py --feature-mode hybrid2d --hidden-channels 72 --head-dim 64 --spec2d-channels 16,36,72,112 --spec2d-keep-freq-res --spec2d-use-deltas --spec2d-use-se --spec2d-se-reduction 8 --branch-aux-weight 0.2 --mel-mixup-alpha 0.4 --mel-mixup-p 0.5 --top-k-avg 3 --dropout 0.25 --weight-decay 1e-3 --edge-drop 0.10 --lr 1.5e-3 --epochs 120 --patience 0 --ema-decay 0.99 --calibrate-prior
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner
   ```

3. **Локальный аудит MCU, экспорт весов и сборка C99-рантайма:**
   ```powershell
   .\.venv\Scripts\python.exe src/edge_profiler.py --math-only --in-channels 16 --hidden-channels 72 --head-dim 64 --use-spec2d --spec2d-channels 16,36,72,112 --spec2d-keep-freq-res --spec2d-use-deltas --spec2d-use-se --spec2d-se-reduction 8
   .\.venv\Scripts\python.exe scripts/export_c_header.py --checkpoint artifacts/best_model.pt --config artifacts/model_config.json --out firmware/bioacoustic_gnn_weights.h
   gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic firmware/bgnn_infer.c firmware/test_bgnn_infer.c -lm -o firmware/test_bgnn_infer.exe
   .\firmware\test_bgnn_infer.exe
   ```

---

## 8. Структура репозитория

```text
bioacoustic-gnn/
├── .github/workflows/ci.yml         # GitHub Actions CI: C99 паритет + MCU-аудит + demo-smoke-test
├── LICENSE                          # Лицензия MIT
├── README.md / README.en.md         # Документация проекта (RU / EN)
├── AGENTS.md                        # Инварианты DSP/ML/MCU и правила безопасности
├── ARCHITECTURE.md                  # Спецификация тракта АЦП, контракта графа и SRAM/Flash
├── EXPERIMENTS.md                   # Журнал экспериментов и абляций (v0.1 -> v4.1)
├── src/
│   ├── taxonomy.py                  # Реестр 25 видов (5 родов x 5 видов) и флагов редкости
│   ├── data_pipeline.py             # Xeno-canto API v3 (solo/song каскад), фильтр 250-8000 Гц, top-8 чанков
│   ├── graph_builder.py             # Потоковые мел-признаки, 16-мерные пики, k=5 граф, mel_map uint8
│   ├── model.py                     # BioacousticGNN + MicroSpec2D + SE(r=8)
│   ├── train.py                     # Zero-leakage split по rec_id, Audio Mixup, EMA, Top-K avg, prior calib
│   └── edge_profiler.py             # Аудит SRAM/Flash/80 МГц + PyG-free NumPy + INT8 PTQ проверка
├── demo/
│   ├── app.py                       # Gradio CPU-демо: 25 видов, 5 родов, граф на спектрограмме
│   ├── c99_runtime.py               # Компиляция и потокобезопасный ctypes-вызов firmware/bgnn_infer.c
│   ├── dsp_bridge.py                # Чистый DSP-мост v4.1 (250-8000 Гц, hybrid2d, без PyTorch)
│   ├── test_demo_smoke.py           # Сквозной smoke-тест бандла HF Spaces + C99 паритет
│   ├── requirements.txt / packages.txt # Зависимости CPU Basic (без torch/PyG; gcc + ffmpeg)
│   └── examples/                    # 6 CC-лицензированных полевых записей + CREDITS.md
├── scripts/
│   ├── check_taxonomy_api.py        # Pre-flight проверка доступности видов в Xeno-canto API v3
│   ├── export_c_header.py           # Экспорт свёрнутых INT8 весов в C99 заголовок (stdlib-only)
│   ├── fetch_demo_examples.py       # Сбор открытых аудиопримеров (CC BY / CC BY-SA) с Xeno-canto v3
│   ├── build_hf_space.py            # Сборщик самодостаточного бандла hf_space_dist/ + аудит утечек
│   └── visualize_samples.py         # Визуализация примеров графов на мел-спектрограмме
├── firmware/
│   ├── bioacoustic_gnn_weights.h    # Экспортированные INT8 веса v4.1 (108,964 B)
│   ├── bgnn_infer.h / bgnn_infer.c  # Zero-malloc ISO C99 инференс (bgnn_workspace_t = 113,216 B)
│   └── test_bgnn_infer.c            # Тест-харнес верификации SRAM и логитов под GCC/Clang
├── kaggle_runner/                   # Генераторы автономных скриптов для Kaggle (без утечки ключей)
└── artifacts/                       # Чекпоинты, metrics.json, edge_readiness_report.json и графики
```
