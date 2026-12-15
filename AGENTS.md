# AGENTS.md — Bioacoustic GNN Project Rules & Invariants

Единый источник правды для всех агентов проекта `bioacoustic-gnn` (НИР: автономный Edge MCU модуль биоакустического мониторинга, классификация **25 видов птиц (5 родов × 5 видов)** по 3-секундным аудиочанкам с помощью Acoustic Event Graphs и компактной GNN).

## 1. Целевые метрики и рамки ТЗ НИР (Target KPIs & MCU Envelope)

| Метрика / Ограничение | Целевое значение | Примечание |
| :--- | :--- | :--- |
| **Species Macro F1 (Test, 25 кл.)** | `>= 0.90` | Честный zero-leakage hold-out тест по `rec_id` (`XC<id>`) |
| **Обучаемые параметры (MCU)** | `< 100,000` | `BioacousticGNN`: `88,158` (`base`) / `90,598` (`v3.1`) / `95,857` (`v4.1 hybrid2d+SE`, `93,601` folded) |
| **Пиковая SRAM подсистемы графа** | `<= 128 КБ` | Потоковый DMA DSP + 2-буферный инференс (`110.35 / 47.05 КБ` <= `131,072` Б) |
| **Latency (MCU @ 80 МГц FPU)** | `<= 500 ms` | На один 3-секундный чанк (`Cortex-M4F/M33`, `333.85 FP32 / 212.93 INT8 ms`) |
| **Платформа обучения** | Kaggle Notebooks | CPU Dataset Builder → Kaggle `kernel_sources` → GPU/CPU Trainer (`.\.venv\Scripts\kaggle.exe`) |

### Единый таксономический реестр (`src/taxonomy.py`, 25 классов = 5 родов × 5 видов)
Запрещено хардкодить список видов в других модулях — импортировать только из `src/taxonomy.py`:
- **Род 0 `Strix` (Неясыти):** `0: Strix nebulosa` (редкий), `1: Strix aluco`, `2: Strix uralensis` (редкий), `3: Strix varia`, `4: Strix leptogrammica` (редкий)
- **Род 1 `Phylloscopus` (Пеночки):** `5: Phylloscopus collybita`, `6: Phylloscopus trochilus`, `7: Phylloscopus sibilatrix`, `8: Phylloscopus trochiloides`, `9: Phylloscopus inornatus`
- **Род 2 `Turdus` (Дрозды):** `10: Turdus merula`, `11: Turdus philomelos`, `12: Turdus iliacus`, `13: Turdus pilaris`, `14: Turdus viscivorus`
- **Род 3 `Poecile` (Гаички):** `15: Poecile montanus`, `16: Poecile palustris`, `17: Poecile cinctus` (редкий), `18: Poecile atricapillus`, `19: Poecile lugubris` (редкий)
- **Род 4 `Emberiza` (Овсянки):** `20: Emberiza citrinella`, `21: Emberiza schoeniclus`, `22: Emberiza calandra`, `23: Emberiza hortulana`, `24: Emberiza pusilla` (редкий)

---

## 2. Строгие ML-, DSP- и MCU-инварианты (нарушать запрещено)

1. **Потоковый тракт АЦП и полосовая фильтрация:**
   - АЦП на борту работает на `>= 48 кГц / >= 16 бит` с аппаратным ФВЧ `80–100 Гц`. 3 секунды сырого PCM 48 кГц (288 КБ) **запрещено** хранить в SRAM МК целиком: обработка строго потоковая по DMA с децимацией к рабочей `SR = 22050 Hz`.
   - Фильтр Баттерворта `250–8000 Hz` применяется строго **ДО** расчёта RMS и нарезки на 3-секундные чанки (`src/data_pipeline.py`).
2. **Баланс загрузки Xeno-canto:**
   - Автоматический добор `q:B` при нехватке `q:A` до целевого лимита (обязательно для редких видов `is_rare=True`).
   - Жёсткое ограничение `MAX_CHUNKS_PER_REC = 8` и порог энергии `RMS_FRACTION = 0.20`.
3. **Построение графа (`src/graph_builder.py`):**
   - Мел-спектрограмма `N_MELS = 64`, `N_FFT = 1024`, `HOP_LENGTH = 512`, строго `fmin = 250.0`, `fmax = 8000.0` (все 64 полосы покрывают полезный диапазон без пустых бинов).
   - `MIN_MEL_BIN = 0` (инфразвук/ветер `< 250 Hz` отсечены полосовым фильтром и `fmin=250.0`; `MIN_MEL_BIN=2` срезал бы низкие крики *Strix*).
   - Направленный `k`-NN граф с единым **`KNN_K = 5`**, `MAX_PEAKS = 90`.
   - Физическая нормализация частот: `freq_idx / float(n_mels)`.
   - Базовые признаки узла (`data.x`, `[N, 4]`): `[norm_time, norm_freq, norm_amp, local_bandwidth]`; расширенные признаки (`data.x_dyn`, `[N, 8]`): `[local_duration, local_slope, peak_snr, spectral_sharpness, spectral_asym, temporal_asym, harmonic_2x_ratio, subharmonic_half_ratio]`; `data.spec_summary` (`[1, 132]`); `data.mel_map` (`[1, 2, 64, 64] uint8`); в `hybrid2d` 16 узловых признаков (включая `dt_prev/next`, `df_prev/next`); при отсутствии пиков — фиктивный узел нулей.
   - Признаки ребра (`data.edge_attr`, `[E, 3]`): `[dt, df, euclidean_dist]`.
4. **Zero-Leakage Split:**
   - Разбиение на `train` / `val` / `test` (`~70 / 15 / >=15%`) выполняется строго по группам `rec_id` (`XC<id>`).
   - Чанки одной записи никогда не должны попадать одновременно в `train` и `val` / `test`.
5. **Борьба с дисбалансом и контроль ошибок:**
   - Сглаженные корневые веса классов: `(max_count / count) ** 0.5`.
   - Функция потерь с `label_smoothing = 0.05`.
   - Обязательный контроль **Species Macro F1 (25 классов)**, **Genus Macro F1 (5 родов)**, **Recording-level F1**, доли внутриродовых ошибок и per-class F1 для редких видов (`RARE_SPECIES_INDICES`).
6. **Верификация MCU и экспорт (`src/edge_profiler.py`, `scripts/export_c_header.py`, `firmware/`):**
   - После обучения подтверждается `PyG-free` 2-буферный `numpy`-инференс со свёрнутыми `BatchNorm` (`max_abs_diff < 1e-5`), просадка `int8` PTQ, соблюдение лимитов `SRAM <= 128 КБ`, `Flash`, `Latency <= 500 ms @ 80 MHz`, stdlib-экспорт весов в `firmware/bioacoustic_gnn_weights.h` и zero-malloc C99 рантайм `firmware/bgnn_infer.c`.

---

## 3. Среда выполнения (Windows 11 x64)

- Использовать **исключительно** интерпретатор и CLI-утилиты из локального виртуального окружения:
  - `.\.venv\Scripts\python.exe`
  - `.\.venv\Scripts\kaggle.exe`
- **Запрещено** вызывать системный `python` или `kaggle`. Для локального `torch`/`numpy` рекомендован Python `3.10–3.12`; на текущем Python `3.15` локально запускаются stdlib-утилиты (`--math-only` аудит, `export_c_header.py`, `check_taxonomy_api.py`), а обучение выполняется в Kaggle.
- **Fallback при блокировке песочницей:** если встроенная песочница блокирует запуск `.exe`, `torch`/`numpy` DLL или сетевые запросы — не зависать и не делать многократных обходных попыток, а сразу выдавать точную однострочную команду для системного PowerShell пользователя.

---

## 4. Безопасность

- `XC_API_KEY` читается только из локального `.env`. `kaggle_runner/build_kernel.py` по умолчанию **не встраивает** `XC_API_KEY` в `train_pipeline.py` (флаг `--embed-xc-key` используется только при сборке без кэша).
- Запрещено коммитить `.env`, `.env.*` (кроме `.env.example`), `.modal.toml`, `.kaggle/`, токены, ключи API, архивы окружения и сгенерированные раннеры `kaggle_runner/train_pipeline.py` / `kaggle_runner/dataset_builder/dataset_pipeline.py`.
- Запрещено выводить `XC_API_KEY` и другие секреты в консоль, логи (включая URL с `?key=`) или артефакты.
