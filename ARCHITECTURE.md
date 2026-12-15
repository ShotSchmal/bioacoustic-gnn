# Project Architecture & Data Contract: Bioacoustic GNN (25 Species / Edge MCU)

## 1. Target Taxonomy (`src/taxonomy.py`, 25 Classes = 5 Genera × 5 Species)
- **Genus 0 — `Strix` (Неясыти):** `0: Strix nebulosa` *(rare)*, `1: Strix aluco`, `2: Strix uralensis` *(rare)*, `3: Strix varia`, `4: Strix leptogrammica` *(rare)*
- **Genus 1 — `Phylloscopus` (Пеночки):** `5: Phylloscopus collybita`, `6: Phylloscopus trochilus`, `7: Phylloscopus sibilatrix`, `8: Phylloscopus trochiloides`, `9: Phylloscopus inornatus`
- **Genus 2 — `Turdus` (Дрозды):** `10: Turdus merula`, `11: Turdus philomelos`, `12: Turdus iliacus`, `13: Turdus pilaris`, `14: Turdus viscivorus`
- **Genus 3 — `Poecile` (Гаички):** `15: Poecile montanus`, `16: Poecile palustris`, `17: Poecile cinctus` *(rare)*, `18: Poecile atricapillus`, `19: Poecile lugubris` *(rare)*
- **Genus 4 — `Emberiza` (Овсянки):** `20: Emberiza citrinella`, `21: Emberiza schoeniclus`, `22: Emberiza calandra`, `23: Emberiza hortulana`, `24: Emberiza pusilla` *(rare)*

## 2. Directory Structure
- `src/taxonomy.py` — единый реестр 25 видов, 5 родов и флагов редких видов
- `src/data_pipeline.py` — Xeno-canto API v3 с каскадом чистого отбора (`solo/song` приоритет + опциональный `q:C` fallback, фильтр клипов `< 3 с`), полосовой фильтр `250–8000 Hz`, нарезка и топ-8 чанков по RMS
- `src/graph_builder.py` — потоковый расчёт мел-спектрограммы (`250–8000 Hz`, `64` бина, `p20` noise floor), построение `k=5` графов (`x [N,4]`, `x_dyn [N,8]`), `spec_summary [1,132]`, `mel_map [1,2,64,64] uint8` + `dataset_manifest.json`
- `src/model.py` — 4-слойная `BioacousticGNN` (`base`: `88,158` пар.; `hybrid2d` c `MicroSpec2D (16,36,72,112)`, `F_final=8`, `deltas`, `SE(r=8)`: `95,857` deployed / `93,601` folded пар., `< 100k`) + опциональные train-only aux-головы (`genus_head`, `gnn_aux_head`, `spec2d_aux_head`)
- `src/train.py` — zero-leakage сплит по `rec_id`, Audio Mixup в `mel_map`, `EMA`, `WeightedRandomSampler`, `Top-K` усреднение чекпоинтов, val prior calibration, `25×25` матрица ошибок и двухуровневые метрики (`Species` / `Genus` / `Recording-level`)
- `src/edge_profiler.py` — аудит SRAM/Flash/80 MHz MCU, 2-буферный `PyG-free` NumPy инференс (FP32) и проверка `int8` PTQ
- `scripts/export_c_header.py` — stdlib-only экспортёр BN-свёрнутых `int8` весов в `firmware/bioacoustic_gnn_weights.h`
- `scripts/check_taxonomy_api.py` — pre-flight проверка доступности записей Xeno-canto API v3 (stdlib-only, поддерживает `--check-qc`)
- `kaggle_runner/` — двухступенчатый облачный конвейер (`build_dataset_kernel.py` CPU → `build_kernel.py` Trainer без встраивания ключа API по умолчанию)
- `firmware/` — zero-malloc ISO C99 рантайм (`bgnn_infer.h`, `bgnn_infer.c`, `test_bgnn_infer.c`) и заголовок квантованных весов `bioacoustic_gnn_weights.h`
- `data/raw/<species_name>/`, `data/processed/<species_name>/`, `data/graphs/` — сырьё, чанки и `dataset.pt`
- `artifacts/` и `logs/` — чекпоинты, графики, `metrics.json`, `edge_readiness_report.json`, `train.log`

## 3. Streaming Acoustic & DSP Standard (Edge MCU Envelope)
- **On-board ADC:** `>= 48 kHz`, `>= 16-bit`, аппаратный ФВЧ `80–100 Hz`
- **Streaming Decimation:** DMA ping-pong буферы (`2 × 1024` сэмплов) с полифазной децимацией к рабочей `SR = 22050 Hz` (без хранения 3 с сырого 48 кГц PCM в RAM)
- **Bandpass Filter:** 4th-order Butterworth `250–8000 Hz` строго ДО расчёта RMS и нарезки
- **Chunk Standard:** WAV mono `22050 Hz`, `3.0 s` (`66,150` сэмплов), шаг `2.0 s` (overlap `1.0 s`), не более `MAX_CHUNKS_PER_REC = 8` чанков на `rec_id`
- **Mel Grid:** `N_MELS = 64`, `N_FFT = 1024`, `HOP_LENGTH = 512`, `fmin = 250.0 Hz`, `fmax = 8000.0 Hz`, `MIN_MEL_BIN = 0`

## 4. Graph Data Contract (`torch_geometric.data.Data`)
Каждый 3-секундный фрагмент преобразуется в объект `Data`:
- `x` (`torch.FloatTensor`, `[num_nodes, 4]`): `[norm_time, norm_freq, norm_amp, local_bandwidth]` в `[0, 1]`; `MAX_PEAKS = 90` (при 0 пиков — `[0, 0, 0, 0]`).
- `x_dyn` (`torch.FloatTensor`, `[num_nodes, 8]`): `[local_duration, local_slope, peak_snr, spectral_sharpness, spectral_asym, temporal_asym, harmonic_2x_ratio, subharmonic_half_ratio]`. В режиме `hybrid2d` к `x` (с центрированным временем) и `x_dyn` добавляются 4 ритмических признака переходов (`dt_prev`, `dt_next`, `df_prev`, `df_next`) — итого `in_channels = 16`.
- `spec_summary` (`torch.FloatTensor`, `[1, 132]`): компактная спектрально-временная огибающая (`p90` + `std` по 64 полосам + 4 скаляра), используется в режиме `hybrid`.
- `mel_map` (`torch.ByteTensor`, `[1, 2, 64, 64]` `uint8`): сжатая карта excess и относительной энергии мел-полос (`4 КБ` на чанк) для ветви `MicroSpec2D` в режиме `hybrid2d`.
- `edge_index` (`torch.LongTensor`, `[2, num_edges]`): ориентированный `k`-NN граф (`KNN_K = 5`, до `450` рёбер) в `(norm_time, norm_freq)`.
- `edge_attr` (`torch.FloatTensor`, `[num_edges, 3]`): `[dt, df, euclidean_dist]`.
- `y` (`torch.LongTensor`, `[1]`): индекс вида `0..24`.
- `genus` (`torch.LongTensor`, `[1]`): индекс рода `0..4`.
- `rec_id` (`str`): идентификатор записи `XC<id>` для zero-leakage сплита.

## 5. Edge MCU Resource Contract (`src/edge_profiler.py` & `firmware/`)
- **MCU Target:** Cortex-M4F / Cortex-M33 / RISC-V с FPU @ `80 MHz`, лимит подсистемы `<= 128 KB` (`131,072` B) SRAM, `<= 500 ms` на 3-с окно.
- **2-Buffer GNN + Dual-Branch `hybrid2d` (`v4.1`):** свёртка `BatchNorm` в `Linear/Conv`, переиспользование арены фазы DSP под граф и двухбуферные активации. Измеренный бюджет `v4.1`: **`95,857`** deployed / **`93,601`** folded параметров, SRAM **`110.35 KB` (FP32) / `47.05 KB` (quant)**, Flash **`365.63 KB` (FP32) / `106.41 KB` (INT8)**, latency **`333.85 ms` (FP32) / `212.93 ms` (INT8) @ 80 MHz**, `PyG-free` расхождение **`4.05e-06`**.
- **C99 Deployment Artifact & Runtime:** `scripts/export_c_header.py` экспортирует квантованные `int8_t` веса в `firmware/bioacoustic_gnn_weights.h` (`108,964` B), а `firmware/bgnn_infer.c` реализует zero-malloc прямой проход `bgnn_infer_int8()` со статическим буфером `bgnn_workspace_t = 113,216` B (`<= 128 KB`) и паритетом `max_abs_diff = 8.18e-07` (gcc `-std=c99 -O2 -Wall -Wextra -Werror -pedantic`).
