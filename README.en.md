[🇷🇺 Русский](README.md) | [🇬🇧 **English**](README.en.md)

# Bioacoustic GNN — Autonomous 25-Species Bird Classifier for Edge MCUs

[![CI](https://github.com/ShotSchmal/bioacoustic-gnn/actions/workflows/ci.yml/badge.svg)](https://github.com/ShotSchmal/bioacoustic-gnn/actions/workflows/ci.yml)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces%20Demo-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/ShotSchmal/bioacoustic-gnn)
[![ISO C99](https://img.shields.io/badge/C99-zero--malloc-00599C?logo=c&logoColor=white)](firmware/bgnn_infer.c)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![MCU Target](https://img.shields.io/badge/MCU-Cortex--M4F%2FM33%20%E2%89%A4%20128KB%20SRAM-orange)](artifacts/edge_readiness_report.json)

Compact dual-branch graph + spectral neural architecture (`GINEConv` + `MicroSpec2D` with Squeeze-and-Excitation) designed to classify **25 bird species (5 genera x 5 closely related species)** from 3-second audio chunks directly on an autonomous microcontroller (`ARM Cortex-M4F / Cortex-M33 @ 80 MHz`), eliminating raw audio radio transmission.

### TL;DR / Key Highlights (`v4.1`)

- **Tiny Footprint:** **`95,857`** trainable parameters (**`93,601`** BN-folded, `< 100k` budget) and **`106.41 KB`** (`108,964 B`) Flash storage via per-channel `INT8` weight quantization.
- **Strict `<= 128 KB` SRAM:** Static, zero-`malloc` ISO C99 runtime workspace `bgnn_workspace_t = 113,216 B` (**`110.56 KB`**) enforced at compile time, with analytical DMA streaming peak **`110.35 / 47.05 KB`** (`FP32 / quant`).
- **Real-Time MCU Latency @ 80 MHz:** **`212.93 ms`** (`INT8`) / `333.85 ms` (`FP32`) end-to-end per 3s audio window (`<= 500 ms` target; `3.92 ms` on host x64 CPU in C99).
- **Zero-Loss Quantization & C99 Parity:** Static `INT8` achieves **`0.8083`** Macro F1 vs `0.8080` `FP32` across `4,930` test graphs; standalone C99 inference matches the Python reference (`max_abs_diff = 8.18e-07`, `< 1e-5`).
- **Zero-Leakage Generalization (25 species):** **`0.9003` Rec-level Macro F1 / `91.26%` Rec Acc** (`v4.0`), **`0.8204` 3s Chunk Macro F1 / `0.9185` Genus F1** (`v3.1`), and **`90.35%` Rec Acc** (`v4.1`, clean `q:A/B` recordings).

---

## 1. Hardware & Accuracy Targets (KPIs)

| Metric / Constraint | Target | `v3.1` (Best 3s Chunk) | `v4.0` (Best Recording-Level) | `v4.1` (Clean `q:A/B` + `INT8`) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Trainable Params (MCU)** | `< 100,000` | `90,598` | `95,857` | **`95,857`** (`folded: 93,601`) | **PASS** |
| **Peak Subsystem SRAM** | `<= 128 KB` | `110.35 / 47.05 KB` | `110.35 / 47.05 KB` | **`110.35 / 47.05 KB`** (`FP32 / quant`) | **PASS** |
| **Model Flash (`FP32 / INT8`)** | compact | `345.09 / 99.56 KB` | `365.63 / 106.41 KB` | **`365.63 / 106.41 KB`** (`108,964 B`) | **PASS** |
| **Latency @ 80 MHz (`FP32 / INT8`)** | `<= 500 ms` | `332.99 / 212.40 ms` | `333.85 / 212.93 ms` | **`333.85 / 212.93 ms`** (`CPU: 4.30 ms`) | **PASS** |
| **`PyG-free` NumPy / `INT8` PTQ** | `< 1e-5` diff | `3.34e-06` (`drop 0.0019`) | `5.72e-06` (`drop 0.0016`) | **`4.05e-06`** (**`INT8 0.8083 > FP32 0.8080`**) | **PASS** |
| **Recording-Level (Session)** | `>= 0.90` | `0.8855 F1 / 0.8904 Acc` | **`0.9003 F1 / 0.9126 Acc`** | `0.8913 F1 /` **`0.9035 Acc`** | **PASS** (`v4.0`) |
| **Species Macro F1 (3s Chunk)** | `>= 0.90` | **`0.8204`** (`Acc 0.8345`) | `0.8030` (`Val 0.8299`) | `0.8080` (**`Val 0.8304`**) | **~0.82 plateau** |
| **Genus Macro F1 (5 Genera)** | — | **`0.9185`** (`Acc 0.9189`) | `0.9004` (`Acc 0.9031`) | `0.8998` (`Acc 0.9008`) | **`> 0.90`** |

> All metrics are evaluated on a **strict zero-leakage hold-out split grouped by recording ID** (`XC<id>`): chunks from the same field recording never appear across `train`, `val`, and `test`.

---

## 2. Streaming Edge DSP & Dual-Branch GNN Architecture

Three seconds of raw `48 kHz / 16-bit` PCM audio occupies `288 KB`, exceeding the entire MCU SRAM budget (`<= 256 KB`). Instead of buffering raw audio, frames are processed in a **streaming DMA ping-pong loop** (`2 x 1024`), decimated to `22,050 Hz`, bandpass-filtered, and accumulated directly into compact `64 x 130` mel features and an acoustic event graph:

```mermaid
flowchart LR
    ADC["ADC >= 48 kHz / 16-bit (HW HPF 80-100 Hz)"] --> DMA["DMA Ping-Pong + Decimation -> 22050 Hz"]
    DMA --> BP["4th-order Butterworth 250-8000 Hz (pre-RMS)"]
    BP --> MEL["Streaming STFT 1024 / hop 512 -> 64 Mel (250-8000 Hz)"]
    MEL --> GRAPH["k-NN Graph (<=90 peaks, k=5, 16 feats)"]
    MEL --> MAP["Mel Map [2, 64, 64] uint8 (4 KB)"]
    GRAPH --> GNN["4x Residual GINEConv (H=72) + AttPool + MaxPool"]
    MAP --> CNN["MicroSpec2D (16,36,72,112) + deltas + SE(r=8), F_final=8"]
    GNN --> FUSE["Classifier Head (64) -> 25 species / 5 genera"]
    CNN --> FUSE
    FUSE --> MCU["PyG-free INT8 -> firmware/bioacoustic_gnn_weights.h"]
```

Key ablation-backed design choices:
- **Zero-Waste Bioacoustic Spectrum (`250-8000 Hz`):** Aligning `fmin=250.0, fmax=8000.0` with `MIN_MEL_BIN = 0` allocates all `64` mel bands to active avian vocalizations, preserving low-frequency *Strix* owl calls without wasting bins on wind/rumble stopbands.
- **Event Graph + Timbre CNN Synergy (`hybrid2d`):** `16` node features capture syllable rhythm (`dt_prev`, `dt_next`, `df_prev`, `df_next`), `-6 dB` duration, FM slope, asymmetry, and harmonic ratios (`2x`, `0.5x`), while `MicroSpec2D` preserves frequency resolution (`F_final=8`) with Squeeze-and-Excitation (`SE(r=8)`) to separate closely related species within each genus.
- **Bit-Exact Deployment Without Quantization Loss:** BatchNorm folding (`93,601` folded params) plus per-channel `int8_t` weight quantization achieves `4.05e-06` logit parity against PyTorch FP32 across all `4,930` test graphs and improves Macro F1 slightly (`0.8083` vs `0.8080`).

---

## 3. Taxonomy: 25 Species (5 Genera x 5 Species, [src/taxonomy.py](src/taxonomy.py))

| Genus | Species (`*` indicates rare class `is_rare=True`) | `v4.1` Genus F1 |
| :--- | :--- | :--- |
| **`Strix` (Owls)** | *S. nebulosa*\*, *S. aluco*, *S. uralensis*\*, *S. varia*, *S. leptogrammica*\* | **0.9323** |
| **`Phylloscopus` (Leaf Warblers)** | *Ph. collybita*, *Ph. trochilus*, *Ph. sibilatrix*, *Ph. trochiloides*, *Ph. inornatus* | **0.9354** |
| **`Turdus` (Thrushes)** | *T. merula*, *T. philomelos*, *T. iliacus*, *T. pilaris*, *T. viscivorus* | **0.9084** |
| **`Poecile` (Tits / Chickadees)** | *P. montanus*, *P. palustris*, *P. cinctus*\*, *P. atricapillus*, *P. lugubris*\* | **0.8564** |
| **`Emberiza` (Buntings)** | *E. citrinella*, *E. schoeniclus*, *E. calandra*, *E. hortulana*, *E. pusilla*\* | **0.8668** |

---

## 4. Evolution & Ablations ([EXPERIMENTS.md](EXPERIMENTS.md))

| Version | Hypothesis / Change | Graphs / Recs | Params | Species F1 (3s) | Rec F1 / Acc | Genus F1 | Key Finding |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `v1.0` | 25-species baseline (`in_ch=4`, `k=5`, `250-8000 Hz`) | 10,116 / 1,466 | 88,158 | 0.4984 | — | 0.7385 | Underfits on 4 geometric peak features |
| `v1.1` | `+x_dyn` (`local_duration`, `local_slope`), `head=64` | 10,116 / 1,466 | 97,438 | 0.6667 | — | 0.8326 | **`+16.8 pp`**: syllable dynamics are critical |
| `v1.2` | `genus_aux=0.25` + `node_mask=0.08` *(negative)* | 10,116 / 1,466 | 97,438 | 0.6310 | 0.7474 / — | 0.8165 | Shared bottleneck `head=64` hurt *Strix/Poecile* |
| `v2.0` | `hybrid` (`12` node feats + `spec_summary 132`), `--limit 100` | 16,390 / 2,342 | 92,590 | 0.7440 | 0.8496 / — | 0.8791 | **`+7.7 pp`**: spectral summary cuts inter-genus errors |
| `v2.1` | Manifold Mixup + aggressive SpecAugment *(negative)* | 16,390 / 2,342 | 92,590 | 0.7296 | 0.8397 / — | 0.8816 | Embedding mixup blurred intra-genus boundaries |
| `v3.0` | `hybrid2d`: `in_ch=16` + `MicroSpec2D [2,64,64]`, `--limit 150` | 24,168 / 3,428 | 92,350 | 0.7936 | 0.8483 / — | 0.9066 | **`+5.0 pp`**: 2D DS-CNN pushes Genus F1 > 0.90 |
| **`v3.1`** | `MicroSpec2D` **`F_final=8` + `delta_t/df` + Input Mixup + `branch_aux`** | 24,168 / 3,428 | **90,598** | **0.8204** | 0.8855 / 0.8904 | **0.9185** | **Best 3s chunk F1** (`17/25 >= 0.80`), smooth convergence |
| **`v4.0`** | Data `--limit 200` (solo/song + `q:C`), `SE(r=8)`, `oversample=0.25` | 32,803 / 4,615 | **95,857** | 0.8030 | **0.9003 / 0.9126** | 0.9004 | **Hit `Rec F1 >= 0.90`** (`8/25 > 0.90`); `q:C` added *Strix* noise |
| **`v4.1`** | Data ablation: **dropped `q:C`** (`--no-allow-qc`), `oversample=0` | 32,061 / 4,509 | **95,857** | **0.8080** (`Val 0.8304`) | 0.8913 / **0.9035** | 0.8998 | Clean `q:A/B`: `S.neb +10.1 pp`, `P.lug +8.2 pp`, **`INT8 > FP32`** |

### Latest Run Artifacts (`v4.1`)

| Confusion Matrix (`25 x 25`, grouped by genus) | Training Curves (`Loss / Val Macro F1`) |
| :---: | :---: |
| ![Confusion Matrix](artifacts/confusion_matrix.png) | ![Training Curves](artifacts/training_curves.png) |

---

## 5. Edge MCU Readiness & Zero-Malloc ISO C99 Runtime ([src/edge_profiler.py](src/edge_profiler.py) & `firmware/`)

The deployed `v4.1` checkpoint ([artifacts/edge_readiness_report.json](artifacts/edge_readiness_report.json)) ships with a dependency-free ISO C99 inference engine:
- **[firmware/bioacoustic_gnn_weights.h](firmware/bioacoustic_gnn_weights.h)** — BN-folded, per-channel quantized `int8_t` weights with `float` scales and biases (`108,964 B = 106.41 KB` Flash, training auxiliary heads stripped).
- **[firmware/bgnn_infer.h](firmware/bgnn_infer.h) / [firmware/bgnn_infer.c](firmware/bgnn_infer.c)** — Pure ISO C99 forward pass `bgnn_infer_int8()` backed by a single static union workspace `bgnn_workspace_t` (**`113,216 B = 110.56 KB`**, compile-time checked `<= 128 KB`) shared sequentially between the GNN and `MicroSpec2D+SE` branches.
- **[firmware/test_bgnn_infer.c](firmware/test_bgnn_infer.c)** — Deterministic verification harness (`gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic`): confirms exact C99 `INT8` vs Python parity (`max_abs_diff = 8.18e-07`, `< 1e-5`) and `3.92 ms` host CPU latency.
- **Full Test-Set Static `INT8` Verification:** Evaluated across all `4,930` test graphs of `v4.1` with `max_abs_diff = 4.05e-06` (`INT8 Macro F1 = 0.8083` vs `FP32 = 0.8080`).
- **SRAM & Compute Budget @ 80 MHz:** Streaming DMA peak **`110.35 / 47.05 KB`**; `5,242,312` neural MACs + `10,268,512` DSP cycles = **`333.85 ms` (`FP32`) / `212.93 ms` (`INT8`)**.

---

## 6. Interactive CPU Demo (`Gradio` + Native `ISO C99 INT8`)

The [`demo/`](demo/app.py) directory provides a ready-to-deploy **Hugging Face Spaces (CPU Basic, Python 3.12)** web app ([`ShotSchmal/bioacoustic-gnn`](https://huggingface.co/spaces/ShotSchmal/bioacoustic-gnn) — verify the Space slug upon creation):
- **Zero PyTorch / PyG at runtime:** [`demo/c99_runtime.py`](demo/c99_runtime.py) compiles [`firmware/bgnn_infer.c`](firmware/bgnn_infer.c) into a shared library (`libbgnn_infer.so` / `bgnn_infer.dll`) and invokes `bgnn_infer_int8()` via `ctypes` using a per-call thread-safe `bgnn_workspace_t` (`113,216 B`).
- **Bit-exact `v4.1` DSP bridge:** [`demo/dsp_bridge.py`](demo/dsp_bridge.py) mirrors `data_pipeline.py` (pre-RMS `250-8000 Hz` 4th-order Butterworth bandpass, up to `8` energetic 3s chunks) + `graph_builder.py` + `hybrid2d` (`16` node features, `k=5`, `mel_map uint8[2, 64, 64]`), overlaying the acoustic event graph on the mel spectrogram alongside Top-5 species and 5-genus probability bars.
- **Transparent reporting:** separates `DSP + Graph ms` and `C99 INT8 Inference ms`, averages logits across chunks (`Rec Acc 90.35%`), and warns on silence (`no_peaks`) or low confidence (`< 45%`, closed 25-species set).
- **Packaging & CI verification:** `python3 scripts/build_hf_space.py --out hf_space_dist` builds the self-contained Space bundle with CC-licensed field examples ([`demo/examples/CREDITS.md`](demo/examples/CREDITS.md)), verified by the `demo-smoke-test` CI job.

---

## 7. Quickstart & Reproduction

> Local MCU math audit (`--math-only`), C99 weight export (`scripts/export_c_header.py`), firmware compilation/verification, and Xeno-canto API pre-flight checks require **only the Python standard library** and `gcc`/`clang`. Full PyTorch Geometric training runs on Kaggle Notebooks (or locally on Python `3.10-3.12`).

1. **Local Verification (Zero-GPU, Stdlib + C99):**
   ```bash
   # 1. Analytical SRAM/Flash/80MHz MCU audit for v4.1
   python3 src/edge_profiler.py --math-only \
     --in-channels 16 --hidden-channels 72 --head-dim 64 \
     --use-spec2d --spec2d-channels 16,36,72,112 \
     --spec2d-keep-freq-res --spec2d-use-deltas \
     --spec2d-use-se --spec2d-se-reduction 8

   # 2. Verify C99 INT8 weights header matches artifacts/best_model.pt
   python3 scripts/export_c_header.py \
     --checkpoint artifacts/best_model.pt \
     --config artifacts/model_config.json \
     --out firmware/bioacoustic_gnn_weights.h

   # 3. Compile and run the zero-malloc ISO C99 inference test
   gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic \
     firmware/bgnn_infer.c firmware/test_bgnn_infer.c -lm -o firmware/test_bgnn_infer
   ./firmware/test_bgnn_infer
   ```

2. **Full 25-Species Dataset Build & Kaggle GPU Training (Optional):**
   ```powershell
   copy .env.example .env
   # Add your Xeno-canto API v3 key as XC_API_KEY=... inside .env (git-ignored)
   .\.venv\Scripts\python.exe scripts/check_taxonomy_api.py --primary-only --check-qc

   # Stage A: Standalone CPU Dataset Builder (strict q:A/B with solo/song priority)
   .\.venv\Scripts\python.exe kaggle_runner/build_dataset_kernel.py --limit 200 --no-allow-qc --clean-priority
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner/dataset_builder

   # Stage B: Train BioacousticGNN v4.1 on cached dataset (no API key embedded)
   .\.venv\Scripts\python.exe kaggle_runner/build_kernel.py --feature-mode hybrid2d --hidden-channels 72 --head-dim 64 --spec2d-channels 16,36,72,112 --spec2d-keep-freq-res --spec2d-use-deltas --spec2d-use-se --spec2d-se-reduction 8 --branch-aux-weight 0.2 --mel-mixup-alpha 0.4 --mel-mixup-p 0.5 --top-k-avg 3 --dropout 0.25 --weight-decay 1e-3 --edge-drop 0.10 --lr 1.5e-3 --epochs 120 --patience 0 --ema-decay 0.99 --calibrate-prior
   .\.venv\Scripts\kaggle.exe kernels push -p kaggle_runner
   ```

---

## 8. Repository Structure

```text
bioacoustic-gnn/
├── .github/workflows/ci.yml         # GitHub Actions CI: C99 parity + MCU budget + demo-smoke-test
├── LICENSE                          # MIT License
├── README.md / README.en.md         # Documentation (RU / EN)
├── AGENTS.md                        # DSP/ML/MCU invariants and security rules
├── ARCHITECTURE.md                  # ADC streaming pipeline, graph contract & SRAM/Flash spec
├── EXPERIMENTS.md                   # Complete experiment and ablation log (v0.1 -> v4.1)
├── src/
│   ├── taxonomy.py                  # Unified 25-species (5 genera x 5 species) registry
│   ├── data_pipeline.py             # Xeno-canto API v3 (solo/song cascade), 250-8000 Hz filter, top-8 chunks
│   ├── graph_builder.py             # Streaming mel extractor, 16-D peaks, k=5 graph, mel_map uint8
│   ├── model.py                     # BioacousticGNN + MicroSpec2D + SE(r=8)
│   ├── train.py                     # Zero-leakage rec_id split, Audio Mixup, EMA, Top-K avg, prior calib
│   └── edge_profiler.py             # SRAM/Flash/80 MHz profiler + PyG-free NumPy + INT8 PTQ check
├── demo/
│   ├── app.py                       # Gradio CPU app: 25 species, 5 genera, event graph overlay
│   ├── c99_runtime.py               # Thread-safe ctypes wrapper compiling firmware/bgnn_infer.c
│   ├── dsp_bridge.py                # Pure v4.1 DSP bridge (250-8000 Hz, hybrid2d, zero PyTorch)
│   ├── test_demo_smoke.py           # End-to-end HF Space bundle + C99 parity smoke test
│   ├── requirements.txt / packages.txt # CPU Basic deps (zero torch/PyG; gcc + ffmpeg)
│   └── examples/                    # 6 CC-licensed field recordings + CREDITS.md
├── scripts/
│   ├── check_taxonomy_api.py        # Xeno-canto API v3 pre-flight coverage check
│   ├── export_c_header.py           # Pure-stdlib BN-folded INT8 C99 weight header exporter
│   ├── fetch_demo_examples.py       # Fetch open-license (CC BY / CC BY-SA) field samples from Xeno-canto v3
│   ├── build_hf_space.py            # Self-contained hf_space_dist/ packager + leak audit
│   └── visualize_samples.py         # Acoustic event graph overlay plots
├── firmware/
│   ├── bioacoustic_gnn_weights.h    # Exported v4.1 INT8 weights (108,964 B Flash)
│   ├── bgnn_infer.h / bgnn_infer.c  # Zero-malloc ISO C99 inference (bgnn_workspace_t = 113,216 B)
│   └── test_bgnn_infer.c            # GCC/Clang verification harness for SRAM and INT8 logits
├── kaggle_runner/                   # Key-free standalone Kaggle pipeline builders
└── artifacts/                       # v4.1 checkpoint, metrics.json, edge_readiness_report.json & plots
```
