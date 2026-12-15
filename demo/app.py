"""Interactive Gradio CPU demo for BioacousticGNN v4.1 running native ISO C99 INT8."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import gradio as gr
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
SRC_DIR = HERE.parent / "src"
if not (HERE / "taxonomy.py").is_file() and SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from c99_runtime import get_runtime_info, infer_int8  # noqa: E402
from dsp_bridge import (  # noqa: E402
    CHUNK_LEN,
    SR,
    chunk_to_hybrid2d,
    load_and_segment_audio,
    render_graph_spectrogram,
)
from taxonomy import GENERA, GENUS_RUSSIAN, NUM_CLASSES, TAXONOMY  # noqa: E402

_WARMUP_LOCK = threading.Lock()
_WARMED_UP = False
_LOW_CONF_THRESHOLD = 0.45

MCU_BADGE_LINE = (
    "95.9k params | 110.56 KB SRAM | 106.41 KB Flash | 212.93 ms @ 80 MHz"
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exp_vals = np.exp(shifted)
    denom = float(np.sum(exp_vals))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.full(logits.shape, 1.0 / float(len(logits)), dtype=np.float64)
    return exp_vals / denom


def warmup() -> dict[str, Any]:
    """Compile/load C99 runtime and pre-warm librosa/numba JIT before first request."""
    global _WARMED_UP
    with _WARMUP_LOCK:
        info = get_runtime_info()
        if not _WARMED_UP:
            t = np.linspace(0.0, float(CHUNK_LEN) / float(SR), CHUNK_LEN, endpoint=False, dtype=np.float32)
            # Swept 1.5 -> 3.5 kHz synthetic chirp exercises STFT, peak graph, and C99 branches.
            freq = 1500.0 + 2000.0 * (t / 3.0)
            synth = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            graph = chunk_to_hybrid2d(synth)
            infer_int8(
                graph["x"],
                graph["edge_src"],
                graph["edge_dst"],
                graph["edge_attr"],
                graph["mel_map"],
            )
            _WARMED_UP = True
        return info


def _build_taxonomy_markdown() -> str:
    """Format the 25 supported species grouped by 5 genera dynamically from taxonomy.py."""
    lines = [
        "| Genus | Species (5 per genus) |",
        "| :--- | :--- |",
    ]
    for genus_idx, genus in enumerate(GENERA):
        members = [sp for sp in TAXONOMY if sp.genus_idx == genus_idx]
        sp_text = ", ".join(
            f"*{sp.scientific_name}* ({sp.russian_name}{' — rare' if sp.is_rare else ''})"
            for sp in members
        )
        lines.append(f"| **{genus}** ({GENUS_RUSSIAN[genus]}) | {sp_text} |")
    lines.append("")
    lines.append(
        "> **Closed-set disclaimer:** This model always predicts over these **25 target species**. "
        "Recordings of other birds, human speech, or wind/noise trigger a low-confidence warning."
    )
    return "\n".join(lines)


def _discover_example_files() -> list[list[str]]:
    """Discover bundled CC-licensed example recordings under examples/."""
    ex_dir = HERE / "examples"
    if not ex_dir.is_dir():
        return []
    manifest_path = ex_dir / "examples_manifest.json"
    if manifest_path.is_file():
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = []
            for item in entries:
                p = ex_dir / str(item.get("filename", ""))
                if p.is_file():
                    files.append([str(p)])
            if files:
                return files
        except Exception:
            pass
    audio_exts = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    return [
        [str(p)]
        for p in sorted(ex_dir.iterdir())
        if p.is_file() and p.suffix.lower() in audio_exts
    ]


def _empty_telemetry_markdown() -> str:
    return (
        f"**Edge MCU Envelope (`v4.1` C99 INT8):** `{MCU_BADGE_LINE}`  \n"
        "*Upload a recording or click an example below to measure live DSP + C99 INT8 timings.*"
    )


def predict(
    audio_path: str | None,
) -> tuple[str, dict[str, float], dict[str, float], str, Any]:
    """Run streaming DSP + ISO C99 INT8 BioacousticGNN classification on an audio file."""
    if not audio_path:
        return (
            "### Ready\nUpload a bird recording (`.wav`, `.mp3`, `.ogg`, `.flac`), record via microphone, or pick an example.",
            {},
            {},
            _empty_telemetry_markdown(),
            None,
        )

    runtime_info = warmup()

    try:
        t_dsp_start = time.perf_counter()
        seg = load_and_segment_audio(audio_path)
        graphs = [chunk_to_hybrid2d(chunk) for chunk in seg["chunks"]]
        dsp_ms = (time.perf_counter() - t_dsp_start) * 1000.0
    except ValueError as exc:
        return (
            f"### Audio Error\n{exc}",
            {},
            {},
            _empty_telemetry_markdown(),
            None,
        )

    logits_per_chunk: list[np.ndarray] = []
    c99_ms_total = 0.0
    for g in graphs:
        logits_arr, call_ms = infer_int8(
            g["x"],
            g["edge_src"],
            g["edge_dst"],
            g["edge_attr"],
            g["mel_map"],
        )
        logits_per_chunk.append(np.asarray(logits_arr, dtype=np.float32))
        c99_ms_total += float(call_ms)

    mean_logits = np.mean(np.stack(logits_per_chunk, axis=0), axis=0)
    probs = _softmax(mean_logits)

    ranked_indices = np.argsort(probs)[::-1]
    top_idx = int(ranked_indices[0])
    top_sp = TAXONOMY[top_idx]
    top_prob = float(probs[top_idx])

    species_scores = {
        f"{TAXONOMY[int(i)].scientific_name} ({TAXONOMY[int(i)].russian_name})": float(probs[int(i)])
        for i in ranked_indices[:5]
    }

    genus_scores_raw = [0.0] * len(GENERA)
    for sp in TAXONOMY:
        genus_scores_raw[sp.genus_idx] += float(probs[sp.idx])
    genus_order = sorted(range(len(GENERA)), key=lambda gi: genus_scores_raw[gi], reverse=True)
    genus_scores = {
        f"{GENERA[gi]} ({GENUS_RUSSIAN[GENERA[gi]]})": float(genus_scores_raw[gi])
        for gi in genus_order
    }
    top_genus_idx = genus_order[0]
    top_genus_prob = genus_scores_raw[top_genus_idx]

    all_no_peaks = all(bool(g["no_peaks"]) for g in graphs)
    is_silent = bool(seg["is_silent"]) or all_no_peaks
    n_chunks = len(graphs)
    top_chunk_pos = int(seg["top_chunk_pos"])
    top_graph = graphs[top_chunk_pos]
    chunk_start_sec = float(seg["chunk_starts_sec"][top_chunk_pos])

    notes: list[str] = []
    if seg["padded"]:
        notes.append(
            f"clip duration `{seg['orig_duration_sec']:.2f}s < 3.0s` (right zero-padded to 3.0s)"
        )
    elif n_chunks > 1:
        notes.append(
            f"recording-level logit average over `{n_chunks}` active 3s chunks (`Rec Acc 90.35%`)"
        )
    else:
        notes.append(f"`1` active 3s chunk analyzed (duration `{seg['orig_duration_sec']:.1f}s`)")
    note_suffix = " — " + "; ".join(notes) + "."

    if is_silent:
        pad_note = f" ({notes[0]})" if seg["padded"] else ""
        status_md = (
            f"### Silence or Flat Background Detected (`no_peaks`){pad_note}\n"
            "No acoustic event peaks stood `> 15 dB` above the per-band noise floor after "
            "`250-8000 Hz` bandpass filtering. Predictions on silence are uninformative; try a clearer "
            "bird vocalization clip."
        )
        plot_title = f"Chunk @{chunk_start_sec:.1f}s — No Acoustic Peaks (> 15 dB floor)"
    elif top_prob < _LOW_CONF_THRESHOLD:
        status_md = (
            f"### Low Confidence ({top_prob * 100:.1f}%) — Possible Out-of-Distribution Audio\n"
            f"Top candidate: ***{top_sp.scientific_name}*** ({top_sp.russian_name}), "
            f"genus **`{top_sp.genus}`** ({top_genus_prob * 100:.1f}%).  \n"
            f"Confidence is below `45%`: this recording may contain a bird species outside the "
            f"25 trained classes, overlapping chorus, or heavy background noise{note_suffix}"
        )
        plot_title = (
            f"Top-energy 3s chunk (@{chunk_start_sec:.1f}s) — "
            f"Low conf: {top_sp.scientific_name} ({top_prob * 100:.1f}%)"
        )
    else:
        status_md = (
            f"### Predicted: *{top_sp.scientific_name}* ({top_sp.russian_name}) — `{top_prob * 100:.1f}%`\n"
            f"Genus: **`{top_sp.genus}`** ({GENUS_RUSSIAN[top_sp.genus]}, `{top_genus_prob * 100:.1f}%`)"
            f"{note_suffix}"
        )
        plot_title = (
            f"Top-energy 3s chunk (@{chunk_start_sec:.1f}s) — "
            f"{top_sp.scientific_name} ({top_prob * 100:.1f}%)"
        )

    c99_per_chunk = c99_ms_total / float(max(n_chunks, 1))
    telemetry_md = (
        f"**Runtime Timings (CPU, native ISO C99 INT8 without PyTorch):**  \n"
        f"- **DSP + Graph:** `{dsp_ms:.2f} ms` ({n_chunks}/{seg['total_windows']} chunks, "
        f"shown chunk: `{top_graph['num_peaks']}` peaks, `{top_graph['num_edges']}` edges)  \n"
        f"- **C99 INT8 Inference:** `{c99_ms_total:.2f} ms` total "
        f"(`{c99_per_chunk:.2f} ms / chunk`, `bgnn_workspace_t = {runtime_info['workspace_bytes']:,} B`)  \n"
        f"- **Edge MCU `v4.1` Target:** `{MCU_BADGE_LINE}`"
    )

    fig = render_graph_spectrogram(top_graph["mel_db"], top_graph, title=plot_title)
    return status_md, species_scores, genus_scores, telemetry_md, fig


def build_demo() -> gr.Blocks:
    """Create the two-column Gradio Blocks interface."""
    examples = _discover_example_files()

    with gr.Blocks(title="Bioacoustic GNN v4.1 — C99 INT8 Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Bioacoustic GNN (`v4.1`) — ISO C99 INT8 Bird Call Classifier\n"
            "Autonomous Edge MCU dual-branch architecture (**4x GINEConv** over `k=5` acoustic event graphs + "
            "**MicroSpec2D-SE**) running **pure zero-malloc ISO C99 INT8 (`firmware/bgnn_infer.c`) via `ctypes`** "
            "with **zero PyTorch / PyG runtime dependencies**.\n\n"
            f"> **MCU Envelope (`v4.1`):** `{MCU_BADGE_LINE}` | **25 species (5 genera x 5 species)**"
        )

        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Bird Recording (WAV / MP3 / OGG / FLAC, up to 90s)",
                )
                classify_btn = gr.Button("Classify with ISO C99 INT8", variant="primary")
                gr.Markdown(
                    "**How it works:** audio is resampled to `22050 Hz`, filtered (`250-8000 Hz` 4th-order Butterworth "
                    "strictly pre-RMS), segmented into up to `8` energetic 3s chunks, converted to `16`-feature `k=5` peak "
                    "graphs + `[2, 64, 64] uint8` mel maps, and evaluated by `bgnn_infer_int8()`."
                )

                examples_slot = gr.Column()

                with gr.Accordion("Supported 25 Species (5 Genera x 5 Species)", open=False):
                    gr.Markdown(_build_taxonomy_markdown())

            with gr.Column(scale=7):
                status_out = gr.Markdown(
                    "### Ready\nUpload an audio clip or select one of the field examples on the left."
                )
                with gr.Row():
                    species_out = gr.Label(num_top_classes=5, label="Top-5 Species (25-Class Closed Set)")
                    genus_out = gr.Label(num_top_classes=5, label="Genus Probability (5 Genera)")
                telemetry_out = gr.Markdown(_empty_telemetry_markdown())
                plot_out = gr.Plot(label="Mel Spectrogram (250-8000 Hz) & k=5 Acoustic Event Graph")

        all_outputs = [status_out, species_out, genus_out, telemetry_out, plot_out]
        if examples:
            with examples_slot:
                gr.Markdown("### CC-Licensed Field Examples (Xeno-canto `q:A/B`)")
                gr.Examples(
                    examples=examples,
                    inputs=[audio_in],
                    outputs=all_outputs,
                    fn=predict,
                    examples_per_page=6,
                    cache_examples=False,
                    run_on_click=True,
                )

        classify_btn.click(fn=predict, inputs=[audio_in], outputs=all_outputs)
        audio_in.upload(fn=predict, inputs=[audio_in], outputs=all_outputs)
        audio_in.stop_recording(fn=predict, inputs=[audio_in], outputs=all_outputs)
        audio_in.clear(fn=lambda: predict(None), inputs=None, outputs=all_outputs)

    return demo


# Pre-compile C99 shared library and warm up DSP JIT when module is imported/started.
warmup()

if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
