"""Pure NumPy/SciPy/Librosa DSP bridge and spectrogram plotter for BioacousticGNN v4.1.

Reproduces bit-for-bit the three offline/training stages without importing torch or
torch_geometric:
  1. src/data_pipeline.py: mono 22050 Hz load, 4th-order Butterworth 250-8000 Hz
     bandpass strictly BEFORE RMS and 3s sliding chunk selection (top-8).
  2. src/graph_builder.py: 64-bin Slaney mel spectrogram (250-8000 Hz), p20 floor,
     5x5 max filter (> 15 dB), <= 90 peaks, 4 base + 8 dynamic features, k=5 edges,
     and uint8[2, 64, 64] mel_map.
  3. src/train.py (apply_feature_mode="hybrid2d"): 16-column node tensor with centered
     t_rel and sequential dt_prev/dt_next/df_prev/df_next rhythm features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import butter, sosfilt

# --- Audio segmentation invariants (src/data_pipeline.py) ---
SR = 22050
MAX_AUDIO_SEC = 90.0
BANDPASS_LOW_HZ = 250.0
BANDPASS_HIGH_HZ = 8000.0
BANDPASS_ORDER = 4
_BANDPASS_SOS = butter(
    BANDPASS_ORDER,
    [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
    btype="bandpass",
    fs=SR,
    output="sos",
)
CHUNK_SEC = 3.0
OVERLAP_SEC = 1.0
CHUNK_LEN = int(CHUNK_SEC * SR)  # 66150 samples
HOP_LEN = int((CHUNK_SEC - OVERLAP_SEC) * SR)  # 44100 samples
RMS_FRACTION = 0.20
MAX_CHUNKS_PER_REC = 8

# --- Graph & mel invariants (src/graph_builder.py) ---
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
MEL_FMIN = 250.0
MEL_FMAX = 8000.0

PEAK_FILTER_SIZE = (5, 5)
NOISE_MARGIN_DB = 15.0
MIN_MEL_BIN = 0
MAX_PEAKS = 90
KNN_K = 5
BANDWIDTH_DROP_DB = 6.0
DURATION_DROP_DB = 6.0
SLOPE_HALF_WIN = 2
SLOPE_FREQ_RADIUS = 3
NOISE_FLOOR_PERCENTILE = 20.0
MEL_MAP_FRAMES = 64


def _build_harmonic_bin_maps(
    n_mels: int = N_MELS,
    fmin: float = MEL_FMIN,
    fmax: float = MEL_FMAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute nearest mel-bin indices for 2x harmonic and 0.5x subharmonic lookups."""
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)
    harm_2x = np.full(n_mels, -1, dtype=np.int32)
    sub_half = np.full(n_mels, -1, dtype=np.int32)
    for b, freq in enumerate(freqs):
        if freq * 2.0 <= fmax:
            cand = int(np.argmin(np.abs(freqs - freq * 2.0)))
            if cand != b:
                harm_2x[b] = cand
        if freq * 0.5 >= fmin:
            cand = int(np.argmin(np.abs(freqs - freq * 0.5)))
            if cand != b:
                sub_half[b] = cand
    return harm_2x, sub_half


_HARM_2X_BINS, _SUB_HALF_BINS = _build_harmonic_bin_maps()
_MEL_FREQS = librosa.mel_frequencies(n_mels=N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX)


def load_and_segment_audio(audio_path: str | Path) -> dict[str, Any]:
    """Load audio mono@22050 Hz, bandpass 250-8000 Hz pre-RMS, and select up to 8 3s chunks."""
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Audio file is missing or empty: {path}")

    try:
        y, _ = librosa.load(str(path), sr=SR, mono=True, duration=MAX_AUDIO_SEC)
    except Exception as exc:
        raise ValueError(f"Cannot decode audio file '{path.name}': {exc}") from exc

    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size == 0:
        raise ValueError(f"Audio file '{path.name}' contains 0 samples.")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    orig_duration_sec = float(y.size) / float(SR)

    # Strict DSP invariant: apply 250-8000 Hz Butterworth bandpass BEFORE chunking & RMS.
    y = sosfilt(_BANDPASS_SOS, y).astype(np.float32)

    if len(y) < CHUNK_LEN:
        padded = True
        y_pad = np.pad(y, (0, CHUNK_LEN - len(y)), mode="constant").astype(np.float32)
        rms_val = float(np.sqrt(np.mean(y_pad * y_pad)))
        is_silent = rms_val <= 1e-9
        return {
            "chunks": [y_pad],
            "chunk_rms": [rms_val],
            "chunk_starts_sec": [0.0],
            "top_chunk_pos": 0,
            "orig_duration_sec": orig_duration_sec,
            "padded": padded,
            "is_silent": is_silent,
            "total_windows": 1,
        }

    padded = False
    starts = list(range(0, len(y) - CHUNK_LEN + 1, HOP_LEN))
    raw_chunks = [y[i:i + CHUNK_LEN] for i in starts]
    rms = np.array([np.sqrt(np.mean(c ** 2)) for c in raw_chunks], dtype=np.float32)
    rms_max = float(rms.max()) if rms.size > 0 else 0.0

    if rms_max <= 1e-9:
        return {
            "chunks": [raw_chunks[0]],
            "chunk_rms": [0.0],
            "chunk_starts_sec": [0.0],
            "top_chunk_pos": 0,
            "orig_duration_sec": orig_duration_sec,
            "padded": padded,
            "is_silent": True,
            "total_windows": len(raw_chunks),
        }

    threshold = RMS_FRACTION * rms_max
    candidates = [
        (idx, c, float(e))
        for idx, (c, e) in enumerate(zip(raw_chunks, rms))
        if e >= threshold and e > 0.0
    ]
    if not candidates:
        return {
            "chunks": [raw_chunks[0]],
            "chunk_rms": [0.0],
            "chunk_starts_sec": [0.0],
            "top_chunk_pos": 0,
            "orig_duration_sec": orig_duration_sec,
            "padded": padded,
            "is_silent": True,
            "total_windows": len(raw_chunks),
        }

    if len(candidates) > MAX_CHUNKS_PER_REC:
        candidates = sorted(candidates, key=lambda item: item[2], reverse=True)[:MAX_CHUNKS_PER_REC]
        candidates.sort(key=lambda item: item[0])

    chunks = [c for _, c, _ in candidates]
    chunk_rms = [e for _, _, e in candidates]
    chunk_starts_sec = [float(starts[idx]) / float(SR) for idx, _, _ in candidates]
    top_chunk_pos = max(range(len(chunk_rms)), key=lambda idx: chunk_rms[idx])

    return {
        "chunks": chunks,
        "chunk_rms": chunk_rms,
        "chunk_starts_sec": chunk_starts_sec,
        "top_chunk_pos": top_chunk_pos,
        "orig_duration_sec": orig_duration_sec,
        "padded": padded,
        "is_silent": False,
        "total_windows": len(raw_chunks),
    }


def _extract_peaks_with_excess(mel_db: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find top-K local maxima standing out of each mel band's p20 floor, returning excess."""
    band_floor = np.percentile(mel_db, NOISE_FLOOR_PERCENTILE, axis=1, keepdims=True).astype(
        np.float32
    )
    excess = mel_db - band_floor
    local_max = maximum_filter(
        excess,
        size=PEAK_FILTER_SIZE,
        mode="constant",
        cval=-np.inf,
    )
    peak_mask = (excess == local_max) & (excess > NOISE_MARGIN_DB)
    if MIN_MEL_BIN > 0:
        peak_mask[:MIN_MEL_BIN, :] = False

    freq_idx, time_idx = np.where(peak_mask)
    if len(freq_idx) == 0:
        return freq_idx, time_idx, excess

    if len(freq_idx) > MAX_PEAKS:
        energies = excess[freq_idx, time_idx]
        top_order = np.argsort(energies)[::-1][:MAX_PEAKS]
        freq_idx = freq_idx[top_order]
        time_idx = time_idx[top_order]

    # Sort deterministically by (time, frequency) so node indices follow time order.
    chrono_order = np.lexsort((freq_idx, time_idx))
    return freq_idx[chrono_order], time_idx[chrono_order], excess


def _local_bandwidth(col_db: np.ndarray, freq_idx: int) -> float:
    """Compute normalized contiguous spectral width around a peak within -6 dB."""
    cutoff = col_db[freq_idx] - BANDWIDTH_DROP_DB
    low = freq_idx
    while low > 0 and col_db[low - 1] >= cutoff:
        low -= 1

    high = freq_idx
    n_bins = len(col_db)
    while high < n_bins - 1 and col_db[high + 1] >= cutoff:
        high += 1

    return float(high - low + 1) / float(n_bins)


def _local_duration(row_db: np.ndarray, time_idx: int) -> float:
    """Compute normalized contiguous temporal width around a peak within -6 dB."""
    cutoff = row_db[time_idx] - DURATION_DROP_DB
    left = time_idx
    while left > 0 and row_db[left - 1] >= cutoff:
        left -= 1

    right = time_idx
    n_frames = len(row_db)
    while right < n_frames - 1 and row_db[right + 1] >= cutoff:
        right += 1

    return float(right - left + 1) / float(max(n_frames, 1))


def _local_slope(
    mel_db: np.ndarray,
    freq_idx: int,
    time_idx: int,
    half_win: int = SLOPE_HALF_WIN,
    freq_radius: int = SLOPE_FREQ_RADIUS,
) -> float:
    """Estimate local frequency ridge slope df/dt in [-1, 1] directly on mel_db."""
    n_mels, n_frames = mel_db.shape
    t0 = max(0, time_idx - half_win)
    t1 = min(n_frames - 1, time_idx + half_win)
    if t1 - t0 < 1:
        return 0.0

    f0 = max(0, freq_idx - freq_radius)
    f1 = min(n_mels, freq_idx + freq_radius + 1)

    ts = np.arange(t0, t1 + 1, dtype=np.float32)
    ridge_bins = f0 + np.argmax(mel_db[f0:f1, t0:t1 + 1], axis=0).astype(np.float32)

    dt = ts - float(ts.mean())
    denom = float(np.dot(dt, dt))
    if denom <= 1e-8:
        return 0.0
    slope_bins_per_frame = float(np.dot(dt, ridge_bins - float(ridge_bins.mean())) / denom)
    return float(np.clip(slope_bins_per_frame / float(max(freq_radius, 1)), -1.0, 1.0))


def _compute_mel_map_uint8(
    mel_db: np.ndarray,
    excess: np.ndarray,
    out_frames: int = MEL_MAP_FRAMES,
) -> np.ndarray:
    """Compute compressed (2, n_mels, out_frames) uint8 spectro-temporal map for MicroSpec2D."""
    n_mels, n_frames = mel_db.shape
    if n_frames == 0:
        return np.zeros((2, n_mels, out_frames), dtype=np.uint8)

    rel_mel = np.clip((mel_db - float(mel_db.max()) + 70.0) / 70.0, 0.0, 1.0).astype(np.float32)
    ex_norm = np.clip(excess / 60.0, 0.0, 1.0).astype(np.float32)

    ch0 = np.empty((n_mels, out_frames), dtype=np.float32)
    ch1 = np.empty((n_mels, out_frames), dtype=np.float32)
    edges = np.linspace(0, n_frames, out_frames + 1, dtype=np.int32)
    for j in range(out_frames):
        s = min(int(edges[j]), n_frames - 1)
        e = max(s + 1, min(int(edges[j + 1]), n_frames))
        ch0[:, j] = ex_norm[:, s:e].max(axis=1)
        ch1[:, j] = rel_mel[:, s:e].mean(axis=1)

    stacked = np.stack([ch0, ch1], axis=0)
    return np.clip(np.round(stacked * 255.0), 0, 255).astype(np.uint8)


def _build_knn_edges_np(
    coords: np.ndarray,
    k: int = KNN_K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build directed k-NN graph in (normalized_time, normalized_freq) space."""
    num_nodes = coords.shape[0]
    if num_nodes <= 1:
        return (
            np.empty((0,), dtype=np.uint16),
            np.empty((0,), dtype=np.uint16),
            np.empty((0, 3), dtype=np.float32),
        )

    k_eff = min(k, num_nodes - 1)
    diff = coords[None, :, :] - coords[:, None, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)

    nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(num_nodes)[:, None]
    order = np.argsort(dists[row_idx, nn_idx], axis=1)
    nn_idx = nn_idx[row_idx, order]

    src = np.repeat(np.arange(num_nodes), k_eff).astype(np.uint16)
    dst = nn_idx.ravel().astype(np.uint16)

    dt = (coords[dst, 0] - coords[src, 0]).astype(np.float32)
    df = (coords[dst, 1] - coords[src, 1]).astype(np.float32)
    euclidean_dist = np.hypot(dt, df).astype(np.float32)
    edge_attr = np.stack([dt, df, euclidean_dist], axis=1).astype(np.float32)
    return src, dst, edge_attr


def chunk_to_hybrid2d(chunk: np.ndarray) -> dict[str, Any]:
    """Convert a 3-second bandpass-filtered waveform chunk into exact v4.1 hybrid2d inputs."""
    y = np.asarray(chunk, dtype=np.float32).ravel()
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        fmin=MEL_FMIN,
        fmax=MEL_FMAX,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max).astype(np.float32)
    n_mels, n_frames = mel_db.shape

    freq_idx, time_idx, excess = _extract_peaks_with_excess(mel_db)
    mel_map = _compute_mel_map_uint8(mel_db, excess, out_frames=MEL_MAP_FRAMES)

    if len(freq_idx) == 0:
        return {
            "x": np.zeros((1, 16), dtype=np.float32),
            "edge_src": np.empty((0,), dtype=np.uint16),
            "edge_dst": np.empty((0,), dtype=np.uint16),
            "edge_attr": np.empty((0, 3), dtype=np.float32),
            "mel_map": mel_map,
            "mel_db": mel_db,
            "norm_time": np.empty((0,), dtype=np.float32),
            "norm_freq": np.empty((0,), dtype=np.float32),
            "num_peaks": 0,
            "num_edges": 0,
            "no_peaks": True,
        }

    harm_2x_bins, sub_half_bins = (
        (_HARM_2X_BINS, _SUB_HALF_BINS)
        if n_mels == N_MELS
        else _build_harmonic_bin_maps(n_mels=n_mels, fmin=MEL_FMIN, fmax=MEL_FMAX)
    )

    norm_time = time_idx.astype(np.float32) / float(max(n_frames - 1, 1))
    norm_freq = freq_idx.astype(np.float32) / float(n_mels)

    db_min = float(mel_db.min())
    db_max = float(mel_db.max())
    db_span = max(db_max - db_min, 1e-6)
    norm_amp = np.clip((mel_db[freq_idx, time_idx] - db_min) / db_span, 0.0, 1.0).astype(
        np.float32
    )

    n_peaks = len(freq_idx)
    bandwidths = np.empty(n_peaks, dtype=np.float32)
    durations = np.empty(n_peaks, dtype=np.float32)
    slopes = np.empty(n_peaks, dtype=np.float32)
    peak_snrs = np.empty(n_peaks, dtype=np.float32)
    spec_sharp = np.empty(n_peaks, dtype=np.float32)
    spec_asym = np.empty(n_peaks, dtype=np.float32)
    temp_asym = np.empty(n_peaks, dtype=np.float32)
    harm_2x = np.empty(n_peaks, dtype=np.float32)
    sub_half = np.empty(n_peaks, dtype=np.float32)

    for idx_p, (f_raw, t_raw) in enumerate(zip(freq_idx, time_idx)):
        f = int(f_raw)
        t = int(t_raw)
        bandwidths[idx_p] = _local_bandwidth(mel_db[:, t], f)
        durations[idx_p] = _local_duration(mel_db[f, :], t)
        slopes[idx_p] = _local_slope(mel_db, f, t)

        ex_val = float(excess[f, t])
        peak_snrs[idx_p] = float(np.clip(ex_val / 60.0, 0.0, 1.0))

        f_lo = max(0, f - 2)
        f_hi = min(n_mels - 1, f + 2)
        spec_sharp[idx_p] = float(
            np.clip((mel_db[f, t] - 0.5 * (mel_db[f_lo, t] + mel_db[f_hi, t])) / 30.0, 0.0, 1.0)
        )
        spec_asym[idx_p] = float(
            np.clip((mel_db[f_hi, t] - mel_db[f_lo, t]) / 30.0, -1.0, 1.0)
        )

        t_lo = max(0, t - 2)
        t_hi = min(n_frames - 1, t + 2)
        temp_asym[idx_p] = float(
            np.clip((mel_db[f, t_hi] - mel_db[f, t_lo]) / 30.0, -1.0, 1.0)
        )

        denom_ex = max(ex_val, 1.0)
        b2 = int(harm_2x_bins[f])
        harm_2x[idx_p] = float(np.clip(excess[b2, t] / denom_ex, 0.0, 1.0)) if b2 >= 0 else 0.0
        bh = int(sub_half_bins[f])
        sub_half[idx_p] = float(np.clip(excess[bh, t] / denom_ex, 0.0, 1.0)) if bh >= 0 else 0.0

    x_base = np.stack([norm_time, norm_freq, norm_amp, bandwidths], axis=1).astype(np.float32)
    x_dyn = np.stack(
        [durations, slopes, peak_snrs, spec_sharp, spec_asym, temp_asym, harm_2x, sub_half],
        axis=1,
    ).astype(np.float32)

    edge_src, edge_dst, edge_attr = _build_knn_edges_np(x_base[:, :2], k=KNN_K)

    # apply_feature_mode("hybrid2d") from src/train.py lines 203-229
    t_rel = (norm_time - float(norm_time.mean())).astype(np.float32)
    dt_prev = np.zeros_like(norm_time)
    dt_next = np.zeros_like(norm_time)
    df_prev = np.zeros_like(norm_freq)
    df_next = np.zeros_like(norm_freq)
    if n_peaks > 1:
        dt_diff = np.clip(norm_time[1:] - norm_time[:-1], 0.0, 1.0)
        df_diff = np.clip(norm_freq[1:] - norm_freq[:-1], -1.0, 1.0)
        dt_prev[1:] = dt_diff
        dt_next[:-1] = dt_diff
        df_prev[1:] = df_diff
        df_next[:-1] = df_diff

    x_hybrid2d = np.concatenate(
        [
            t_rel[:, None],
            x_base[:, 1:],
            x_dyn,
            dt_prev[:, None],
            dt_next[:, None],
            df_prev[:, None],
            df_next[:, None],
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "x": x_hybrid2d,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_attr": edge_attr,
        "mel_map": mel_map,
        "mel_db": mel_db,
        "norm_time": norm_time,
        "norm_freq": norm_freq,
        "num_peaks": n_peaks,
        "num_edges": int(edge_src.size),
        "no_peaks": False,
    }


def render_graph_spectrogram(
    mel_db: np.ndarray,
    graph_dict: dict[str, Any],
    title: str = "",
) -> Figure:
    """Render mel-spectrogram with overlaid acoustic event nodes and k=5 edges."""
    n_mels, n_frames = mel_db.shape
    fig = Figure(figsize=(10.0, 4.4), dpi=140, facecolor="#0f172a")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#0b1120")

    im = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Power (dB)", color="#e2e8f0", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#cbd5e1", labelsize=8)
    cbar.outline.set_edgecolor("#334155")

    num_peaks = int(graph_dict.get("num_peaks", 0))
    num_edges = int(graph_dict.get("num_edges", 0))

    if not graph_dict.get("no_peaks", True) and num_peaks > 0:
        t_px = graph_dict["norm_time"] * float(max(n_frames - 1, 1))
        f_px = graph_dict["norm_freq"] * float(n_mels)

        if num_edges > 0:
            src = graph_dict["edge_src"]
            dst = graph_dict["edge_dst"]
            segments = np.stack(
                [
                    np.column_stack([t_px[src], f_px[src]]),
                    np.column_stack([t_px[dst], f_px[dst]]),
                ],
                axis=1,
            )
            lines = LineCollection(
                segments,
                colors="#e2e8f0",
                linewidths=0.9,
                alpha=0.42,
                zorder=2,
            )
            ax.add_collection(lines)

        ax.scatter(
            t_px,
            f_px,
            c="#ef4444",
            s=36,
            edgecolors="#ffffff",
            linewidths=0.55,
            zorder=3,
            label=f"Events: {num_peaks} nodes / {num_edges} edges (k={KNN_K})",
        )
        leg = ax.legend(
            loc="upper right",
            framealpha=0.85,
            facecolor="#1e293b",
            edgecolor="#475569",
            fontsize=8.5,
        )
        for text in leg.get_texts():
            text.set_color("#f8fafc")
    else:
        ax.text(
            0.5,
            0.5,
            "No acoustic event peaks above +15 dB floor (silent / flat background)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#f8fafc",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#1e293b", "edgecolor": "#475569", "alpha": 0.9},
        )

    duration_sec = float(n_frames * HOP_LENGTH) / float(SR)
    tick_times = np.linspace(0.0, duration_sec, num=7)
    tick_frames = np.clip(tick_times * SR / HOP_LENGTH, 0.0, float(max(n_frames - 1, 1)))
    ax.set_xticks(tick_frames)
    ax.set_xticklabels([f"{t:.1f}" for t in tick_times])

    mel_freqs = (
        _MEL_FREQS
        if n_mels == N_MELS
        else librosa.mel_frequencies(n_mels=n_mels, fmin=MEL_FMIN, fmax=MEL_FMAX)
    )
    freq_bins = np.linspace(0, n_mels - 1, num=8, dtype=int)
    ax.set_yticks(freq_bins)
    ax.set_yticklabels([f"{int(round(mel_freqs[b]))}" for b in freq_bins])

    ax.set_xlabel("Time (s)", color="#e2e8f0", fontsize=9.5)
    ax.set_ylabel("Frequency (Hz, Mel 250-8000)", color="#e2e8f0", fontsize=9.5)
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    base_title = title.strip() or "Acoustic Event Graph on Mel Spectrogram"
    ax.set_title(
        f"{base_title}  [{num_peaks} peaks, {num_edges} k-NN edges]",
        color="#f8fafc",
        fontsize=10.5,
        pad=8,
    )
    fig.tight_layout()
    return fig
