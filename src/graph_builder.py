"""Build PyTorch Geometric acoustic-event graphs + compact spectral maps from 3s WAV chunks."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import re
import sys

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.ndimage import maximum_filter
import soundfile as sf
import torch
from torch_geometric.data import Data

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import DIRNAME_TO_LABEL, TAXONOMY  # noqa: E402

ROOT = SRC_DIR.parent
PROC_DIR = ROOT / "data" / "processed"
GRAPHS_PATH = ROOT / "data" / "graphs" / "dataset.pt"
MANIFEST_PATH = ROOT / "data" / "graphs" / "dataset_manifest.json"

SR = 22050
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
MEL_FMIN = 250.0
MEL_FMAX = 8000.0

PEAK_FILTER_SIZE = (5, 5)
NOISE_MARGIN_DB = 15.0
# On the 250-8000 Hz Slaney mel grid (N_MELS=64), bin 0 starts at 250 Hz (bandpass already
# removes <250 Hz wind/DC rumble). Setting MIN_MEL_BIN=2 (~378 Hz) would clip Strix hoots.
MIN_MEL_BIN = 0
MAX_PEAKS = 90
KNN_K = 5
BANDWIDTH_DROP_DB = 6.0
DURATION_DROP_DB = 6.0
SLOPE_HALF_WIN = 2
SLOPE_FREQ_RADIUS = 3
MAX_CHUNKS_PER_REC = 8
SPEC_SUMMARY_DIM = N_MELS * 2 + 4  # 132
NOISE_FLOOR_PERCENTILE = 20.0
MEL_MAP_FRAMES = 64

log = logging.getLogger("graph_builder")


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


def _compute_mel_db(wav_path: str) -> np.ndarray:
    """Load mono audio at 22050 Hz and compute log-power mel-spectrogram (250-8000 Hz, dB)."""
    y, _ = librosa.load(str(wav_path), sr=SR, mono=True)
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        fmin=MEL_FMIN,
        fmax=MEL_FMAX,
    )
    return librosa.power_to_db(mel_spec, ref=np.max)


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


def _extract_peaks(mel_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find top-K local maxima standing out of each mel band's own noise floor."""
    freq_idx, time_idx, _ = _extract_peaks_with_excess(mel_db)
    return freq_idx, time_idx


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


def _compute_spec_summary(
    mel_db: np.ndarray,
    excess: np.ndarray,
    num_peaks: int,
) -> np.ndarray:
    """Compute compact 132-dim per-chunk spectral/temporal envelope directly from excess."""
    n_mels, n_frames = mel_db.shape
    if n_frames == 0:
        return np.zeros((n_mels * 2 + 4,), dtype=np.float32)

    p90 = np.clip(np.percentile(excess, 90, axis=1) / 60.0, 0.0, 1.0).astype(np.float32)
    pos_excess = np.clip(excess, 0.0, 60.0)
    act_std = np.clip(np.std(pos_excess, axis=1) / 30.0, 0.0, 1.0).astype(np.float32)

    active_frame_ratio = float(np.mean(np.max(excess, axis=0) > NOISE_MARGIN_DB))
    peak_count_norm = float(min(num_peaks, MAX_PEAKS) / float(MAX_PEAKS))

    if n_frames > 1:
        mean_frame_excess = np.mean(pos_excess, axis=0)
        temporal_flux = float(np.clip(np.mean(np.abs(np.diff(mean_frame_excess))) / 10.0, 0.0, 1.0))
    else:
        temporal_flux = 0.0

    band_energy = np.sum(pos_excess, axis=1)
    energy_sum = float(np.sum(band_energy))
    if energy_sum > 1e-6:
        bins = np.arange(n_mels, dtype=np.float32)
        centroid = float(np.sum(bins * band_energy) / (energy_sum * float(n_mels)))
    else:
        centroid = 0.0

    scalars = np.array(
        [active_frame_ratio, peak_count_norm, temporal_flux, centroid],
        dtype=np.float32,
    )
    return np.concatenate([p90, act_std, scalars], axis=0)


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


def _build_knn_edges(
    coords: np.ndarray,
    k: int = KNN_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build directed k-NN graph in (normalized_time, normalized_freq) space."""
    num_nodes = coords.shape[0]
    if num_nodes <= 1:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, 3), dtype=torch.float),
        )

    k_eff = min(k, num_nodes - 1)
    diff = coords[None, :, :] - coords[:, None, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)

    nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(num_nodes)[:, None]
    order = np.argsort(dists[row_idx, nn_idx], axis=1)
    nn_idx = nn_idx[row_idx, order]

    src = np.repeat(np.arange(num_nodes), k_eff)
    dst = nn_idx.ravel()

    dt = coords[dst, 0] - coords[src, 0]
    df = coords[dst, 1] - coords[src, 1]
    euclidean_dist = np.hypot(dt, df)

    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_attr = torch.tensor(
        np.stack([dt, df, euclidean_dist], axis=1),
        dtype=torch.float,
    )
    return edge_index, edge_attr


def extract_rec_id(wav_path: str | Path) -> str:
    """Extract source Xeno-canto recording ID (e.g. 'XC123456') from chunk filename."""
    stem = Path(wav_path).stem
    match = re.match(r"^(XC\d+)", stem, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return stem.rsplit("_", 1)[0]


def _build_graph_from_mel(
    mel_db: np.ndarray,
    label: int,
    rec_id: str | None = None,
    genus_idx: int | None = None,
) -> Data:
    """Convert a precomputed mel-spectrogram (dB) into a PyG Data object."""
    n_mels, n_frames = mel_db.shape
    freq_idx, time_idx, excess = _extract_peaks_with_excess(mel_db)
    harm_2x_bins, sub_half_bins = (
        (_HARM_2X_BINS, _SUB_HALF_BINS)
        if n_mels == N_MELS
        else _build_harmonic_bin_maps(n_mels=n_mels, fmin=MEL_FMIN, fmax=MEL_FMAX)
    )

    if len(freq_idx) == 0:
        x = torch.zeros((1, 4), dtype=torch.float)
        x_dyn = torch.zeros((1, 8), dtype=torch.float)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)
    else:
        norm_time = time_idx.astype(np.float32) / float(max(n_frames - 1, 1))
        # Physical mel-bin normalization anchored to [0, n_mels) -> [0, 1).
        norm_freq = freq_idx.astype(np.float32) / float(n_mels)

        db_min = float(mel_db.min())
        db_max = float(mel_db.max())
        db_span = max(db_max - db_min, 1e-6)
        norm_amp = np.clip(
            (mel_db[freq_idx, time_idx] - db_min) / db_span,
            0.0,
            1.0,
        ).astype(np.float32)

        bandwidths = np.empty(len(freq_idx), dtype=np.float32)
        durations = np.empty(len(freq_idx), dtype=np.float32)
        slopes = np.empty(len(freq_idx), dtype=np.float32)
        peak_snrs = np.empty(len(freq_idx), dtype=np.float32)
        spec_sharp = np.empty(len(freq_idx), dtype=np.float32)
        spec_asym = np.empty(len(freq_idx), dtype=np.float32)
        temp_asym = np.empty(len(freq_idx), dtype=np.float32)
        harm_2x = np.empty(len(freq_idx), dtype=np.float32)
        sub_half = np.empty(len(freq_idx), dtype=np.float32)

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

        x_np = np.stack([norm_time, norm_freq, norm_amp, bandwidths], axis=1)
        x_dyn_np = np.stack(
            [
                durations,
                slopes,
                peak_snrs,
                spec_sharp,
                spec_asym,
                temp_asym,
                harm_2x,
                sub_half,
            ],
            axis=1,
        )
        x = torch.from_numpy(x_np).float()
        x_dyn = torch.from_numpy(x_dyn_np).float()
        edge_index, edge_attr = _build_knn_edges(x_np[:, :2], k=KNN_K)

    spec_summary_np = _compute_spec_summary(mel_db, excess, num_peaks=len(freq_idx))
    spec_summary = torch.from_numpy(spec_summary_np).float().unsqueeze(0)
    mel_map_np = _compute_mel_map_uint8(mel_db, excess, out_frames=MEL_MAP_FRAMES)
    mel_map = torch.from_numpy(mel_map_np).unsqueeze(0)

    resolved_genus = (
        int(genus_idx)
        if genus_idx is not None
        else (TAXONOMY[int(label)].genus_idx if 0 <= int(label) < len(TAXONOMY) else 0)
    )
    y = torch.tensor([int(label)], dtype=torch.long)
    genus = torch.tensor([resolved_genus], dtype=torch.long)
    data = Data(
        x=x,
        x_dyn=x_dyn,
        spec_summary=spec_summary,
        mel_map=mel_map,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        genus=genus,
    )
    if rec_id is not None:
        data.rec_id = rec_id
    return data


def audio_to_graph(wav_path: str, label: int, rec_id: str | None = None) -> Data:
    """Convert a 3-second WAV file into an acoustic-event graph Data object."""
    mel_db = _compute_mel_db(wav_path)
    resolved_rec_id = rec_id if rec_id is not None else extract_rec_id(wav_path)
    return _build_graph_from_mel(mel_db, label=label, rec_id=resolved_rec_id)


def visualize_graph_on_spectrogram(wav_path: str, save_path: str) -> None:
    """Plot mel-spectrogram with overlaid graph nodes (red) and edges (white)."""
    mel_db = _compute_mel_db(wav_path)
    graph = _build_graph_from_mel(mel_db, label=0)
    n_mels, n_frames = mel_db.shape

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    im = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    fig.colorbar(im, ax=ax, label="Power (dB)")

    x_np = graph.x.numpy()
    t_px = x_np[:, 0] * float(max(n_frames - 1, 1))
    f_px = x_np[:, 1] * float(n_mels)

    if graph.edge_index.numel() > 0:
        src = graph.edge_index[0].numpy()
        dst = graph.edge_index[1].numpy()
        segments = np.stack(
            [
                np.column_stack([t_px[src], f_px[src]]),
                np.column_stack([t_px[dst], f_px[dst]]),
            ],
            axis=1,
        )
        lines = LineCollection(
            segments,
            colors="white",
            linewidths=0.9,
            alpha=0.45,
            zorder=2,
        )
        ax.add_collection(lines)

    is_dummy_only = graph.num_nodes == 1 and bool(torch.all(graph.x == 0))
    if not is_dummy_only:
        ax.scatter(
            t_px,
            f_px,
            c="red",
            s=36,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
            label=f"Peaks ({graph.num_nodes})",
        )
        ax.legend(loc="upper right", framealpha=0.8)

    duration_sec = float(n_frames * HOP_LENGTH) / float(SR)
    tick_times = np.linspace(0.0, duration_sec, num=7)
    tick_frames = np.clip(tick_times * SR / HOP_LENGTH, 0, max(n_frames - 1, 1))
    ax.set_xticks(tick_frames)
    ax.set_xticklabels([f"{t:.1f}" for t in tick_times])

    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=MEL_FMIN, fmax=MEL_FMAX)
    freq_bins = np.linspace(0, n_mels - 1, num=8, dtype=int)
    ax.set_yticks(freq_bins)
    ax.set_yticklabels([f"{int(round(mel_freqs[b]))}" for b in freq_bins])

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, mel scale 250-8000)")
    ax.set_title(
        f"Acoustic Event Graph ({Path(wav_path).name}) — "
        f"{graph.num_nodes} nodes, {graph.num_edges} edges"
    )

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _wav_rms(wav_path: Path) -> float:
    """Compute RMS energy of a WAV chunk quickly via soundfile."""
    y, _ = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(y * y)))


def _cap_chunks_per_rec(
    wav_files: list[Path],
    max_chunks_per_rec: int = MAX_CHUNKS_PER_REC,
) -> list[Path]:
    """Keep at most max_chunks_per_rec most energetic (by RMS) chunks per rec_id."""
    grouped: dict[str, list[Path]] = defaultdict(list)
    for wf in wav_files:
        grouped[extract_rec_id(wf)].append(wf)

    selected: list[Path] = []
    for rec_id in sorted(grouped):
        files = grouped[rec_id]
        if len(files) > max_chunks_per_rec:
            scored = sorted(files, key=_wav_rms, reverse=True)[:max_chunks_per_rec]
            files = sorted(scored)
        selected.extend(files)
    return selected


def _safe_audio_to_graph(wav_file: Path, label: int) -> Data | None:
    """Convert one WAV file to Data, logging and returning None on failure."""
    try:
        return audio_to_graph(str(wav_file), label=label)
    except Exception as exc:
        log.error("Failed to process %s: %s", wav_file, exc)
        return None


def build_dataset(
    processed_dir: Path = PROC_DIR,
    output_path: Path = GRAPHS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    max_chunks_per_rec: int = MAX_CHUNKS_PER_REC,
    workers: int = 4,
) -> list[Data]:
    """Convert WAV chunks under data/processed/ into PyG Data graphs + manifest."""
    dataset: list[Data] = []
    per_species_stats: dict[str, dict[str, int | float]] = {}

    if not processed_dir.exists():
        log.warning("Processed directory does not exist: %s", processed_dir)
    else:
        for species_dir in sorted(processed_dir.iterdir()):
            if not species_dir.is_dir():
                continue
            label = DIRNAME_TO_LABEL.get(species_dir.name.lower())
            if label is None:
                log.warning("Skipping unknown species folder: %s", species_dir.name)
                continue

            all_wavs = sorted(species_dir.glob("*.wav"))
            wav_files = _cap_chunks_per_rec(all_wavs, max_chunks_per_rec=max_chunks_per_rec)
            if workers > 1 and len(wav_files) > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    built_raw = list(
                        pool.map(lambda wf: _safe_audio_to_graph(wf, label), wav_files)
                    )
            else:
                built_raw = [_safe_audio_to_graph(wf, label) for wf in wav_files]
            built_graphs = [g for g in built_raw if g is not None]

            dataset.extend(built_graphs)
            unique_recs = len({getattr(g, "rec_id", "") for g in built_graphs})
            mean_nodes = (
                sum(g.num_nodes for g in built_graphs) / len(built_graphs)
                if built_graphs
                else 0.0
            )
            sp_info = TAXONOMY[label]
            per_species_stats[sp_info.scientific_name] = {
                "label": label,
                "genus": sp_info.genus,
                "graphs": len(built_graphs),
                "unique_rec_ids": unique_recs,
                "mean_nodes": round(mean_nodes, 2),
                "raw_wavs_seen": len(all_wavs),
            }
            log.info(
                "%s (label=%d): %d graphs (%d recs) from %d wavs",
                sp_info.scientific_name,
                label,
                len(built_graphs),
                unique_recs,
                len(all_wavs),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)

    total_recs = len({getattr(g, "rec_id", f"g_{i}") for i, g in enumerate(dataset)})
    manifest = {
        "total_graphs": len(dataset),
        "total_unique_rec_ids": total_recs,
        "num_species_present": len(per_species_stats),
        "dsp": {
            "sr_hz": SR,
            "n_mels": N_MELS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "mel_fmin_hz": MEL_FMIN,
            "mel_fmax_hz": MEL_FMAX,
            "min_mel_bin": MIN_MEL_BIN,
            "noise_floor_percentile": NOISE_FLOOR_PERCENTILE,
            "max_peaks": MAX_PEAKS,
            "knn_k": KNN_K,
            "max_chunks_per_rec": max_chunks_per_rec,
            "node_features_base": ["norm_time", "norm_freq", "norm_amp", "local_bandwidth"],
            "node_features_dyn": [
                "local_duration",
                "local_slope",
                "peak_snr",
                "spectral_sharpness",
                "spectral_asym",
                "temporal_asym",
                "harmonic_2x_ratio",
                "subharmonic_half_ratio",
            ],
            "edge_features": ["dt", "df", "euclidean_dist"],
            "spec_summary_dim": SPEC_SUMMARY_DIM,
            "mel_map_shape": [2, N_MELS, MEL_MAP_FRAMES],
            "mel_map_dtype": "uint8",
        },
        "species": per_species_stats,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Saved %d graphs (%d unique rec_ids) to %s", len(dataset), total_recs, output_path)
    return dataset


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    graphs = build_dataset()
    print(f"Total graphs saved: {len(graphs)} -> {GRAPHS_PATH}")
