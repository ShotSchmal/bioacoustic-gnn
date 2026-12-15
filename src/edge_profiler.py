"""MCU Edge Readiness Profiler: SRAM/Flash/80MHz latency audit + PyG-free NumPy & INT8 PTQ check.

Supports:
  --math-only : Pure-stdlib analytical audit (runs without torch/numpy).
  Full mode   : Analytical audit + PyG-free 2-buffer static NumPy verification + INT8 PTQ check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import NUM_CLASSES  # noqa: E402

DEFAULT_REPORT_PATH = ROOT / "artifacts" / "edge_readiness_report.json"

# Fixed NIR MCU hardware envelope
MCU_CLOCK_HZ = 80_000_000
MCU_SRAM_BUDGET_BYTES = 128 * 1024  # 131,072 bytes
MCU_PARAM_BUDGET = 100_000
MCU_LATENCY_BUDGET_MS = 500.0

# Fixed streaming DSP & graph bounds
SR_WORK_HZ = 22_050
CHUNK_SAMPLES = 66_150
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_FRAMES = 130
MAX_PEAKS = 90
KNN_K = 5


def _parse_channels_arg(raw: str) -> tuple[int, int, int, int]:
    parts = [int(v.strip()) for v in raw.split(",") if v.strip()]
    if len(parts) != 4:
        raise ValueError(f"--spec2d-channels must have 4 ints, got: {raw!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _spec2d_analytical_stats(
    use_spec2d: bool,
    spec2d_channels: tuple[int, int, int, int],
    mel_in_channels: int,
    mel_freq_bins: int,
    mel_map_frames: int,
    head_dim: int,
    num_classes: int,
    clf_in_dim: int,
    gnn_emb_bytes: int,
    spec2d_keep_freq_res: bool = False,
    spec2d_use_deltas: bool = False,
    spec2d_use_se: bool = False,
    spec2d_se_reduction: int = 8,
) -> dict:
    """Compute exact parameters, Flash, Phase 2b SRAM, and MACs/vec_ops for MicroSpec2D."""
    if not use_spec2d:
        return {
            "params": 0,
            "folded_weights": 0,
            "folded_biases": 0,
            "out_channels": 0,
            "macs": 0,
            "vec_ops": 0,
            "sram_phase2b_fp32": 0,
            "sram_phase2b_quant": 0,
            "mel_map_bytes": 0,
        }

    c0, c1, c2, c3 = spec2d_channels
    stem_in = mel_in_channels + (2 if spec2d_use_deltas else 0) + 1
    final_f = max(mel_freq_bins // (8 if spec2d_keep_freq_res else 16), 1)
    mel_map_bytes = mel_in_channels * mel_freq_bins * mel_map_frames

    block4_stride = (1, 2) if spec2d_keep_freq_res else (2, 2)
    block_specs = [
        (c0, c1, (2, 2)),
        (c1, c1, (1, 1)),
        (c1, c2, (2, 2)),
        (c2, c2, (1, 1)),
        (c2, c3, block4_stride),
        (c3, c3, (1, 1)),
    ]
    p_stem = stem_in * c0 * 9 + 2 * c0
    p_blocks = sum((ic * 9 + 2 * ic) + (ic * oc + 2 * oc) for ic, oc, _ in block_specs)
    p_pool = 2 * (c3 * final_f + c3) + 2 * (2 * c3)

    se_params = 0
    se_weights = 0
    se_biases = 0
    for ic, oc, (sh, sw) in block_specs:
        if spec2d_use_se and sh == 1 and sw == 1 and ic == oc:
            se_mid = max(oc // spec2d_se_reduction, 8)
            se_params += (oc * se_mid + se_mid) + (se_mid * oc + oc)
            se_weights += oc * se_mid + se_mid * oc
            se_biases += se_mid + oc

    params = p_stem + p_blocks + p_pool + se_params

    folded_weights = (
        stem_in * c0 * 9
        + sum(ic * 9 + ic * oc for ic, oc, _ in block_specs)
        + se_weights
        + 2 * c3 * final_f
    )
    folded_biases = c0 + sum(ic + oc for ic, oc, _ in block_specs) + se_biases + 2 * c3
    out_channels = folded_biases

    h_cur, w_cur = mel_freq_bins // 2, mel_map_frames // 2  # after stride-2 stem
    macs = h_cur * w_cur * stem_in * c0 * 9
    vec_ops = h_cur * w_cur * c0
    for ic, oc, (sh, sw) in block_specs:
        h_cur = max(h_cur // sh, 1)
        w_cur = max(w_cur // sw, 1)
        macs += h_cur * w_cur * (ic * 9 + ic * oc)
        res_ops = oc if (sh == 1 and sw == 1 and ic == oc) else 0
        vec_ops += h_cur * w_cur * (ic + oc + res_ops)
        if spec2d_use_se and sh == 1 and sw == 1 and ic == oc:
            se_mid = max(oc // spec2d_se_reduction, 8)
            macs += oc * se_mid + se_mid * oc
            vec_ops += h_cur * w_cur * oc * 2 + se_mid + oc * 4

    macs += 2 * c3 * final_f
    vec_ops += (2 * c3 * h_cur * w_cur) + (2 * c3)

    # Phase 2b SRAM: ping-pong buffers + saved GNN embedding + classifier scratch
    stem_elems = c0 * (mel_freq_bins // 2) * (mel_map_frames // 2)
    blk0_dw_elems = c0 * (mel_freq_bins // 4) * (mel_map_frames // 4)
    blk1_act_elems = c1 * (mel_freq_bins // 4) * (mel_map_frames // 4)
    clf_scratch = (clf_in_dim + head_dim + num_classes) * 4

    peak_act_fp32 = max(
        mel_map_bytes + stem_elems * 4,
        (stem_elems + blk0_dw_elems) * 4,
        3 * blk1_act_elems * 4,
    )
    peak_act_quant = max(
        mel_map_bytes + stem_elems,
        stem_elems + blk0_dw_elems,
        3 * blk1_act_elems,
    )

    return {
        "params": params,
        "folded_weights": folded_weights,
        "folded_biases": folded_biases,
        "out_channels": out_channels,
        "macs": macs,
        "vec_ops": vec_ops,
        "sram_phase2b_fp32": peak_act_fp32 + gnn_emb_bytes + clf_scratch,
        "sram_phase2b_quant": peak_act_quant + gnn_emb_bytes + clf_scratch,
        "mel_map_bytes": mel_map_bytes,
    }


def compute_analytical_budget(
    in_channels: int = 4,
    edge_dim: int = 3,
    hidden_channels: int = 128,
    num_layers: int = 4,
    num_classes: int = NUM_CLASSES,
    max_peaks: int = MAX_PEAKS,
    knn_k: int = KNN_K,
    head_dim: int | None = None,
    spec_dim: int = 0,
    spec_hidden: int = 64,
    use_spec2d: bool = False,
    spec2d_channels: tuple[int, int, int, int] = (16, 32, 64, 96),
    mel_in_channels: int = 2,
    mel_map_frames: int = 64,
    spec2d_keep_freq_res: bool = False,
    spec2d_use_deltas: bool = False,
    spec2d_use_se: bool = False,
    spec2d_se_reduction: int = 8,
) -> dict:
    """Compute exact parameter counts, Flash footprint, 2-buffer streaming SRAM, and 80 MHz MCU latency."""
    mlp_dim = max(hidden_channels // 2, 16)
    head_dim = head_dim if head_dim is not None else max(hidden_channels // 2, 32)
    eff_spec_hidden = spec_hidden if spec_dim > 0 else 0
    spec2d_out_dim = (2 * spec2d_channels[3]) if use_spec2d else 0
    clf_in_dim = hidden_channels * 2 + eff_spec_hidden + spec2d_out_dim
    max_edges = max_peaks * knn_k
    gnn_emb_bytes = (hidden_channels * 2 + eff_spec_hidden) * 4

    spec2d_stats = _spec2d_analytical_stats(
        use_spec2d=use_spec2d,
        spec2d_channels=tuple(spec2d_channels),
        mel_in_channels=mel_in_channels,
        mel_freq_bins=N_MELS,
        mel_map_frames=mel_map_frames,
        head_dim=head_dim,
        num_classes=num_classes,
        clf_in_dim=clf_in_dim,
        gnn_emb_bytes=gnn_emb_bytes,
        spec2d_keep_freq_res=spec2d_keep_freq_res,
        spec2d_use_deltas=spec2d_use_deltas,
        spec2d_use_se=spec2d_use_se,
        spec2d_se_reduction=spec2d_se_reduction,
    )

    # Deployed trainable parameters (before BN folding; training-only aux heads excluded)
    p_node_enc = (in_channels * hidden_channels + hidden_channels) + (2 * hidden_channels)
    p_edge_lin = edge_dim * hidden_channels + hidden_channels
    p_mlp = (
        (hidden_channels * mlp_dim + mlp_dim)
        + (2 * mlp_dim)
        + (mlp_dim * hidden_channels + hidden_channels)
    )
    p_post_bn = 2 * hidden_channels
    p_eps = 1
    p_per_layer = p_edge_lin + p_mlp + p_post_bn + p_eps
    p_convs = num_layers * p_per_layer
    p_att = (hidden_channels * mlp_dim + mlp_dim) + (mlp_dim * 1 + 1)
    p_spec = (
        (spec_dim * eff_spec_hidden + eff_spec_hidden + 2 * eff_spec_hidden)
        + (eff_spec_hidden * eff_spec_hidden + eff_spec_hidden + 2 * eff_spec_hidden)
        if spec_dim > 0
        else 0
    )
    p_cls = (clf_in_dim * head_dim + head_dim) + (head_dim * num_classes + num_classes)
    deployed_params = p_node_enc + p_convs + p_att + p_spec + spec2d_stats["params"] + p_cls

    # Folded weights/biases stored in Flash after BN fusion
    spec_folded_w = (
        (spec_dim * eff_spec_hidden + eff_spec_hidden * eff_spec_hidden)
        if spec_dim > 0
        else 0
    )
    spec_folded_b = (2 * eff_spec_hidden) if spec_dim > 0 else 0
    folded_weights = (
        in_channels * hidden_channels
        + num_layers * (edge_dim * hidden_channels + hidden_channels * mlp_dim + mlp_dim * hidden_channels)
        + hidden_channels * mlp_dim
        + mlp_dim * 1
        + spec_folded_w
        + spec2d_stats["folded_weights"]
        + clf_in_dim * head_dim
        + head_dim * num_classes
    )
    folded_biases_and_eps = (
        hidden_channels
        + num_layers * (hidden_channels + mlp_dim + hidden_channels + 1)
        + mlp_dim
        + 1
        + spec_folded_b
        + spec2d_stats["folded_biases"]
        + head_dim
        + num_classes
    )
    folded_params_total = folded_weights + folded_biases_and_eps
    flash_fp32_bytes = folded_params_total * 4

    out_channels_total = (
        hidden_channels
        + num_layers * (hidden_channels + mlp_dim + hidden_channels)
        + mlp_dim
        + 1
        + spec_folded_b
        + spec2d_stats["out_channels"]
        + head_dim
        + num_classes
    )
    flash_int8_bytes = folded_weights * 1 + out_channels_total * 4 + folded_biases_and_eps * 4

    # Phase 1 SRAM (streaming DMA DSP -> Graph + optional spec_summary / mel_map, no 3s 48kHz raw buffer)
    dma_ping_pong_bytes = 2 * 1024 * 2  # 4,096 B (48 kHz 16-bit DMA half-buffers)
    decim_and_frame_bytes = 1024 * 4    # 4,096 B (decimated float32 frame window)
    rfft_and_mag_bytes = (N_FFT + (N_FFT // 2 + 1)) * 4  # 6,148 B
    mel_matrix_fp32_bytes = N_MELS * N_FRAMES * 4  # 33,280 B
    mel_matrix_int16_bytes = N_MELS * N_FRAMES * 2  # 16,640 B
    peak_scratch_fp32_bytes = (5 * N_FRAMES + N_FRAMES) * 4  # 3,120 B
    peak_scratch_int16_bytes = (5 * N_FRAMES + N_FRAMES) * 2  # 1,560 B

    graph_fp32_bytes = (
        max_peaks * in_channels * 4
        + 2 * max_edges * 2  # uint16 edge_index
        + max_edges * edge_dim * 4
        + 64
    )
    graph_q15_bytes = (
        max_peaks * in_channels * 2
        + 2 * max_edges * 2
        + max_edges * edge_dim * 2
        + 64
    )
    spec_fp32_bytes = spec_dim * 4
    spec_q15_bytes = spec_dim * 2
    mel_map_bytes = spec2d_stats["mel_map_bytes"]

    sram_phase1_fp32 = (
        dma_ping_pong_bytes
        + decim_and_frame_bytes
        + rfft_and_mag_bytes
        + mel_matrix_fp32_bytes
        + peak_scratch_fp32_bytes
        + graph_fp32_bytes
        + spec_fp32_bytes
        + mel_map_bytes
    )
    sram_phase1_quant = (
        dma_ping_pong_bytes
        + decim_and_frame_bytes
        + rfft_and_mag_bytes
        + mel_matrix_int16_bytes
        + peak_scratch_int16_bytes
        + graph_q15_bytes
        + spec_q15_bytes
        + mel_map_bytes
    )

    # Phase 2a SRAM (Graph -> GNN + optional spec_encoder, holding mel_map_uint8 if use_spec2d)
    gnn_two_buf_fp32 = 2 * max_peaks * hidden_channels * 4  # h[90, H] + work[90, H]
    gnn_scratch_fp32 = (
        hidden_channels * 3  # msg_vec, h_res, temp
        + mlp_dim
        + clf_in_dim  # graph_emb
        + eff_spec_hidden * 2
        + head_dim
        + max_peaks
        + num_classes
    ) * 4
    sram_phase2_fp32 = (
        graph_fp32_bytes + spec_fp32_bytes + mel_map_bytes + gnn_two_buf_fp32 + gnn_scratch_fp32
    )

    gnn_two_buf_int8 = 2 * max_peaks * hidden_channels * 1
    gnn_scratch_int8 = gnn_scratch_fp32
    sram_phase2_quant = (
        graph_q15_bytes + spec_q15_bytes + mel_map_bytes + gnn_two_buf_int8 + gnn_scratch_int8
    )

    sram_phase2b_fp32 = spec2d_stats["sram_phase2b_fp32"]
    sram_phase2b_quant = spec2d_stats["sram_phase2b_quant"]

    peak_sram_fp32_bytes = max(sram_phase1_fp32, sram_phase2_fp32, sram_phase2b_fp32)
    peak_sram_quant_bytes = max(sram_phase1_quant, sram_phase2_quant, sram_phase2b_quant)

    # Compute model @ 80 MHz Cortex-M4F/M33 with FPU (CMSIS-DSP cycle estimates)
    decim_cycles = int(CHUNK_SAMPLES * 16 * 2.5)
    rfft_cycles = N_FRAMES * 52_000
    mel_cycles = N_FRAMES * N_MELS * (12 * 3 + 25)
    peak_knn_cycles = (N_MELS * N_FRAMES * 28) + (max_peaks * max_peaks * 12)
    spec_summary_cycles = (N_MELS * N_FRAMES * 4) if spec_dim > 0 else 0
    mel_map_cycles = (N_MELS * N_FRAMES * 2) if use_spec2d else 0
    mel_delta_cycles = (2 * N_MELS * mel_map_frames) if (use_spec2d and spec2d_use_deltas) else 0
    dsp_cycles = (
        decim_cycles
        + rfft_cycles
        + mel_cycles
        + peak_knn_cycles
        + spec_summary_cycles
        + mel_map_cycles
        + mel_delta_cycles
    )

    macs_node_enc = max_peaks * in_channels * hidden_channels
    macs_edge_lin = num_layers * max_edges * edge_dim * hidden_channels
    macs_mlp = num_layers * max_peaks * (hidden_channels * mlp_dim + mlp_dim * hidden_channels)
    macs_att = max_peaks * (hidden_channels * mlp_dim + mlp_dim * 1 + hidden_channels)
    macs_spec = (spec_dim * eff_spec_hidden + eff_spec_hidden * eff_spec_hidden) if spec_dim > 0 else 0
    macs_cls = (clf_in_dim * head_dim) + (head_dim * num_classes)
    gnn_macs = macs_node_enc + macs_edge_lin + macs_mlp + macs_att + macs_spec + macs_cls
    gnn_vec_ops = num_layers * (max_edges * hidden_channels * 2 + max_peaks * hidden_channels * 3)

    total_nn_macs = gnn_macs + spec2d_stats["macs"]
    total_nn_vec_ops = gnn_vec_ops + spec2d_stats["vec_ops"]
    nn_cycles_fp32 = int(total_nn_macs * 3.0 + total_nn_vec_ops * 1.5)
    nn_cycles_int8 = int(total_nn_macs * 1.2 + total_nn_vec_ops * 1.0)

    total_cycles_fp32 = dsp_cycles + nn_cycles_fp32
    total_cycles_int8 = dsp_cycles + nn_cycles_int8
    mcu_latency_fp32_ms = (total_cycles_fp32 / MCU_CLOCK_HZ) * 1000.0
    mcu_latency_int8_ms = (total_cycles_int8 / MCU_CLOCK_HZ) * 1000.0

    return {
        "hardware_envelope": {
            "mcu_clock_hz": MCU_CLOCK_HZ,
            "sram_budget_bytes": MCU_SRAM_BUDGET_BYTES,
            "sram_budget_kb": round(MCU_SRAM_BUDGET_BYTES / 1024.0, 2),
            "param_budget": MCU_PARAM_BUDGET,
            "latency_budget_ms": MCU_LATENCY_BUDGET_MS,
        },
        "model_architecture": {
            "in_channels": in_channels,
            "edge_dim": edge_dim,
            "hidden_channels": hidden_channels,
            "head_dim": head_dim,
            "spec_dim": spec_dim,
            "spec_hidden": eff_spec_hidden,
            "use_spec2d": use_spec2d,
            "spec2d_channels": list(spec2d_channels) if use_spec2d else [],
            "spec2d_keep_freq_res": spec2d_keep_freq_res,
            "spec2d_use_deltas": spec2d_use_deltas,
            "spec2d_use_se": spec2d_use_se,
            "spec2d_se_reduction": spec2d_se_reduction,
            "num_layers": num_layers,
            "num_classes": num_classes,
            "max_peaks": max_peaks,
            "knn_k": knn_k,
            "deployed_params": deployed_params,
            "folded_params_total": folded_params_total,
            "flash_fp32_kb": round(flash_fp32_bytes / 1024.0, 2),
            "flash_int8_kb": round(flash_int8_bytes / 1024.0, 2),
        },
        "sram_audit_bytes": {
            "phase1_dsp_fp32": sram_phase1_fp32,
            "phase2_gnn_fp32": sram_phase2_fp32,
            "phase2b_spec2d_fp32": sram_phase2b_fp32,
            "peak_fp32_bytes": peak_sram_fp32_bytes,
            "peak_fp32_kb": round(peak_sram_fp32_bytes / 1024.0, 2),
            "phase1_dsp_quant": sram_phase1_quant,
            "phase2_gnn_quant": sram_phase2_quant,
            "phase2b_spec2d_quant": sram_phase2b_quant,
            "peak_quant_bytes": peak_sram_quant_bytes,
            "peak_quant_kb": round(peak_sram_quant_bytes / 1024.0, 2),
        },
        "compute_audit_80mhz": {
            "dsp_cycles": dsp_cycles,
            "dsp_ms": round((dsp_cycles / MCU_CLOCK_HZ) * 1000.0, 2),
            "gnn_macs": gnn_macs,
            "spec2d_macs": spec2d_stats["macs"],
            "total_nn_macs": total_nn_macs,
            "gnn_fp32_ms": round((nn_cycles_fp32 / MCU_CLOCK_HZ) * 1000.0, 2),
            "gnn_int8_ms": round((nn_cycles_int8 / MCU_CLOCK_HZ) * 1000.0, 2),
            "total_fp32_ms": round(mcu_latency_fp32_ms, 2),
            "total_int8_ms": round(mcu_latency_int8_ms, 2),
        },
        "analytical_gates": {
            "params_ok": deployed_params < MCU_PARAM_BUDGET,
            "sram_fp32_ok": peak_sram_fp32_bytes <= MCU_SRAM_BUDGET_BYTES,
            "sram_quant_ok": peak_sram_quant_bytes <= MCU_SRAM_BUDGET_BYTES,
            "latency_fp32_ok": mcu_latency_fp32_ms <= MCU_LATENCY_BUDGET_MS,
            "latency_int8_ok": mcu_latency_int8_ms <= MCU_LATENCY_BUDGET_MS,
        },
    }


def run_pyg_free_and_ptq_verification(
    checkpoint_path: Path,
    dataset_path: Path,
    config_path: Path,
    max_verify_graphs: int = 32,
) -> dict:
    """Verify exact BN-folded PyG-free NumPy static-buffer inference and INT8 PTQ drop."""
    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    from model import BioacousticGNN
    from train import apply_feature_mode, grouped_stratified_split, load_dataset

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    in_channels = int(cfg["in_channels"])
    edge_dim = int(cfg.get("edge_dim", 3))
    hidden_channels = int(cfg.get("hidden_channels", 128))
    head_dim_raw = cfg.get("head_dim")
    head_dim = int(head_dim_raw) if head_dim_raw is not None else None
    spec_dim = int(cfg.get("spec_dim", 0))
    spec_hidden = int(cfg.get("spec_hidden", 64))
    use_spec2d = bool(cfg.get("use_spec2d", False))
    spec2d_channels = tuple(cfg.get("spec2d_channels", (16, 32, 64, 96)))
    mel_in_channels = int(cfg.get("mel_in_channels", 2))
    mel_freq_bins = int(cfg.get("mel_freq_bins", N_MELS))
    spec2d_keep_freq_res = bool(cfg.get("spec2d_keep_freq_res", False))
    spec2d_use_deltas = bool(cfg.get("spec2d_use_deltas", False))
    spec2d_use_se = bool(cfg.get("spec2d_use_se", False))
    spec2d_se_reduction = int(cfg.get("spec2d_se_reduction", 8))
    use_branch_aux = bool(cfg.get("use_branch_aux", False))
    num_layers = int(cfg.get("num_layers", 4))
    num_classes = int(cfg.get("num_classes", NUM_CLASSES))
    feature_mode = str(cfg.get("feature_mode", "base"))
    center_time = bool(cfg.get("center_time", False))
    seed = int(cfg.get("seed", 42))
    num_genera = int(cfg.get("num_genera", 0))

    raw_graphs = load_dataset(dataset_path)
    graphs, _, _, _ = apply_feature_mode(raw_graphs, feature_mode, center_time=center_time)
    _, _, test_data = grouped_stratified_split(graphs, seed=seed)

    model = BioacousticGNN(
        in_channels=in_channels,
        edge_dim=edge_dim,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=float(cfg.get("dropout", 0.3)),
        num_genera=num_genera,
        head_dim=head_dim,
        spec_dim=spec_dim,
        spec_hidden=spec_hidden,
        use_spec2d=use_spec2d,
        spec2d_channels=spec2d_channels,
        mel_in_channels=mel_in_channels,
        mel_freq_bins=mel_freq_bins,
        spec2d_keep_freq_res=spec2d_keep_freq_res,
        spec2d_use_deltas=spec2d_use_deltas,
        spec2d_use_se=spec2d_use_se,
        spec2d_se_reduction=spec2d_se_reduction,
        use_branch_aux=use_branch_aux,
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    def fold_layer_bn(
        layer,
        bn_layer,
        sl: slice | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w = layer.weight.detach().cpu().numpy().astype(np.float32)
        b = (
            layer.bias.detach().cpu().numpy().astype(np.float32)
            if layer.bias is not None
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        gamma = bn_layer.weight.detach().cpu().numpy().astype(np.float32)
        beta = bn_layer.bias.detach().cpu().numpy().astype(np.float32)
        mean = bn_layer.running_mean.detach().cpu().numpy().astype(np.float32)
        var = bn_layer.running_var.detach().cpu().numpy().astype(np.float32)
        if sl is not None:
            gamma, beta, mean, var = gamma[sl], beta[sl], mean[sl], var[sl]
        scale = gamma / np.sqrt(var + float(bn_layer.eps))
        bcast = (-1,) + (1,) * (w.ndim - 1)
        return w * scale.reshape(bcast), (b - mean) * scale + beta

    def extract_linear(lin_layer) -> tuple[np.ndarray, np.ndarray]:
        w = lin_layer.weight.detach().cpu().numpy().astype(np.float32)
        b = (
            lin_layer.bias.detach().cpu().numpy().astype(np.float32)
            if lin_layer.bias is not None
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        return w, b

    folded_params: dict = {}
    folded_params["enc"] = fold_layer_bn(model.node_encoder[0], model.node_encoder[1])

    layers_params = []
    for conv, post_bn in zip(model.convs, model.bns):
        w_e, b_e = extract_linear(conv.lin)
        w_m1, b_m1 = fold_layer_bn(conv.nn[0], conv.nn[1])
        w_m2, b_m2 = fold_layer_bn(conv.nn[3], post_bn)
        eps_val = float(conv.eps.detach().cpu().item())
        layers_params.append((w_e, b_e, w_m1, b_m1, w_m2, b_m2, eps_val))
    folded_params["layers"] = layers_params

    w_att1, b_att1 = extract_linear(model.att_pool.gate_nn[0])
    w_att2, b_att2 = extract_linear(model.att_pool.gate_nn[2])
    folded_params["att"] = (w_att1, b_att1, w_att2, b_att2)

    if model.spec_encoder is not None:
        w_s1, b_s1 = fold_layer_bn(model.spec_encoder[0], model.spec_encoder[1])
        w_s2, b_s2 = fold_layer_bn(model.spec_encoder[4], model.spec_encoder[5])
        folded_params["spec"] = (w_s1, b_s1, w_s2, b_s2)
    else:
        folded_params["spec"] = None

    if model.spec2d_encoder is not None:
        s2d = model.spec2d_encoder
        c3 = s2d.channels[3]
        w_st, b_st = fold_layer_bn(s2d.stem_conv, s2d.stem_bn)
        s2d_blocks = []
        for blk in s2d.blocks:
            w_dw, b_dw = fold_layer_bn(blk.dw, blk.dw_bn)
            w_pw, b_pw = fold_layer_bn(blk.pw, blk.pw_bn)
            stride_pair = (int(blk.dw.stride[0]), int(blk.dw.stride[1]))
            se_tup = (
                (*extract_linear(blk.se_fc1), *extract_linear(blk.se_fc2))
                if (blk.se_fc1 is not None and blk.se_fc2 is not None)
                else None
            )
            s2d_blocks.append((w_dw, b_dw, w_pw, b_pw, stride_pair, blk.use_residual, se_tup))
        w_fm, b_fm = fold_layer_bn(s2d.freq_pool_mean, s2d.out_bn, slice(0, c3))
        w_fx, b_fx = fold_layer_bn(s2d.freq_pool_max, s2d.out_bn, slice(c3, 2 * c3))
        folded_params["spec2d"] = {
            "stem": (w_st, b_st),
            "blocks": s2d_blocks,
            "pool_mean": (w_fm.reshape(c3, -1), b_fm),
            "pool_max": (w_fx.reshape(c3, -1), b_fx),
            "freq_coord": np.linspace(0.0, 1.0, s2d.freq_bins, dtype=np.float32),
            "use_deltas": bool(s2d.use_deltas),
        }
    else:
        folded_params["spec2d"] = None

    w_cls1, b_cls1 = extract_linear(model.classifier[1])
    w_cls2, b_cls2 = extract_linear(model.classifier[4])
    folded_params["cls"] = (w_cls1, b_cls1, w_cls2, b_cls2)

    def quantize_pair(w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w_flat = w.reshape(w.shape[0], -1)
        max_abs = np.max(np.abs(w_flat), axis=1)
        scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        bcast = (-1,) + (1,) * (w.ndim - 1)
        w_q = np.clip(np.round(w / scale.reshape(bcast)), -127, 127).astype(np.int8)
        return w_q, scale, b

    def matvec(w, b, vec, scale=None) -> np.ndarray:
        if scale is None:
            return w @ vec + b
        return (w.astype(np.float32) @ vec) * scale + b

    def conv2d_3x3_relu(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        stride: int,
        scale: np.ndarray | None = None,
    ) -> np.ndarray:
        c_in, h, w_in = x.shape
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        out_h = (h + 2 - 3) // stride + 1
        out_w = (w_in + 2 - 3) // stride + 1
        patches = np.empty((c_in, 3, 3, out_h, out_w), dtype=np.float32)
        for ky in range(3):
            ye = ky + stride * out_h
            for kx in range(3):
                xe = kx + stride * out_w
                patches[:, ky, kx, :, :] = padded[:, ky:ye:stride, kx:xe:stride]
        out = w.astype(np.float32).reshape(w.shape[0], c_in * 9) @ patches.reshape(c_in * 9, out_h * out_w)
        if scale is not None:
            out = out * scale[:, None]
        out = out + b[:, None]
        return np.maximum(out.reshape(w.shape[0], out_h, out_w), 0.0)

    def dwconv2d_3x3_relu(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        stride: int | tuple[int, int],
        scale: np.ndarray | None = None,
    ) -> np.ndarray:
        sh, sw = (stride, stride) if isinstance(stride, int) else stride
        c, h, w_in = x.shape
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        out_h = (h + 2 - 3) // sh + 1
        out_w = (w_in + 2 - 3) // sw + 1
        w_f = w.astype(np.float32).reshape(c, 3, 3)
        out = np.zeros((c, out_h, out_w), dtype=np.float32)
        for ky in range(3):
            ye = ky + sh * out_h
            for kx in range(3):
                xe = kx + sw * out_w
                out += padded[:, ky:ye:sh, kx:xe:sw] * w_f[:, ky, kx, None, None]
        if scale is not None:
            out *= scale[:, None, None]
        out += b[:, None, None]
        return np.maximum(out, 0.0)

    def pwconv2d_1x1_relu(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        scale: np.ndarray | None = None,
    ) -> np.ndarray:
        c_in, h, w_in = x.shape
        out = w.astype(np.float32).reshape(w.shape[0], c_in) @ x.reshape(c_in, h * w_in)
        if scale is not None:
            out = out * scale[:, None]
        out = out + b[:, None]
        return np.maximum(out.reshape(w.shape[0], h, w_in), 0.0)

    def build_quant_params(fp_params: dict) -> dict:
        q_enc_w, q_enc_s, q_enc_b = quantize_pair(*fp_params["enc"])
        q_layers = []
        for w_e, b_e, w_m1, b_m1, w_m2, b_m2, eps_val in fp_params["layers"]:
            qw_e, qs_e, qb_e = quantize_pair(w_e, b_e)
            qw_m1, qs_m1, qb_m1 = quantize_pair(w_m1, b_m1)
            qw_m2, qs_m2, qb_m2 = quantize_pair(w_m2, b_m2)
            q_layers.append((qw_e, qs_e, qb_e, qw_m1, qs_m1, qb_m1, qw_m2, qs_m2, qb_m2, eps_val))
        qw_a1, qs_a1, qb_a1 = quantize_pair(fp_params["att"][0], fp_params["att"][1])
        qw_a2, qs_a2, qb_a2 = quantize_pair(fp_params["att"][2], fp_params["att"][3])
        q_spec = None
        if fp_params["spec"] is not None:
            qw_s1, qs_s1, qb_s1 = quantize_pair(fp_params["spec"][0], fp_params["spec"][1])
            qw_s2, qs_s2, qb_s2 = quantize_pair(fp_params["spec"][2], fp_params["spec"][3])
            q_spec = (qw_s1, qs_s1, qb_s1, qw_s2, qs_s2, qb_s2)
        q_spec2d = None
        if fp_params["spec2d"] is not None:
            s2 = fp_params["spec2d"]
            qw_st, qs_st, qb_st = quantize_pair(*s2["stem"])
            q_blks = []
            for w_dw, b_dw, w_pw, b_pw, st, res, se_tup in s2["blocks"]:
                qw_dw, qs_dw, qb_dw = quantize_pair(w_dw, b_dw)
                qw_pw, qs_pw, qb_pw = quantize_pair(w_pw, b_pw)
                q_se = None
                if se_tup is not None:
                    w_se1, b_se1, w_se2, b_se2 = se_tup
                    qw_se1, qs_se1, qb_se1 = quantize_pair(w_se1, b_se1)
                    qw_se2, qs_se2, qb_se2 = quantize_pair(w_se2, b_se2)
                    q_se = (qw_se1, qs_se1, qb_se1, qw_se2, qs_se2, qb_se2)
                q_blks.append((qw_dw, qs_dw, qb_dw, qw_pw, qs_pw, qb_pw, st, res, q_se))
            qw_fm, qs_fm, qb_fm = quantize_pair(*s2["pool_mean"])
            qw_fx, qs_fx, qb_fx = quantize_pair(*s2["pool_max"])
            q_spec2d = {
                "stem": (qw_st, qs_st, qb_st),
                "blocks": q_blks,
                "pool_mean": (qw_fm, qs_fm, qb_fm),
                "pool_max": (qw_fx, qs_fx, qb_fx),
                "freq_coord": s2["freq_coord"],
                "use_deltas": s2["use_deltas"],
            }
        qw_c1, qs_c1, qb_c1 = quantize_pair(fp_params["cls"][0], fp_params["cls"][1])
        qw_c2, qs_c2, qb_c2 = quantize_pair(fp_params["cls"][2], fp_params["cls"][3])
        return {
            "enc": (q_enc_w, q_enc_s, q_enc_b),
            "layers": q_layers,
            "att": (qw_a1, qs_a1, qb_a1, qw_a2, qs_a2, qb_a2),
            "spec": q_spec,
            "spec2d": q_spec2d,
            "cls": (qw_c1, qs_c1, qb_c1, qw_c2, qs_c2, qb_c2),
        }

    quant_params = build_quant_params(folded_params)

    def numpy_forward_static(
        x_np: np.ndarray,
        ei_np: np.ndarray,
        ea_np: np.ndarray,
        params: dict,
        quantized: bool,
        spec_np: np.ndarray | None = None,
        mel_np: np.ndarray | None = None,
    ) -> np.ndarray:
        """PyG-free 2-buffer static-array forward matching MCU execution."""
        n_nodes = min(int(x_np.shape[0]), MAX_PEAKS)
        n_edges = int(ei_np.shape[1]) if ei_np.size > 0 else 0
        mlp_dim = max(hidden_channels // 2, 16)

        h = np.zeros((MAX_PEAKS, hidden_channels), dtype=np.float32)
        work = np.zeros((MAX_PEAKS, hidden_channels), dtype=np.float32)
        msg_vec = np.zeros((hidden_channels,), dtype=np.float32)
        mlp_buf = np.zeros((mlp_dim,), dtype=np.float32)
        att_logits = np.zeros((MAX_PEAKS,), dtype=np.float32)

        if quantized:
            w_enc, s_enc, b_enc = params["enc"]
        else:
            w_enc, b_enc = params["enc"]
            s_enc = None

        for i in range(n_nodes):
            np.maximum(matvec(w_enc, b_enc, x_np[i], s_enc), 0.0, out=h[i])

        for layer_tup in params["layers"]:
            work[:n_nodes].fill(0.0)
            if quantized:
                qw_e, qs_e, qb_e, qw_m1, qs_m1, qb_m1, qw_m2, qs_m2, qb_m2, eps_val = layer_tup
            else:
                w_e, b_e, w_m1, b_m1, w_m2, b_m2, eps_val = layer_tup

            for e in range(n_edges):
                src = int(ei_np[0, e])
                dst = int(ei_np[1, e])
                if src >= n_nodes or dst >= n_nodes:
                    continue
                if quantized:
                    edge_proj = matvec(qw_e, qb_e, ea_np[e], qs_e)
                else:
                    edge_proj = matvec(w_e, b_e, ea_np[e])
                np.maximum(h[src] + edge_proj, 0.0, out=msg_vec)
                work[dst] += msg_vec

            one_plus_eps = 1.0 + eps_val
            for i in range(n_nodes):
                work[i] += one_plus_eps * h[i]
                if quantized:
                    np.maximum(matvec(qw_m1, qb_m1, work[i], qs_m1), 0.0, out=mlp_buf)
                    h_res = np.maximum(matvec(qw_m2, qb_m2, mlp_buf, qs_m2), 0.0)
                else:
                    np.maximum(matvec(w_m1, b_m1, work[i]), 0.0, out=mlp_buf)
                    h_res = np.maximum(matvec(w_m2, b_m2, mlp_buf), 0.0)
                h[i] += h_res

        if quantized:
            qw_a1, qs_a1, qb_a1, qw_a2, qs_a2, qb_a2 = params["att"]
            for i in range(n_nodes):
                g1 = np.maximum(matvec(qw_a1, qb_a1, h[i], qs_a1), 0.0)
                att_logits[i] = float(matvec(qw_a2, qb_a2, g1, qs_a2)[0])
        else:
            w_a1, b_a1, w_a2, b_a2 = params["att"]
            for i in range(n_nodes):
                g1 = np.maximum(matvec(w_a1, b_a1, h[i]), 0.0)
                att_logits[i] = float(matvec(w_a2, b_a2, g1)[0])

        max_att = float(np.max(att_logits[:n_nodes]))
        att_exp = np.exp(att_logits[:n_nodes] - max_att)
        att_w = att_exp / float(np.sum(att_exp))
        h_att = np.sum(att_w[:, None] * h[:n_nodes], axis=0)
        h_max = np.max(h[:n_nodes], axis=0)
        emb_parts = [h_att, h_max]

        if params["spec"] is not None:
            s_in = (
                spec_np.reshape(-1)
                if spec_np is not None
                else np.zeros((spec_dim,), dtype=np.float32)
            )
            if quantized:
                qw_s1, qs_s1, qb_s1, qw_s2, qs_s2, qb_s2 = params["spec"]
                hs1 = np.maximum(matvec(qw_s1, qb_s1, s_in, qs_s1), 0.0)
                h_spec = np.maximum(matvec(qw_s2, qb_s2, hs1, qs_s2), 0.0)
            else:
                w_s1, b_s1, w_s2, b_s2 = params["spec"]
                hs1 = np.maximum(matvec(w_s1, b_s1, s_in), 0.0)
                h_spec = np.maximum(matvec(w_s2, b_s2, hs1), 0.0)
            emb_parts.append(h_spec)

        if params["spec2d"] is not None:
            s2 = params["spec2d"]
            m_in = (
                mel_np
                if mel_np is not None
                else np.zeros((mel_in_channels, mel_freq_bins, 64), dtype=np.float32)
            )
            fc = np.broadcast_to(s2["freq_coord"][None, :, None], (1, m_in.shape[1], m_in.shape[2]))
            if s2.get("use_deltas", False):
                ch0 = m_in[0:1, :, :]
                dt = np.zeros_like(ch0)
                dt[:, :, 1:] = ch0[:, :, 1:] - ch0[:, :, :-1]
                df = np.zeros_like(ch0)
                df[:, 1:, :] = ch0[:, 1:, :] - ch0[:, :-1, :]
                xm = np.concatenate([m_in, dt, df, fc], axis=0)
            else:
                xm = np.concatenate([m_in, fc], axis=0)

            if quantized:
                qw_st, qs_st, qb_st = s2["stem"]
                xm = conv2d_3x3_relu(xm, qw_st, qb_st, stride=2, scale=qs_st)
                for qw_dw, qs_dw, qb_dw, qw_pw, qs_pw, qb_pw, st, res, q_se in s2["blocks"]:
                    y_blk = dwconv2d_3x3_relu(xm, qw_dw, qb_dw, stride=st, scale=qs_dw)
                    y_blk = pwconv2d_1x1_relu(y_blk, qw_pw, qb_pw, scale=qs_pw)
                    if q_se is not None:
                        qw1, qs1, qb1, qw2, qs2, qb2 = q_se
                        se_vec = np.mean(y_blk, axis=(1, 2))
                        se_h = np.maximum(matvec(qw1, qb1, se_vec, qs1), 0.0)
                        se_logits = np.clip(matvec(qw2, qb2, se_h, qs2), -40.0, 40.0)
                        se_g = 1.0 / (1.0 + np.exp(-se_logits))
                        y_blk = y_blk * se_g[:, None, None]
                    xm = (y_blk + xm) if res else y_blk
                t_mean = np.mean(xm, axis=-1)
                t_max = np.max(xm, axis=-1)
                qw_fm, qs_fm, qb_fm = s2["pool_mean"]
                qw_fx, qs_fx, qb_fx = s2["pool_max"]
                f_mean = np.sum(t_mean * qw_fm.astype(np.float32), axis=1) * qs_fm + qb_fm
                f_max = np.sum(t_max * qw_fx.astype(np.float32), axis=1) * qs_fx + qb_fx
            else:
                w_st, b_st = s2["stem"]
                xm = conv2d_3x3_relu(xm, w_st, b_st, stride=2)
                for w_dw, b_dw, w_pw, b_pw, st, res, se_tup in s2["blocks"]:
                    y_blk = dwconv2d_3x3_relu(xm, w_dw, b_dw, stride=st)
                    y_blk = pwconv2d_1x1_relu(y_blk, w_pw, b_pw)
                    if se_tup is not None:
                        w1, b1, w2, b2 = se_tup
                        se_vec = np.mean(y_blk, axis=(1, 2))
                        se_h = np.maximum(matvec(w1, b1, se_vec), 0.0)
                        se_logits = np.clip(matvec(w2, b2, se_h), -40.0, 40.0)
                        se_g = 1.0 / (1.0 + np.exp(-se_logits))
                        y_blk = y_blk * se_g[:, None, None]
                    xm = (y_blk + xm) if res else y_blk
                t_mean = np.mean(xm, axis=-1)
                t_max = np.max(xm, axis=-1)
                w_fm, b_fm = s2["pool_mean"]
                w_fx, b_fx = s2["pool_max"]
                f_mean = np.sum(t_mean * w_fm, axis=1) + b_fm
                f_max = np.sum(t_max * w_fx, axis=1) + b_fx
            h_spec2d = np.maximum(np.concatenate([f_mean, f_max], axis=0), 0.0)
            emb_parts.append(h_spec2d)

        graph_emb = np.concatenate(emb_parts, axis=0)

        if quantized:
            qw_c1, qs_c1, qb_c1, qw_c2, qs_c2, qb_c2 = params["cls"]
            c1 = np.maximum(matvec(qw_c1, qb_c1, graph_emb, qs_c1), 0.0)
            return matvec(qw_c2, qb_c2, c1, qs_c2)
        w_c1, b_c1, w_c2, b_c2 = params["cls"]
        c1 = np.maximum(matvec(w_c1, b_c1, graph_emb), 0.0)
        return matvec(w_c2, b_c2, c1)

    max_abs_diff = 0.0
    y_true: list[int] = []
    y_pred_torch: list[int] = []
    y_pred_fp32_np: list[int] = []
    y_pred_int8_np: list[int] = []

    with torch.no_grad():
        for idx, g in enumerate(test_data):
            spec_t = getattr(g, "spec_summary", None)
            mel_t = getattr(g, "mel_map", None)
            t_logits = (
                model(
                    g.x,
                    g.edge_index,
                    g.edge_attr,
                    spec_summary=spec_t,
                    mel_map=mel_t,
                )
                .squeeze(0)
                .cpu()
                .numpy()
            )
            x_np = g.x.cpu().numpy().astype(np.float32)
            ei_np = g.edge_index.cpu().numpy().astype(np.int64)
            ea_np = g.edge_attr.cpu().numpy().astype(np.float32)
            spec_np = (
                spec_t.cpu().numpy().astype(np.float32).reshape(-1)
                if spec_t is not None
                else None
            )
            if mel_t is not None:
                m_raw = mel_t.cpu().numpy()
                if m_raw.ndim == 4:
                    m_raw = m_raw[0]
                mel_np = (
                    m_raw.astype(np.float32) * np.float32(1.0 / 255.0)
                    if m_raw.dtype == np.uint8
                    else m_raw.astype(np.float32)
                )
            else:
                mel_np = None

            np_fp32 = numpy_forward_static(
                x_np, ei_np, ea_np, folded_params, quantized=False, spec_np=spec_np, mel_np=mel_np
            )
            np_int8 = numpy_forward_static(
                x_np, ei_np, ea_np, quant_params, quantized=True, spec_np=spec_np, mel_np=mel_np
            )

            if idx < max_verify_graphs or idx == len(test_data) - 1:
                diff = float(np.max(np.abs(t_logits - np_fp32)))
                if diff > max_abs_diff:
                    max_abs_diff = diff

            y_true.append(int(g.y.view(-1)[0].item()))
            y_pred_torch.append(int(np.argmax(t_logits)))
            y_pred_fp32_np.append(int(np.argmax(np_fp32)))
            y_pred_int8_np.append(int(np.argmax(np_int8)))

    labels = list(range(num_classes))
    torch_f1 = float(f1_score(y_true, y_pred_torch, labels=labels, average="macro", zero_division=0))
    fp32_np_f1 = float(f1_score(y_true, y_pred_fp32_np, labels=labels, average="macro", zero_division=0))
    int8_np_f1 = float(f1_score(y_true, y_pred_int8_np, labels=labels, average="macro", zero_division=0))

    return {
        "test_graphs_evaluated": len(test_data),
        "pyg_free_max_abs_diff": round(max_abs_diff, 8),
        "pyg_free_exact_match": bool(max_abs_diff < 1e-5),
        "torch_fp32_macro_f1": round(torch_f1, 4),
        "numpy_fp32_macro_f1": round(fp32_np_f1, 4),
        "numpy_int8_macro_f1": round(int8_np_f1, 4),
        "int8_macro_f1_drop": round(torch_f1 - int8_np_f1, 4),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--math-only", action="store_true", help="Run pure-stdlib analytical MCU audit only")
    ap.add_argument("--in-channels", type=int, default=4, help="Input node channels (for --math-only)")
    ap.add_argument("--hidden-channels", type=int, default=128, help="Hidden channels (for --math-only)")
    ap.add_argument("--head-dim", type=int, default=None, help="Classifier head dimension (for --math-only)")
    ap.add_argument("--spec-dim", type=int, default=0, help="Spectral summary dim (for --math-only)")
    ap.add_argument("--spec-hidden", type=int, default=64, help="Spectral branch hidden dim (for --math-only)")
    ap.add_argument("--use-spec2d", action="store_true", help="Include MicroSpec2D DS-CNN branch (for --math-only)")
    ap.add_argument("--spec2d-channels", type=str, default="16,32,64,96", help="MicroSpec2D channel schedule")
    ap.add_argument("--spec2d-keep-freq-res", action="store_true", help="Keep F_final=8 frequency resolution")
    ap.add_argument("--spec2d-use-deltas", action="store_true", help="Enable delta_t/delta_f input channels")
    ap.add_argument("--spec2d-use-se", action="store_true", help="Enable SE attention in MicroSpec2D blocks")
    ap.add_argument("--spec2d-se-reduction", type=int, default=8, help="SE reduction ratio in MicroSpec2D")
    ap.add_argument("--num-layers", type=int, default=4, help="GINEConv layers (for --math-only)")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "best_model.pt")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "graphs" / "dataset.pt")
    ap.add_argument("--config", type=Path, default=ROOT / "artifacts" / "model_config.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.math_only and args.config.is_file():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        in_ch = int(cfg.get("in_channels", args.in_channels))
        hid = int(cfg.get("hidden_channels", args.hidden_channels))
        nlayers = int(cfg.get("num_layers", args.num_layers))
        head_dim = int(cfg["head_dim"]) if cfg.get("head_dim") is not None else args.head_dim
        spec_dim = int(cfg.get("spec_dim", args.spec_dim))
        spec_hidden = int(cfg.get("spec_hidden", args.spec_hidden))
        use_spec2d = bool(cfg.get("use_spec2d", args.use_spec2d))
        spec2d_channels = tuple(cfg.get("spec2d_channels", (16, 32, 64, 96)))
        mel_in_channels = int(cfg.get("mel_in_channels", 2))
        spec2d_keep_freq_res = bool(cfg.get("spec2d_keep_freq_res", args.spec2d_keep_freq_res))
        spec2d_use_deltas = bool(cfg.get("spec2d_use_deltas", args.spec2d_use_deltas))
        spec2d_use_se = bool(cfg.get("spec2d_use_se", args.spec2d_use_se))
        spec2d_se_reduction = int(cfg.get("spec2d_se_reduction", args.spec2d_se_reduction))
    else:
        in_ch = args.in_channels
        hid = args.hidden_channels
        nlayers = args.num_layers
        head_dim = args.head_dim
        spec_dim = args.spec_dim
        spec_hidden = args.spec_hidden
        use_spec2d = args.use_spec2d
        spec2d_channels = _parse_channels_arg(args.spec2d_channels)
        mel_in_channels = 2
        spec2d_keep_freq_res = args.spec2d_keep_freq_res
        spec2d_use_deltas = args.spec2d_use_deltas
        spec2d_use_se = args.spec2d_use_se
        spec2d_se_reduction = args.spec2d_se_reduction

    report = compute_analytical_budget(
        in_channels=in_ch,
        hidden_channels=hid,
        num_layers=nlayers,
        num_classes=NUM_CLASSES,
        head_dim=head_dim,
        spec_dim=spec_dim,
        spec_hidden=spec_hidden,
        use_spec2d=use_spec2d,
        spec2d_channels=spec2d_channels,
        mel_in_channels=mel_in_channels,
        spec2d_keep_freq_res=spec2d_keep_freq_res,
        spec2d_use_deltas=spec2d_use_deltas,
        spec2d_use_se=spec2d_use_se,
        spec2d_se_reduction=spec2d_se_reduction,
    )

    if not args.math_only:
        if not args.checkpoint.is_file() or not args.dataset.is_file() or not args.config.is_file():
            raise FileNotFoundError(
                "Full edge_profiler requires --checkpoint, --dataset, and --config; "
                "or pass --math-only for analytical MCU budget audit."
            )
        verification = run_pyg_free_and_ptq_verification(
            checkpoint_path=args.checkpoint,
            dataset_path=args.dataset,
            config_path=args.config,
        )
        report["runtime_verification"] = verification
        all_passed = all(report["analytical_gates"].values()) and verification["pyg_free_exact_match"]
    else:
        report["runtime_verification"] = None
        all_passed = all(report["analytical_gates"].values())

    report["all_nir_gates_passed"] = all_passed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    arch = report["model_architecture"]
    sram = report["sram_audit_bytes"]
    comp = report["compute_audit_80mhz"]
    print(
        f"MCU Edge Audit -> Params: {arch['deployed_params']:,} (<100k) | "
        f"Flash fp32/int8: {arch['flash_fp32_kb']}/{arch['flash_int8_kb']} KB | "
        f"Peak SRAM fp32/quant: {sram['peak_fp32_kb']}/{sram['peak_quant_kb']} KB (<=128 KB) | "
        f"Latency @80MHz fp32/int8: {comp['total_fp32_ms']}/{comp['total_int8_ms']} ms (<=500 ms)"
    )
    if report["runtime_verification"] is not None:
        rv = report["runtime_verification"]
        print(
            f"PyG-free NumPy check -> max_abs_diff={rv['pyg_free_max_abs_diff']} "
            f"(match={rv['pyg_free_exact_match']}) | "
            f"Macro F1 fp32={rv['torch_fp32_macro_f1']} / int8={rv['numpy_int8_macro_f1']} "
            f"(drop={rv['int8_macro_f1_drop']})"
        )
    print(f"Saved report -> {args.out} | all_nir_gates_passed={all_passed}")


if __name__ == "__main__":
    main()
