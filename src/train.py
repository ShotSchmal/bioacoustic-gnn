"""Training, evaluation, and CPU latency benchmark pipeline for 25-species BioacousticGNN."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import WeightedRandomSampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import dropout_edge

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import BioacousticGNN, count_parameters  # noqa: E402
from taxonomy import (  # noqa: E402
    GENERA,
    LABEL_TO_GENUS_IDX,
    NUM_CLASSES,
    NUM_GENERA,
    RARE_SPECIES_INDICES,
    SPECIES,
    short_species_name,
)

ROOT = SRC_DIR.parent
DEFAULT_DATASET_PATH = ROOT / "data" / "graphs" / "dataset.pt"
ARTIFACTS_DIR = ROOT / "artifacts"
LOGS_DIR = ROOT / "logs"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.pt"
MODEL_CONFIG_PATH = ARTIFACTS_DIR / "model_config.json"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = ARTIFACTS_DIR / "training_curves.png"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAIN_LOG_PATH = LOGS_DIR / "train.log"

KNN_K = 5
SIGNED_NODE_COLS = frozenset({5, 8, 9, 14, 15})  # local_slope, spec_asym, temp_asym, df_prev, df_next


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_knn_graph(
    x: torch.Tensor,
    label: int,
    k: int = KNN_K,
    rec_id: str | None = None,
    x_dyn: torch.Tensor | None = None,
    spec_summary: torch.Tensor | None = None,
    mel_map: torch.Tensor | None = None,
    genus_idx: int | None = None,
) -> Data:
    """Construct a directed k-NN Data graph matching ARCHITECTURE.md contract."""
    num_nodes = x.size(0)
    if num_nodes <= 1:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)
    else:
        pos = x[:, :2]  # (normalized_time, normalized_freq)
        diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # [N, N, 2]
        dists = torch.linalg.norm(diff, dim=-1)
        dists.fill_diagonal_(float("inf"))

        k_eff = min(k, num_nodes - 1)
        _, nbrs = torch.topk(dists, k=k_eff, dim=-1, largest=False)
        src = torch.arange(num_nodes, dtype=torch.long).repeat_interleave(k_eff)
        dst = nbrs.reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)

        dt = pos[dst, 0] - pos[src, 0]
        df = pos[dst, 1] - pos[src, 1]
        edist = torch.sqrt(dt * dt + df * df)
        edge_attr = torch.stack([dt, df, edist], dim=-1)

    y = torch.tensor([label], dtype=torch.long)
    resolved_genus = (
        int(genus_idx)
        if genus_idx is not None
        else LABEL_TO_GENUS_IDX.get(int(label), 0)
    )
    genus = torch.tensor([resolved_genus], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, genus=genus)
    if x_dyn is not None:
        data.x_dyn = x_dyn
    if spec_summary is not None:
        data.spec_summary = spec_summary
    if mel_map is not None:
        data.mel_map = mel_map
    if rec_id is not None:
        data.rec_id = rec_id
    return data


def generate_smoke_dataset(
    num_graphs: int = 125,
    k: int = KNN_K,
    seed: int = 42,
) -> list[Data]:
    """Generate synthetic graphs across 25 species with rec_id groups for smoke testing."""
    gen = torch.Generator().manual_seed(seed)
    graphs: list[Data] = []
    for idx in range(num_graphs):
        label = idx % NUM_CLASSES
        rec_num = idx // NUM_CLASSES
        rec_id = f"SMOKE_{label}_{rec_num}"
        num_nodes = int(torch.randint(15, 60, (1,), generator=gen).item())
        x = torch.rand((num_nodes, 4), dtype=torch.float, generator=gen)
        x[:, 0], _ = torch.sort(x[:, 0])
        freq_center = (label + 0.5) / NUM_CLASSES
        x[:, 1] = torch.clamp(0.5 * x[:, 1] + 0.5 * freq_center, 0.0, 1.0)
        x_dyn = torch.rand((num_nodes, 8), dtype=torch.float, generator=gen)
        for col in (1, 4, 5):
            x_dyn[:, col] = x_dyn[:, col] * 2.0 - 1.0
        spec_summary = torch.rand((1, 132), dtype=torch.float, generator=gen)
        mel_map = torch.randint(0, 256, (1, 2, 64, 64), dtype=torch.uint8, generator=gen)
        graphs.append(
            build_knn_graph(
                x,
                label=label,
                k=k,
                rec_id=rec_id,
                x_dyn=x_dyn,
                spec_summary=spec_summary,
                mel_map=mel_map,
            )
        )
    return graphs


def load_dataset(dataset_path: str | Path) -> list[Data]:
    """Load serialized PyG graph dataset from disk."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run graph generation first or pass --smoke-test to verify with synthetic graphs."
        )
    loaded = torch.load(path, weights_only=False)
    if isinstance(loaded, list):
        return loaded
    return list(loaded)


def apply_feature_mode(
    graphs: list[Data],
    feature_mode: str,
    center_time: bool = False,
) -> tuple[list[Data], int, int, bool]:
    """Select base [4], dynamics [12], hybrid [12 + 132], or hybrid2d [16 rhythm + mel_map]."""
    if feature_mode not in {"base", "dynamics", "hybrid", "hybrid2d"}:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    if feature_mode == "base" and not center_time:
        return graphs, 4, 0, False

    transformed: list[Data] = []
    in_channels = 4
    spec_dim = 0
    use_spec2d = feature_mode == "hybrid2d"

    for idx, g in enumerate(graphs):
        gc = g.clone()
        if feature_mode in {"dynamics", "hybrid", "hybrid2d"}:
            if not hasattr(g, "x_dyn") or g.x_dyn is None:
                raise ValueError(
                    f"Graph {idx} lacks x_dyn; rebuild dataset.pt with updated graph_builder.py."
                )

        if feature_mode == "hybrid2d":
            if not hasattr(g, "mel_map") or g.mel_map is None:
                raise ValueError(
                    f"Graph {idx} lacks mel_map; rebuild dataset.pt with graph_builder.py v3.0."
                )
            n_nodes = int(g.x.size(0))
            if n_nodes > 0:
                t = g.x[:, 0]
                f = g.x[:, 1]
                t_rel = t - t.mean()
                dt_prev = torch.zeros_like(t)
                dt_next = torch.zeros_like(t)
                df_prev = torch.zeros_like(f)
                df_next = torch.zeros_like(f)
                if n_nodes > 1:
                    dt_diff = torch.clamp(t[1:] - t[:-1], 0.0, 1.0)
                    df_diff = torch.clamp(f[1:] - f[:-1], -1.0, 1.0)
                    dt_prev[1:] = dt_diff
                    dt_next[:-1] = dt_diff
                    df_prev[1:] = df_diff
                    df_next[:-1] = df_diff
                gc.x = torch.cat(
                    [
                        t_rel.unsqueeze(1),
                        g.x[:, 1:],
                        g.x_dyn,
                        dt_prev.unsqueeze(1),
                        dt_next.unsqueeze(1),
                        df_prev.unsqueeze(1),
                        df_next.unsqueeze(1),
                    ],
                    dim=-1,
                )
            else:
                gc.x = g.x.new_zeros((0, 16))
        else:
            if feature_mode in {"dynamics", "hybrid"}:
                gc.x = torch.cat([g.x, g.x_dyn], dim=-1)
            if feature_mode == "hybrid":
                if not hasattr(g, "spec_summary") or g.spec_summary is None:
                    raise ValueError(
                        f"Graph {idx} lacks spec_summary; rebuild dataset.pt with graph_builder.py v2.0."
                    )
                spec_dim = int(g.spec_summary.size(-1))
            if center_time and gc.x.size(0) > 0:
                gc.x[:, 0] = gc.x[:, 0] - gc.x[:, 0].mean()

        in_channels = int(gc.x.size(-1))
        transformed.append(gc)
    return transformed, in_channels, spec_dim, use_spec2d


def _extract_groups(graphs: list[Data]) -> list[str]:
    """Extract recording IDs from graphs, falling back to per-graph IDs if absent."""
    groups: list[str] = []
    missing = 0
    for idx, g in enumerate(graphs):
        rec_id = getattr(g, "rec_id", None)
        if rec_id is None or str(rec_id).strip() == "":
            groups.append(f"graph_{idx}")
            missing += 1
        else:
            groups.append(str(rec_id))
    if missing > 0:
        print(
            f"WARNING: {missing}/{len(graphs)} graphs lack `rec_id`. "
            "Rebuild dataset.pt with updated graph_builder.py for leak-free group splitting."
        )
    return groups


def grouped_stratified_split(
    graphs: list[Data],
    seed: int,
    test_rec_ratio: float = 0.15,
    val_rec_ratio: float = 0.15,
) -> tuple[list[Data], list[Data], list[Data]]:
    """Split dataset into ~70% Train / ~15% Val / >=15% Test grouped by rec_id per class."""
    groups = _extract_groups(graphs)
    class_rec_indices: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, (g, rec_id) in enumerate(zip(graphs, groups)):
        label = int(g.y.view(-1)[0].item())
        class_rec_indices[label][rec_id].append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for label in sorted(class_rec_indices):
        rec_map = class_rec_indices[label]
        rec_ids = sorted(rec_map.keys())
        rng = random.Random(seed + label * 1009)
        rng.shuffle(rec_ids)

        n_recs = len(rec_ids)
        if n_recs == 1:
            n_test, n_val = 0, 0
        elif n_recs == 2:
            n_test, n_val = 1, 0
        else:
            n_test = max(1, math.ceil(test_rec_ratio * n_recs))
            n_val = max(1, int(round(val_rec_ratio * n_recs)))
            while n_recs - n_test - n_val < 1:
                if n_val > 1:
                    n_val -= 1
                else:
                    n_test -= 1

        test_recs = rec_ids[:n_test]
        val_recs = rec_ids[n_test : n_test + n_val]
        train_recs = rec_ids[n_test + n_val :]

        if n_recs >= 2:
            assert len(test_recs) / n_recs >= test_rec_ratio - 1e-9, (
                f"Class {label} has < {test_rec_ratio:.0%} recordings in Test "
                f"({len(test_recs)}/{n_recs})"
            )

        for r in train_recs:
            train_idx.extend(rec_map[r])
        for r in val_recs:
            val_idx.extend(rec_map[r])
        for r in test_recs:
            test_idx.extend(rec_map[r])

    train_groups = {groups[i] for i in train_idx}
    val_groups = {groups[i] for i in val_idx}
    test_groups = {groups[i] for i in test_idx}
    assert train_groups.isdisjoint(val_groups), "rec_id leak between Train and Val!"
    assert train_groups.isdisjoint(test_groups), "rec_id leak between Train and Test!"
    assert val_groups.isdisjoint(test_groups), "rec_id leak between Val and Test!"

    return (
        [graphs[i] for i in train_idx],
        [graphs[i] for i in val_idx],
        [graphs[i] for i in test_idx],
    )


stratified_split = grouped_stratified_split


def compute_class_weights(
    train_data: list[Data], device: torch.device
) -> torch.Tensor:
    """Compute smoothed sqrt class weights: (max_count / class_count) ** 0.5, mean=1.0."""
    train_labels = np.array(
        [int(g.y.view(-1)[0].item()) for g in train_data], dtype=np.int64
    )
    counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float32)
    max_count = float(counts.max()) if counts.max() > 0 else 1.0
    weights = np.where(
        counts > 0,
        np.sqrt(max_count / np.maximum(counts, 1.0)),
        0.0,
    ).astype(np.float32)
    nonzero = weights > 0
    if np.any(nonzero):
        weights[nonzero] = weights[nonzero] / float(weights[nonzero].mean())
    return torch.tensor(weights, dtype=torch.float, device=device)


def augment_batch(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    jitter_std: float = 0.015,
    edge_drop_p: float = 0.15,
    center_time: bool = False,
    feat_noise_std: float = 0.0,
    node_mask_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply coordinate jitter, feature noise, attribute masking, and edge dropout."""
    x_aug = x.clone()
    if jitter_std > 0.0 and x_aug.numel() > 0:
        noise = (
            torch.randn((x_aug.size(0), 2), device=x_aug.device, dtype=x_aug.dtype)
            * jitter_std
        )
        t_min = -1.0 if center_time else 0.0
        x_aug[:, 0] = torch.clamp(x_aug[:, 0] + noise[:, 0], t_min, 1.0)
        x_aug[:, 1] = torch.clamp(x_aug[:, 1] + noise[:, 1], 0.0, 1.0)

    if feat_noise_std > 0.0 and x_aug.size(0) > 0 and x_aug.size(1) > 2:
        f_noise = (
            torch.randn((x_aug.size(0), x_aug.size(1) - 2), device=x_aug.device, dtype=x_aug.dtype)
            * feat_noise_std
        )
        x_aug[:, 2:] = x_aug[:, 2:] + f_noise
        for col in range(2, x_aug.size(1)):
            lo = -1.0 if col in SIGNED_NODE_COLS else 0.0
            x_aug[:, col] = torch.clamp(x_aug[:, col], lo, 1.0)

    if node_mask_p > 0.0 and x_aug.size(0) > 1 and x_aug.size(1) > 2:
        mask = torch.rand((x_aug.size(0),), device=x_aug.device) < node_mask_p
        if torch.any(mask):
            x_aug[mask, 2:] = 0.0

    if edge_index.numel() > 0:
        if edge_drop_p > 0.0:
            edge_index_aug, _ = dropout_edge(
                edge_index, p=edge_drop_p, force_undirected=False, training=True
            )
        else:
            edge_index_aug = edge_index

        if edge_index_aug.numel() > 0:
            src, dst = edge_index_aug[0], edge_index_aug[1]
            dt = x_aug[dst, 0] - x_aug[src, 0]
            df = x_aug[dst, 1] - x_aug[src, 1]
            edist = torch.sqrt(dt * dt + df * df + 1e-12)
            edge_attr_aug = torch.stack([dt, df, edist], dim=-1)
        else:
            edge_attr_aug = edge_attr.new_empty((0, 3))
    else:
        edge_index_aug, edge_attr_aug = edge_index, edge_attr

    return x_aug, edge_index_aug, edge_attr_aug


def augment_spec_summary(
    spec_summary: torch.Tensor | None,
    max_band_mask: int = 6,
    noise_std: float = 0.02,
    num_masks: int = 1,
    tilt_std: float = 0.0,
) -> torch.Tensor | None:
    """Apply linear mel-band tilt, light noise, and SpecAugment band masking to spec_summary."""
    if spec_summary is None:
        return None
    spec_aug = spec_summary.clone()
    if spec_aug.dim() == 1:
        spec_aug = spec_aug.unsqueeze(0)
    elif spec_aug.dim() == 3 and spec_aug.size(1) == 1:
        spec_aug = spec_aug.squeeze(1)

    bsz = spec_aug.size(0)
    if tilt_std > 0.0 and spec_aug.size(1) >= 128:
        ramp = torch.linspace(
            -1.0, 1.0, 64, device=spec_aug.device, dtype=spec_aug.dtype
        ).unsqueeze(0)
        tilt = torch.empty((bsz, 1), device=spec_aug.device, dtype=spec_aug.dtype).uniform_(
            -tilt_std, tilt_std
        )
        scale = torch.clamp(1.0 + tilt * ramp, 0.5, 1.5)
        spec_aug[:, :64] = torch.clamp(spec_aug[:, :64] * scale, 0.0, 1.0)
        spec_aug[:, 64:128] = torch.clamp(spec_aug[:, 64:128] * scale, 0.0, 1.0)

    if noise_std > 0.0:
        spec_aug = torch.clamp(spec_aug + torch.randn_like(spec_aug) * noise_std, 0.0, 1.0)

    if max_band_mask > 0 and num_masks > 0 and spec_aug.size(1) >= 128:
        for i in range(bsz):
            for _ in range(num_masks):
                width = int(
                    torch.randint(1, max_band_mask + 1, (1,), device=spec_aug.device).item()
                )
                start = int(
                    torch.randint(0, 64 - width + 1, (1,), device=spec_aug.device).item()
                )
                spec_aug[i, start : start + width] = 0.0
                spec_aug[i, 64 + start : 64 + start + width] = 0.0
    return spec_aug


def augment_mel_map(
    mel_map: torch.Tensor | None,
    time_roll_max: int = 16,
    freq_mask_max: int = 8,
    time_mask_max: int = 10,
    num_masks: int = 2,
    tilt_std: float = 0.12,
    noise_std: float = 0.02,
) -> torch.Tensor | None:
    """Apply circular time-roll, spectral tilt, gain jitter, noise, and 2D SpecAugment."""
    if mel_map is None:
        return None
    x = mel_map.unsqueeze(0) if mel_map.dim() == 3 else mel_map
    x = x.float() * (1.0 / 255.0) if x.dtype == torch.uint8 else x.float().clone()

    bsz, _, n_freq, n_time = x.shape
    if time_roll_max > 0 and n_time > 1:
        for i in range(bsz):
            shift = int(
                torch.randint(
                    -time_roll_max, time_roll_max + 1, (1,), device=x.device
                ).item()
            )
            if shift != 0:
                x[i] = torch.roll(x[i], shifts=shift, dims=-1)

    gain = torch.empty((bsz, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.9, 1.1)
    if tilt_std > 0.0 and n_freq > 1:
        ramp = torch.linspace(-1.0, 1.0, n_freq, device=x.device, dtype=x.dtype).view(
            1, 1, n_freq, 1
        )
        tilt = torch.empty((bsz, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(
            -tilt_std, tilt_std
        )
        scale = torch.clamp(1.0 + tilt * ramp, 0.7, 1.3) * gain
    else:
        scale = gain
    x = torch.clamp(x * scale, 0.0, 1.0)

    if noise_std > 0.0:
        x = torch.clamp(x + torch.randn_like(x) * noise_std, 0.0, 1.0)

    if num_masks > 0:
        for i in range(bsz):
            if freq_mask_max > 0 and n_freq > 1:
                w_max = min(freq_mask_max, n_freq)
                for _ in range(num_masks):
                    width = int(torch.randint(1, w_max + 1, (1,), device=x.device).item())
                    start = int(
                        torch.randint(0, n_freq - width + 1, (1,), device=x.device).item()
                    )
                    x[i, :, start : start + width, :] = 0.0
            if time_mask_max > 0 and n_time > 1:
                w_max = min(time_mask_max, n_time)
                for _ in range(num_masks):
                    width = int(torch.randint(1, w_max + 1, (1,), device=x.device).item())
                    start = int(
                        torch.randint(0, n_time - width + 1, (1,), device=x.device).item()
                    )
                    x[i, :, :, start : start + width] = 0.0
    return x


def _batch_genus_targets(batch: Data, y_targets: torch.Tensor) -> torch.Tensor:
    if hasattr(batch, "genus") and batch.genus is not None:
        return batch.genus.view(-1)
    mapped = [LABEL_TO_GENUS_IDX.get(int(lbl), 0) for lbl in y_targets.cpu().tolist()]
    return torch.tensor(mapped, dtype=torch.long, device=y_targets.device)


@torch.no_grad()
def update_ema(
    ema_model: nn.Module,
    model: nn.Module,
    decay: float,
    step: int,
) -> None:
    """Update EMA weights and smooth floating-point BatchNorm buffers with early-step warmup."""
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(eff_decay).add_(p.detach(), alpha=1.0 - eff_decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        if ema_b.is_floating_point():
            ema_b.mul_(eff_decay).add_(b.detach(), alpha=1.0 - eff_decay)
        else:
            ema_b.copy_(b)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    jitter_std: float = 0.015,
    edge_drop_p: float = 0.15,
    genus_aux_weight: float = 0.0,
    center_time: bool = False,
    feat_noise_std: float = 0.0,
    node_mask_p: float = 0.0,
    spec_mask: int = 6,
    spec_noise: float = 0.02,
    spec_num_masks: int = 1,
    spec_tilt: float = 0.0,
    mel_time_roll: int = 16,
    mel_freq_mask: int = 8,
    mel_time_mask: int = 10,
    mel_num_masks: int = 2,
    mel_tilt: float = 0.12,
    mel_noise: float = 0.02,
    branch_aux_weight: float = 0.0,
    mel_mixup_alpha: float = 0.0,
    mel_mixup_p: float = 0.5,
    mixup_alpha: float = 0.0,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.0,
    global_step: int = 0,
) -> tuple[float, float, int]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_genus = genus_aux_weight > 0.0 and getattr(model, "genus_head", None) is not None
    has_spec2d = getattr(model, "spec2d_encoder", None) is not None
    has_branch_aux = (
        branch_aux_weight > 0.0
        and getattr(model, "gnn_aux_head", None) is not None
        and getattr(model, "spec2d_aux_head", None) is not None
    )

    for batch in loader:
        batch = batch.to(device)
        x_aug, edge_index_aug, edge_attr_aug = augment_batch(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            jitter_std=jitter_std,
            edge_drop_p=edge_drop_p,
            center_time=center_time,
            feat_noise_std=feat_noise_std,
            node_mask_p=node_mask_p,
        )
        spec_aug = augment_spec_summary(
            getattr(batch, "spec_summary", None),
            max_band_mask=spec_mask,
            noise_std=spec_noise,
            num_masks=spec_num_masks,
            tilt_std=spec_tilt,
        )
        mel_aug = (
            augment_mel_map(
                getattr(batch, "mel_map", None),
                time_roll_max=mel_time_roll,
                freq_mask_max=mel_freq_mask,
                time_mask_max=mel_time_mask,
                num_masks=mel_num_masks,
                tilt_std=mel_tilt,
                noise_std=mel_noise,
            )
            if has_spec2d
            else None
        )

        optimizer.zero_grad()
        y_targets = batch.y.view(-1)
        use_mixup = mixup_alpha > 0.0 and batch.num_graphs > 1 and not use_genus
        if use_genus:
            logits, genus_logits = model(
                x_aug,
                edge_index_aug,
                edge_attr_aug,
                batch.batch,
                spec_summary=spec_aug,
                mel_map=mel_aug,
                return_genus=True,
            )
            genus_targets = _batch_genus_targets(batch, y_targets)
            loss = criterion(logits, y_targets) + genus_aux_weight * F.cross_entropy(
                genus_logits, genus_targets, label_smoothing=0.05
            )
            acc_targets = y_targets
        elif has_spec2d:
            h_gnn = model._encode_gnn(x_aug, edge_index_aug, edge_attr_aug, batch.batch)
            mel_in_base = (
                mel_aug
                if mel_aug is not None
                else x_aug.new_zeros(
                    (h_gnn.size(0), model.mel_in_channels, model.mel_freq_bins, 64)
                )
            )
            do_mel_mixup = (
                mel_mixup_alpha > 0.0
                and batch.num_graphs > 1
                and mel_aug is not None
                and random.random() < mel_mixup_p
            )
            if do_mel_mixup:
                lam = random.betavariate(mel_mixup_alpha, mel_mixup_alpha)
                perm = torch.randperm(h_gnn.size(0), device=device)
                h_gnn_in = lam * h_gnn + (1.0 - lam) * h_gnn[perm]
                mel_in = lam * mel_in_base + (1.0 - lam) * mel_in_base[perm]
                h_spec2d_in = model._apply_branch_dropout(model.spec2d_encoder(mel_in))
                fused = torch.cat([h_gnn_in, h_spec2d_in], dim=-1)
                logits = model.classifier(fused)
                y_perm = y_targets[perm]
                loss = lam * criterion(logits, y_targets) + (1.0 - lam) * criterion(logits, y_perm)
                if has_branch_aux:
                    g_logits = model.gnn_aux_head(h_gnn_in)
                    s_logits = model.spec2d_aux_head(h_spec2d_in)
                    loss_g = lam * criterion(g_logits, y_targets) + (1.0 - lam) * criterion(
                        g_logits, y_perm
                    )
                    loss_s = lam * criterion(s_logits, y_targets) + (1.0 - lam) * criterion(
                        s_logits, y_perm
                    )
                    loss = loss + branch_aux_weight * (loss_g + loss_s)
                acc_targets = y_targets if lam >= 0.5 else y_perm
            else:
                h_spec2d_in = model._apply_branch_dropout(model.spec2d_encoder(mel_in_base))
                fused = torch.cat([h_gnn, h_spec2d_in], dim=-1)
                logits = model.classifier(fused)
                loss = criterion(logits, y_targets)
                if has_branch_aux:
                    loss = loss + branch_aux_weight * (
                        criterion(model.gnn_aux_head(h_gnn), y_targets)
                        + criterion(model.spec2d_aux_head(h_spec2d_in), y_targets)
                    )
                acc_targets = y_targets
        elif use_mixup:
            graph_emb = model._encode_graph(
                x_aug,
                edge_index_aug,
                edge_attr_aug,
                batch.batch,
                spec_summary=spec_aug,
                mel_map=mel_aug,
            )
            lam = random.betavariate(mixup_alpha, mixup_alpha)
            perm = torch.randperm(graph_emb.size(0), device=device)
            mixed_emb = lam * graph_emb + (1.0 - lam) * graph_emb[perm]
            logits = model.classifier(mixed_emb)
            y_perm = y_targets[perm]
            loss = lam * criterion(logits, y_targets) + (1.0 - lam) * criterion(logits, y_perm)
            acc_targets = y_targets if lam >= 0.5 else y_perm
        else:
            logits = model(
                x_aug,
                edge_index_aug,
                edge_attr_aug,
                batch.batch,
                spec_summary=spec_aug,
                mel_map=mel_aug,
            )
            loss = criterion(logits, y_targets)
            acc_targets = y_targets

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        global_step += 1
        if ema_model is not None and ema_decay > 0.0:
            update_ema(ema_model, model, ema_decay, global_step)

        batch_size = batch.num_graphs
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=-1)
        correct += int((preds == acc_targets).sum().item())
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1), global_step


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    for batch in loader:
        batch = batch.to(device)
        spec_in = getattr(batch, "spec_summary", None)
        mel_in = getattr(batch, "mel_map", None)
        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
            spec_summary=spec_in,
            mel_map=mel_in,
        )
        loss = criterion(logits, batch.y.view(-1))

        total_loss += float(loss.item()) * batch.num_graphs
        preds = logits.argmax(dim=-1).cpu().tolist()
        targets = batch.y.view(-1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets)

    total = max(len(all_targets), 1)
    avg_loss = total_loss / total
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(
        f1_score(
            all_targets,
            all_preds,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0,
        )
    )
    return avg_loss, acc, macro_f1, all_targets, all_preds


@torch.no_grad()
def calibrate_val_prior_bias(
    model: nn.Module,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    """Tune 1-parameter prior bias -tau * log(class_weights) strictly on val_loader."""
    model.eval()
    logits_list: list[torch.Tensor] = []
    targets_list: list[int] = []
    for batch in val_loader:
        batch = batch.to(device)
        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
            spec_summary=getattr(batch, "spec_summary", None),
            mel_map=getattr(batch, "mel_map", None),
        )
        logits_list.append(logits)
        targets_list.extend(batch.y.view(-1).cpu().tolist())

    if not logits_list:
        return 0.0, 0.0, 0.0

    val_logits = torch.cat(logits_list, dim=0)
    log_w = torch.log(class_weights.to(val_logits.device).clamp(min=1e-6)).unsqueeze(0)
    labels = list(range(NUM_CLASSES))

    base_preds = val_logits.argmax(dim=-1).cpu().tolist()
    base_f1 = float(
        f1_score(targets_list, base_preds, labels=labels, average="macro", zero_division=0)
    )
    best_tau = 0.0
    best_f1 = base_f1

    for step_idx in range(1, 31):
        tau = step_idx * 0.05
        adj_preds = (val_logits - tau * log_w).argmax(dim=-1).cpu().tolist()
        f1 = float(
            f1_score(targets_list, adj_preds, labels=labels, average="macro", zero_division=0)
        )
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_tau = tau

    return best_tau, base_f1, best_f1


@torch.no_grad()
def evaluate_recording_level(
    model: nn.Module,
    test_data: list[Data],
    batch_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    """Aggregate chunk softmax probabilities by rec_id for diagnostic recording-level score."""
    model.eval()
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    all_probs: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        spec_in = getattr(batch, "spec_summary", None)
        mel_in = getattr(batch, "mel_map", None)
        logits = model(
            batch.x,
            batch.edge_index,
            batch.edge_attr,
            batch.batch,
            spec_summary=spec_in,
            mel_map=mel_in,
        )
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    if not all_probs:
        return {"recordings": 0, "accuracy": 0.0, "macro_f1": 0.0}

    prob_mat = np.concatenate(all_probs, axis=0)
    rec_probs: dict[str, np.ndarray] = {}
    rec_labels: dict[str, int] = {}
    for idx, g in enumerate(test_data):
        rec_id = str(getattr(g, "rec_id", f"graph_{idx}"))
        lbl = int(g.y.view(-1)[0].item())
        if rec_id not in rec_probs:
            rec_probs[rec_id] = prob_mat[idx].copy()
            rec_labels[rec_id] = lbl
        else:
            rec_probs[rec_id] += prob_mat[idx]

    y_true = [rec_labels[r] for r in sorted(rec_probs)]
    y_pred = [int(np.argmax(rec_probs[r])) for r in sorted(rec_probs)]
    return {
        "recordings": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(
            float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=list(range(NUM_CLASSES)),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
    }


def compute_hierarchical_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Compute genus-level Macro F1 and intra-genus vs inter-genus error breakdown."""
    g_true = [LABEL_TO_GENUS_IDX[y] for y in y_true]
    g_pred = [LABEL_TO_GENUS_IDX[y] for y in y_pred]

    genus_acc = float(accuracy_score(g_true, g_pred))
    genus_macro_f1 = float(
        f1_score(
            g_true,
            g_pred,
            labels=list(range(NUM_GENERA)),
            average="macro",
            zero_division=0,
        )
    )
    genus_report_dict = classification_report(
        g_true,
        g_pred,
        labels=list(range(NUM_GENERA)),
        target_names=list(GENERA),
        output_dict=True,
        zero_division=0,
    )
    genus_report_text = classification_report(
        g_true,
        g_pred,
        labels=list(range(NUM_GENERA)),
        target_names=list(GENERA),
        digits=4,
        zero_division=0,
    )

    total_errors = sum(1 for yt, yp in zip(y_true, y_pred) if yt != yp)
    intra_genus_errors = sum(
        1
        for yt, yp, gt, gp in zip(y_true, y_pred, g_true, g_pred)
        if yt != yp and gt == gp
    )
    inter_genus_errors = total_errors - intra_genus_errors
    intra_ratio = (intra_genus_errors / total_errors) if total_errors > 0 else 0.0

    return {
        "genus_accuracy": round(genus_acc, 4),
        "genus_macro_f1": round(genus_macro_f1, 4),
        "total_test_samples": len(y_true),
        "total_errors": total_errors,
        "intra_genus_errors": intra_genus_errors,
        "inter_genus_errors": inter_genus_errors,
        "intra_genus_error_ratio": round(intra_ratio, 4),
        "genus_report_dict": genus_report_dict,
        "genus_report_text": genus_report_text,
    }


def save_confusion_matrix(
    y_true: list[int], y_pred: list[int], out_path: Path
) -> None:
    """Plot and save 25x25 confusion matrix grouped into 5 genus blocks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    short_labels = [short_species_name(s) for s in SPECIES]

    fig, ax = plt.subplots(figsize=(16, 14), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = int(cm[i, j])
            if val > 0 or i == j:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > thresh else "black",
                )

    for boundary in (4.5, 9.5, 14.5, 19.5):
        ax.axhline(boundary, color="#d62728", linewidth=1.3, linestyle="--", alpha=0.8)
        ax.axvline(boundary, color="#d62728", linewidth=1.3, linestyle="--", alpha=0.8)

    for g_idx, g_name in enumerate(GENERA):
        center = g_idx * 5 + 2
        ax.text(
            center,
            -0.9,
            g_name,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xlabel("Predicted Species (grouped by Genus)", fontsize=10)
    ax.set_ylabel("True Species (grouped by Genus)", fontsize=10)
    ax.set_title("BioacousticGNN 25-Species Confusion Matrix", fontsize=12, pad=36)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    """Plot and save training/validation loss and accuracy/F1 curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    ax1.plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", linewidth=1.8)
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc", linewidth=1.8)
    ax2.plot(epochs, history["val_acc"], label="Val Acc", linewidth=1.8)
    ax2.plot(epochs, history["val_f1"], label="Val Macro F1", linewidth=1.8, linestyle="--")
    ax2.axhline(0.90, color="green", linestyle=":", linewidth=1.2, label="Target F1 (0.90)")
    ax2.set_title("Accuracy & Macro F1 Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def benchmark_cpu_inference(
    model: nn.Module,
    graphs: list[Data],
    warmup_runs: int = 20,
    bench_runs: int = 100,
) -> tuple[float, float]:
    """Measure average and p95 single-graph inference latency on CPU in milliseconds."""
    cpu_model = model.to("cpu")
    cpu_model.eval()
    cpu_graphs = [g.clone().to("cpu") for g in graphs]

    for i in range(warmup_runs):
        g = cpu_graphs[i % len(cpu_graphs)]
        _ = cpu_model(
            g.x,
            g.edge_index,
            g.edge_attr,
            spec_summary=getattr(g, "spec_summary", None),
            mel_map=getattr(g, "mel_map", None),
        )

    latencies_ms: list[float] = []
    for i in range(bench_runs):
        g = cpu_graphs[i % len(cpu_graphs)]
        t0 = time.perf_counter()
        _ = cpu_model(
            g.x,
            g.edge_index,
            g.edge_attr,
            spec_summary=getattr(g, "spec_summary", None),
            mel_map=getattr(g, "mel_map", None),
        )
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    print(
        f"\nCPU Single-Graph Inference Benchmark ({bench_runs} runs): "
        f"mean = {mean_ms:.3f} ms, p95 = {p95_ms:.3f} ms (target < 500.0 ms)"
    )
    if mean_ms >= 500.0:
        raise RuntimeError(f"CPU inference latency {mean_ms:.3f} ms exceeds 500 ms target!")
    return mean_ms, p95_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to PyG dataset .pt file",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate 125 synthetic graphs (25 species) and run full pipeline",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["base", "dynamics", "hybrid", "hybrid2d"],
        default="base",
        help="Node/spectral features: base (4), dynamics (12), hybrid (+132 spec), hybrid2d (16 rhythm + mel_map)",
    )
    parser.add_argument(
        "--genus-aux-weight",
        type=float,
        default=0.0,
        help="Optional training-only auxiliary genus loss weight (0.0 = disabled)",
    )
    parser.add_argument("--epochs", type=int, default=120, help="Max training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Linear LR warmup epochs before cosine decay")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (0 disables)")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--hidden-channels", type=int, default=128, help="GNN hidden dimension")
    parser.add_argument("--head-dim", type=int, default=None, help="Classifier head hidden dimension")
    parser.add_argument("--spec-hidden", type=int, default=64, help="Spectral branch hidden dim")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of GINEConv blocks")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout probability")
    parser.add_argument("--jitter-std", type=float, default=0.015, help="Std of (t, f) jitter")
    parser.add_argument("--edge-drop", type=float, default=0.15, help="Edge dropout probability")
    parser.add_argument(
        "--center-time",
        action="store_true",
        help="Center normalized peak time per graph for shift invariance",
    )
    parser.add_argument(
        "--feat-noise",
        type=float,
        default=0.0,
        help="Gaussian noise std on non-coordinate node attributes during training",
    )
    parser.add_argument(
        "--node-mask",
        type=float,
        default=0.0,
        help="Probability of masking non-coordinate node attributes during training",
    )
    parser.add_argument(
        "--spec-mask",
        type=int,
        default=6,
        help="Max contiguous mel bands masked in spec_summary during training",
    )
    parser.add_argument(
        "--spec-noise",
        type=float,
        default=0.02,
        help="Gaussian noise std on spec_summary during training",
    )
    parser.add_argument(
        "--spec-num-masks",
        type=int,
        default=1,
        help="Number of mel-band masks per chunk in spec_summary augmentation",
    )
    parser.add_argument(
        "--spec-tilt",
        type=float,
        default=0.0,
        help="Max relative linear spectral tilt amplitude across mel bands during training",
    )
    parser.add_argument(
        "--spec-drop",
        type=float,
        default=0.0,
        help="Per-sample inverted dropout probability on spectral branch during training",
    )
    parser.add_argument("--mel-time-roll", type=int, default=16, help="Max circular time-roll frames on mel_map")
    parser.add_argument("--mel-freq-mask", type=int, default=8, help="Max mel-band mask width on mel_map")
    parser.add_argument("--mel-time-mask", type=int, default=10, help="Max time-frame mask width on mel_map")
    parser.add_argument("--mel-num-masks", type=int, default=2, help="Number of F/T masks on mel_map")
    parser.add_argument("--mel-tilt", type=float, default=0.12, help="Max spectral tilt on mel_map")
    parser.add_argument("--mel-noise", type=float, default=0.02, help="Gaussian noise std on mel_map")
    parser.add_argument(
        "--spec2d-channels",
        type=str,
        default="16,32,64,96",
        help="Comma-separated 4 stage channel counts for MicroSpec2D",
    )
    parser.add_argument(
        "--spec2d-keep-freq-res",
        action="store_true",
        help="Keep F_final=8 frequency resolution in MicroSpec2D stage 4",
    )
    parser.add_argument(
        "--spec2d-use-deltas",
        action="store_true",
        help="Append on-the-fly delta_t and delta_f channels to MicroSpec2D input",
    )
    parser.add_argument(
        "--spec2d-use-se",
        action="store_true",
        help="Enable lightweight Squeeze-and-Excitation channel attention in MicroSpec2D",
    )
    parser.add_argument(
        "--spec2d-se-reduction",
        type=int,
        default=8,
        help="Squeeze-and-Excitation channel reduction ratio in MicroSpec2D",
    )
    parser.add_argument(
        "--oversample-pow",
        type=float,
        default=0.0,
        help="WeightedRandomSampler power (max_count/count)**p for training batches (0 disables)",
    )
    parser.add_argument(
        "--top-k-avg",
        type=int,
        default=0,
        help="Average top-K validation checkpoints at end of training (<=1 disables)",
    )
    parser.add_argument(
        "--branch-aux-weight",
        type=float,
        default=0.0,
        help="Training-only auxiliary loss weight on GNN and Spec2D heads (0 disables)",
    )
    parser.add_argument(
        "--mel-mixup-alpha",
        type=float,
        default=0.0,
        help="Beta alpha for input-space mel_map + GNN-emb mixup (0 disables)",
    )
    parser.add_argument(
        "--mel-mixup-p",
        type=float,
        default=0.5,
        help="Probability of applying mel+GNN mixup per batch",
    )
    parser.add_argument(
        "--calibrate-prior",
        action="store_true",
        help="Tune 1-parameter prior logit bias on validation set and fold into classifier bias",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="Beta distribution alpha for Manifold Mixup on fused graph embeddings (0 disables)",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Exponential moving average decay for evaluation/saved weights (0 disables)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        args.genus_aux_weight > 0.0
        and args.feature_mode == "hybrid2d"
        and (args.mel_mixup_alpha > 0.0 or args.branch_aux_weight > 0.0)
    ):
        raise ValueError(
            "--genus-aux-weight > 0 cannot be combined with --mel-mixup-alpha > 0 or "
            "--branch-aux-weight > 0 in hybrid2d mode (mutually exclusive training branches)."
        )
    set_seed(args.seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        print("[SMOKE TEST] Generating 125 synthetic graphs across 25 species...")
        raw_graphs = generate_smoke_dataset(num_graphs=125, k=KNN_K, seed=args.seed)
        epochs = min(args.epochs, 10) if args.epochs == 120 else args.epochs
    else:
        raw_graphs = load_dataset(args.dataset)
        epochs = args.epochs

    graphs, in_channels, spec_dim, use_spec2d = apply_feature_mode(
        raw_graphs, args.feature_mode, center_time=args.center_time
    )
    center_time_eff = args.center_time or (args.feature_mode == "hybrid2d")
    train_data, val_data, test_data = grouped_stratified_split(graphs, seed=args.seed)
    n_train_recs = len({getattr(g, "rec_id", i) for i, g in enumerate(train_data)})
    n_val_recs = len({getattr(g, "rec_id", i) for i, g in enumerate(val_data)})
    n_test_recs = len({getattr(g, "rec_id", i) for i, g in enumerate(test_data)})
    print(
        f"Dataset loaded: {len(graphs)} graphs (feature_mode={args.feature_mode}, "
        f"center_time={center_time_eff}, in_channels={in_channels}, spec_dim={spec_dim}, "
        f"use_spec2d={use_spec2d}) | Train: {len(train_data)} ({n_train_recs} recs) | "
        f"Val: {len(val_data)} ({n_val_recs} recs) | Test: {len(test_data)} ({n_test_recs} recs)"
    )

    drop_last_train = (
        len(train_data) > args.batch_size and len(train_data) % args.batch_size == 1
    )
    if args.oversample_pow > 0.0:
        train_labels = [int(g.y.view(-1)[0].item()) for g in train_data]
        counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float64)
        max_count = float(np.max(counts))
        cls_sample_w = np.where(
            counts > 0.0,
            (max_count / np.maximum(counts, 1.0)) ** args.oversample_pow,
            0.0,
        )
        sample_weights = torch.as_tensor(
            [cls_sample_w[lbl] for lbl in train_labels], dtype=torch.double
        )
        sampler_gen = torch.Generator()
        sampler_gen.manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_data),
            replacement=True,
            generator=sampler_gen,
        )
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=False,
            drop_last=drop_last_train,
        )
        pos_w = cls_sample_w[counts > 0.0]
        print(
            f"WeightedRandomSampler enabled (oversample_pow={args.oversample_pow:.2f}, "
            f"sample weight range={pos_w.min():.2f}..{pos_w.max():.2f})"
        )
    else:
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True, drop_last=drop_last_train
        )
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_genera_head = NUM_GENERA if args.genus_aux_weight > 0.0 else 0
    spec_hidden = args.spec_hidden if spec_dim > 0 else 0
    ch_parts = [int(v.strip()) for v in args.spec2d_channels.split(",") if v.strip()]
    if len(ch_parts) != 4:
        raise ValueError(
            f"--spec2d-channels must have 4 comma-separated ints, got: {args.spec2d_channels!r}"
        )
    spec2d_channels = (ch_parts[0], ch_parts[1], ch_parts[2], ch_parts[3])
    use_branch_aux = args.branch_aux_weight > 0.0
    model = BioacousticGNN(
        in_channels=in_channels,
        edge_dim=3,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        num_genera=num_genera_head,
        head_dim=args.head_dim,
        spec_dim=spec_dim,
        spec_hidden=spec_hidden,
        spec_drop_p=args.spec_drop,
        use_spec2d=use_spec2d,
        spec2d_channels=spec2d_channels,
        mel_in_channels=2,
        mel_freq_bins=64,
        spec2d_keep_freq_res=args.spec2d_keep_freq_res,
        spec2d_use_deltas=args.spec2d_use_deltas,
        spec2d_use_se=args.spec2d_use_se,
        spec2d_se_reduction=args.spec2d_se_reduction,
        use_branch_aux=use_branch_aux,
    ).to(device)

    n_params = count_parameters(model, include_aux=False)
    n_params_total = count_parameters(model, include_aux=True)
    print(
        f"BioacousticGNN initialized on {device} | "
        f"MCU deployed parameters: {n_params:,} (total w/ aux: {n_params_total:,})"
    )
    if n_params >= 100_000:
        print(f"WARNING: Parameter count {n_params:,} >= 100,000 target.")

    model_config = {
        "in_channels": in_channels,
        "edge_dim": 3,
        "hidden_channels": args.hidden_channels,
        "head_dim": model.head_dim,
        "spec_dim": spec_dim,
        "spec_hidden": spec_hidden,
        "use_spec2d": use_spec2d,
        "spec2d_channels": list(spec2d_channels) if use_spec2d else [],
        "mel_in_channels": 2 if use_spec2d else 0,
        "mel_freq_bins": 64 if use_spec2d else 0,
        "spec2d_keep_freq_res": bool(args.spec2d_keep_freq_res and use_spec2d),
        "spec2d_use_deltas": bool(args.spec2d_use_deltas and use_spec2d),
        "spec2d_use_se": bool(args.spec2d_use_se and use_spec2d),
        "spec2d_se_reduction": int(args.spec2d_se_reduction),
        "use_branch_aux": use_branch_aux,
        "num_layers": args.num_layers,
        "num_classes": NUM_CLASSES,
        "dropout": args.dropout,
        "spec_drop": args.spec_drop,
        "mixup_alpha": args.mixup_alpha,
        "mel_mixup_alpha": args.mel_mixup_alpha,
        "mel_mixup_p": args.mel_mixup_p,
        "oversample_pow": args.oversample_pow,
        "top_k_avg": args.top_k_avg,
        "ema_decay": args.ema_decay,
        "warmup_epochs": args.warmup_epochs,
        "num_genera": num_genera_head,
        "feature_mode": args.feature_mode,
        "center_time": center_time_eff,
        "genus_aux_weight": args.genus_aux_weight,
        "branch_aux_weight": args.branch_aux_weight,
        "knn_k": KNN_K,
        "seed": args.seed,
        "deployed_params": n_params,
    }
    MODEL_CONFIG_PATH.write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    ema_model = copy.deepcopy(model).to(device) if args.ema_decay > 0.0 else None
    if ema_model is not None:
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad_(False)
    eval_model = ema_model if ema_model is not None else model

    class_weights = compute_class_weights(train_data, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    warmup_epochs = max(args.warmup_epochs, 0)
    min_factor = min(1e-5 / max(args.lr, 1e-8), 1.0)

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return 0.1 + 0.9 * (float(ep_idx) / float(warmup_epochs))
        decay_steps = max(epochs - warmup_epochs, 1)
        progress = min(max(float(ep_idx - warmup_epochs) / float(decay_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "lr": [],
    }

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    global_step = 0
    top_k_states: list[tuple[float, float, int, dict[str, torch.Tensor]]] = []

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc, global_step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            jitter_std=args.jitter_std,
            edge_drop_p=args.edge_drop,
            genus_aux_weight=args.genus_aux_weight,
            center_time=center_time_eff,
            feat_noise_std=args.feat_noise,
            node_mask_p=args.node_mask,
            spec_mask=args.spec_mask,
            spec_noise=args.spec_noise,
            spec_num_masks=args.spec_num_masks,
            spec_tilt=args.spec_tilt,
            mel_time_roll=args.mel_time_roll,
            mel_freq_mask=args.mel_freq_mask,
            mel_time_mask=args.mel_time_mask,
            mel_num_masks=args.mel_num_masks,
            mel_tilt=args.mel_tilt,
            mel_noise=args.mel_noise,
            branch_aux_weight=args.branch_aux_weight,
            mel_mixup_alpha=args.mel_mixup_alpha,
            mel_mixup_p=args.mel_mixup_p,
            mixup_alpha=args.mixup_alpha,
            ema_model=ema_model,
            ema_decay=args.ema_decay,
            global_step=global_step,
        )
        scheduler.step()
        val_loss, val_acc, val_f1, _, _ = evaluate(eval_model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)

        if args.top_k_avg > 1:
            candidate_rank = (val_f1, -val_loss, epoch)
            worst_idx = (
                min(
                    range(len(top_k_states)),
                    key=lambda idx: (
                        top_k_states[idx][0],
                        top_k_states[idx][1],
                        top_k_states[idx][2],
                    ),
                )
                if len(top_k_states) >= args.top_k_avg
                else None
            )
            should_store = (worst_idx is None) or (
                candidate_rank
                > (
                    top_k_states[worst_idx][0],
                    top_k_states[worst_idx][1],
                    top_k_states[worst_idx][2],
                )
            )
            if should_store:
                cpu_state = {
                    k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()
                }
                if worst_idx is not None:
                    top_k_states[worst_idx] = (val_f1, -val_loss, epoch, cpu_state)
                else:
                    top_k_states.append((val_f1, -val_loss, epoch, cpu_state))

        improved = (val_f1 > best_val_f1 + 1e-4) or (
            abs(val_f1 - best_val_f1) <= 1e-4 and val_loss < best_val_loss
        )
        saved_marker = ""
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(eval_model.state_dict(), BEST_MODEL_PATH)
            saved_marker = " [saved best]"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:03d}/{epochs:03d} (lr={current_lr:.2e}) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}{saved_marker}"
        )

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no Val Macro F1 improvement for {args.patience} epochs; best epoch={best_epoch})."
            )
            break

    model.load_state_dict(
        torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    )
    if args.top_k_avg > 1 and len(top_k_states) >= 2:
        top_k_sorted = sorted(
            top_k_states, key=lambda item: (item[0], item[1], item[2]), reverse=True
        )
        base_state = top_k_sorted[0][3]
        avg_state: dict[str, torch.Tensor] = {}
        k_cnt = float(len(top_k_sorted))
        for key, ref_tensor in base_state.items():
            if ref_tensor.is_floating_point():
                acc_t = torch.zeros_like(ref_tensor, dtype=torch.float32)
                for _, _, _, st in top_k_sorted:
                    acc_t.add_(st[key].to(dtype=torch.float32))
                avg_state[key] = (acc_t / k_cnt).to(dtype=ref_tensor.dtype)
            else:
                avg_state[key] = ref_tensor.clone()
        model.load_state_dict(avg_state)
        _, _, avg_val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        ep_list = [item[2] for item in top_k_sorted]
        if avg_val_f1 >= best_val_f1:
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(
                f"Top-K avg (k={len(top_k_sorted)}, epochs={ep_list}) "
                f"Val F1={avg_val_f1:.4f} vs best={best_val_f1:.4f} [kept avg]"
            )
        else:
            model.load_state_dict(
                torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
            )
            print(
                f"Top-K avg (k={len(top_k_sorted)}, epochs={ep_list}) "
                f"Val F1={avg_val_f1:.4f} vs best={best_val_f1:.4f} [kept single best]"
            )
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
        model, test_loader, criterion, device
    )
    raw_test_f1 = test_f1
    val_calib_tau = 0.0
    if args.calibrate_prior:
        best_tau, base_val_f1, calib_val_f1 = calibrate_val_prior_bias(
            model, val_loader, class_weights, device
        )
        print(
            f"Prior Calibration (val): base F1={base_val_f1:.4f} -> "
            f"tau={best_tau:.2f} Val F1={calib_val_f1:.4f}"
        )
        if best_tau > 0.0:
            val_calib_tau = best_tau
            log_w = torch.log(class_weights.to(device).clamp(min=1e-6))
            with torch.no_grad():
                model.classifier[4].bias.sub_(best_tau * log_w)
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
                model, test_loader, criterion, device
            )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=SPECIES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=SPECIES,
        digits=4,
        zero_division=0,
    )
    hier = compute_hierarchical_metrics(y_true, y_pred)
    rec_eval = evaluate_recording_level(model, test_data, args.batch_size, device)
    rare_f1 = {
        SPECIES[idx]: round(float(report_dict[SPECIES[idx]]["f1-score"]), 4)
        for idx in RARE_SPECIES_INDICES
    }

    print(
        f"\nTest Evaluation (best epoch {best_epoch}) | Loss: {test_loss:.4f} | "
        f"Accuracy: {test_acc:.4f} | Species Macro F1: {test_f1:.4f} "
        f"(raw={raw_test_f1:.4f}, tau={val_calib_tau:.2f}) | "
        f"Genus Macro F1: {hier['genus_macro_f1']:.4f} | "
        f"Recording-level F1 ({rec_eval['recordings']} recs): {rec_eval['macro_f1']:.4f}"
    )
    print(
        f"Error breakdown: {hier['total_errors']}/{hier['total_test_samples']} errors | "
        f"Intra-genus: {hier['intra_genus_errors']} ({hier['intra_genus_error_ratio']:.1%}) | "
        f"Inter-genus: {hier['inter_genus_errors']}"
    )
    print("\nPer-genus Test Report:")
    print(hier["genus_report_text"])
    print("\nPer-species Test Report (25 classes):")
    print(report_text)

    save_confusion_matrix(y_true, y_pred, CONFUSION_MATRIX_PATH)
    save_training_curves(history, TRAINING_CURVES_PATH)
    model_size_kb = BEST_MODEL_PATH.stat().st_size / 1024.0
    print(f"Saved best weights to {BEST_MODEL_PATH} ({model_size_kb:.1f} KB)")
    print(f"Saved model config to {MODEL_CONFIG_PATH}")
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")
    print(f"Saved training curves to {TRAINING_CURVES_PATH}")

    mean_ms, p95_ms = benchmark_cpu_inference(model, test_data, warmup_runs=20, bench_runs=100)
    print(f"Trainable parameters (MCU deployed): {n_params:,}")
    print(f"Mean CPU inference latency: {mean_ms:.3f} ms/chunk (p95: {p95_ms:.3f} ms/chunk)")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines = [
        "BioacousticGNN 25-Species Training & Evaluation Report",
        "=" * 60,
        (
            f"Config: feature_mode={args.feature_mode} | center_time={center_time_eff} | "
            f"in_channels={in_channels} | hidden={args.hidden_channels} | head_dim={model.head_dim} | "
            f"spec_dim={spec_dim} | spec_hidden={spec_hidden} | use_spec2d={use_spec2d} | "
            f"spec2d_channels={list(spec2d_channels) if use_spec2d else []} | "
            f"spec2d_keep_freq_res={args.spec2d_keep_freq_res} | spec2d_use_deltas={args.spec2d_use_deltas} | "
            f"spec2d_use_se={args.spec2d_use_se}(r={args.spec2d_se_reduction}) | "
            f"layers={args.num_layers} | genus_aux_weight={args.genus_aux_weight} | "
            f"branch_aux_weight={args.branch_aux_weight} | dropout={args.dropout} | wd={args.weight_decay} | "
            f"warmup={args.warmup_epochs} | spec_drop={args.spec_drop} | "
            f"mel_mixup={args.mel_mixup_alpha}@p{args.mel_mixup_p} | oversample_pow={args.oversample_pow} | "
            f"top_k_avg={args.top_k_avg} | mixup_alpha={args.mixup_alpha} | "
            f"ema_decay={args.ema_decay} | calib_tau={val_calib_tau:.2f} | "
            f"spec_masks={args.spec_num_masks}x{args.spec_mask} | spec_tilt={args.spec_tilt} | "
            f"mel_aug=roll{args.mel_time_roll}_f{args.mel_freq_mask}_t{args.mel_time_mask}_n{args.mel_num_masks}"
        ),
        (
            f"Dataset: {len(graphs)} graphs | "
            f"Train: {len(train_data)} ({n_train_recs} recs) | "
            f"Val: {len(val_data)} ({n_val_recs} recs) | "
            f"Test: {len(test_data)} ({n_test_recs} recs)"
        ),
        f"Best Epoch: {best_epoch} / {len(history['train_loss'])} trained",
        f"Trainable Parameters (MCU deployed): {n_params:,} (budget < 100,000)",
        f"Model Size: {model_size_kb:.2f} KB",
        f"CPU Inference Latency: mean = {mean_ms:.3f} ms/chunk, p95 = {p95_ms:.3f} ms/chunk",
        f"Test Loss: {test_loss:.4f}",
        f"Test Accuracy: {test_acc:.4f}",
        f"Species Macro F1 (25 classes): {test_f1:.4f} (raw={raw_test_f1:.4f}, tau={val_calib_tau:.2f})",
        f"Genus Macro F1 (5 genera): {hier['genus_macro_f1']:.4f}",
        (
            f"Recording-level Soft-Voting ({rec_eval['recordings']} recs): "
            f"Accuracy={rec_eval['accuracy']:.4f} | Macro F1={rec_eval['macro_f1']:.4f}"
        ),
        (
            f"Error Breakdown: total={hier['total_errors']} | "
            f"intra_genus={hier['intra_genus_errors']} ({hier['intra_genus_error_ratio']:.1%}) | "
            f"inter_genus={hier['inter_genus_errors']}"
        ),
        f"Rare Species F1: {json.dumps(rare_f1, ensure_ascii=False)}",
        "",
        "Per-genus Test Report (5 genera):",
        hier["genus_report_text"],
        "",
        "Per-species Test Report (25 classes):",
        report_text,
    ]
    TRAIN_LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"Saved training log to {TRAIN_LOG_PATH}")

    metrics = {
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_macro_f1_raw": round(raw_test_f1, 4),
        "val_calibration_tau": round(val_calib_tau, 4),
        "genus_accuracy": hier["genus_accuracy"],
        "genus_macro_f1": hier["genus_macro_f1"],
        "recording_level_accuracy": rec_eval["accuracy"],
        "recording_level_macro_f1": rec_eval["macro_f1"],
        "error_breakdown": {
            "total_test_samples": hier["total_test_samples"],
            "total_errors": hier["total_errors"],
            "intra_genus_errors": hier["intra_genus_errors"],
            "inter_genus_errors": hier["inter_genus_errors"],
            "intra_genus_error_ratio": hier["intra_genus_error_ratio"],
        },
        "rare_species_f1": rare_f1,
        "best_epoch": best_epoch,
        "epochs_trained": len(history["train_loss"]),
        "trainable_params": n_params,
        "trainable_params_with_aux": n_params_total,
        "feature_mode": args.feature_mode,
        "center_time": center_time_eff,
        "spec_dim": spec_dim,
        "spec_hidden": spec_hidden,
        "use_spec2d": use_spec2d,
        "spec2d_channels": list(spec2d_channels) if use_spec2d else [],
        "mel_in_channels": 2 if use_spec2d else 0,
        "mel_freq_bins": 64 if use_spec2d else 0,
        "spec2d_keep_freq_res": bool(args.spec2d_keep_freq_res and use_spec2d),
        "spec2d_use_deltas": bool(args.spec2d_use_deltas and use_spec2d),
        "spec2d_use_se": bool(args.spec2d_use_se and use_spec2d),
        "spec2d_se_reduction": int(args.spec2d_se_reduction),
        "oversample_pow": args.oversample_pow,
        "top_k_avg": args.top_k_avg,
        "warmup_epochs": args.warmup_epochs,
        "genus_aux_weight": args.genus_aux_weight,
        "branch_aux_weight": args.branch_aux_weight,
        "mel_mixup_alpha": args.mel_mixup_alpha,
        "mel_mixup_p": args.mel_mixup_p,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "spec_drop": args.spec_drop,
        "spec_num_masks": args.spec_num_masks,
        "spec_tilt": args.spec_tilt,
        "mixup_alpha": args.mixup_alpha,
        "ema_decay": args.ema_decay,
        "model_size_kb": round(model_size_kb, 2),
        "cpu_latency_mean_ms": round(mean_ms, 3),
        "cpu_latency_p95_ms": round(p95_ms, 3),
        "split": {
            "total_graphs": len(graphs),
            "train_graphs": len(train_data),
            "val_graphs": len(val_data),
            "test_graphs": len(test_data),
            "train_recs": n_train_recs,
            "val_recs": n_val_recs,
            "test_recs": n_test_recs,
        },
        "genus_classification_report": hier["genus_report_dict"],
        "classification_report": report_dict,
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics summary to {METRICS_PATH}")


if __name__ == "__main__":
    main()
