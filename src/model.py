"""Bioacoustic Graph Neural Network architecture with optional compact 1D/2D spectral branches."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

# Compatibility shim for Python 3.15+ where typing._eval_type requires type_params,
# which older torch_geometric.inspector versions omit.
if hasattr(typing, "_eval_type"):
    _orig_eval_type = typing._eval_type
    _eval_params = inspect.signature(_orig_eval_type).parameters
    if (
        "type_params" in _eval_params
        and _eval_params["type_params"].default is inspect.Parameter.empty
    ):
        def _patched_eval_type(t, globalns=None, localns=None, type_params=(), **kwargs):
            return _orig_eval_type(t, globalns, localns, type_params, **kwargs)

        typing._eval_type = _patched_eval_type

from torch_geometric.nn import GINEConv, global_max_pool
from torch_geometric.nn.aggr import AttentionalAggregation

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from taxonomy import NUM_CLASSES  # noqa: E402
except ImportError:
    NUM_CLASSES = 25


class DSConv2dBlock(nn.Module):
    """Depthwise-separable 3x3 Conv2d + BN + ReLU block with optional SE and residual."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int | tuple[int, int] = 1,
        use_se: bool = False,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        is_unit_stride = stride == 1 or stride == (1, 1)
        self.use_residual = is_unit_stride and in_ch == out_ch
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        if use_se:
            se_mid = max(out_ch // se_reduction, 8)
            self.se_fc1: nn.Linear | None = nn.Linear(out_ch, se_mid)
            self.se_fc2: nn.Linear | None = nn.Linear(se_mid, out_ch)
        else:
            self.se_fc1 = None
            self.se_fc2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.dw_bn(self.dw(x)))
        out = F.relu(self.pw_bn(self.pw(out)))
        if self.se_fc1 is not None and self.se_fc2 is not None:
            w = out.mean(dim=(2, 3))
            w = torch.sigmoid(self.se_fc2(F.relu(self.se_fc1(w))))
            out = out * w.unsqueeze(-1).unsqueeze(-1)
        return out + x if self.use_residual else out


class MicroSpec2D(nn.Module):
    """Frequency-aware compact DS-CNN encoder for [B, 2, 64, 64] spectro-temporal maps."""

    def __init__(
        self,
        in_channels: int = 2,
        channels: tuple[int, int, int, int] = (16, 32, 64, 96),
        freq_bins: int = 64,
        dropout: float = 0.2,
        keep_freq_res: bool = False,
        use_deltas: bool = False,
        use_se: bool = False,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels
        self.channels = tuple(channels)
        self.in_channels = in_channels
        self.freq_bins = freq_bins
        self.out_dim = c3 * 2
        self.dropout_p = dropout
        self.keep_freq_res = keep_freq_res
        self.use_deltas = use_deltas
        self.use_se = use_se
        self.se_reduction = se_reduction

        self.register_buffer(
            "freq_coord",
            torch.linspace(0.0, 1.0, freq_bins).view(1, 1, freq_bins, 1),
            persistent=False,
        )
        stem_in_ch = in_channels + (2 if use_deltas else 0) + 1
        self.stem_conv = nn.Conv2d(
            stem_in_ch, c0, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.stem_bn = nn.BatchNorm2d(c0)
        block4_stride: int | tuple[int, int] = (1, 2) if keep_freq_res else 2
        self.blocks = nn.ModuleList(
            [
                DSConv2dBlock(c0, c1, stride=2),
                DSConv2dBlock(c1, c1, stride=1, use_se=use_se, se_reduction=se_reduction),
                DSConv2dBlock(c1, c2, stride=2),
                DSConv2dBlock(c2, c2, stride=1, use_se=use_se, se_reduction=se_reduction),
                DSConv2dBlock(c2, c3, stride=block4_stride),
                DSConv2dBlock(c3, c3, stride=1, use_se=use_se, se_reduction=se_reduction),
            ]
        )
        final_f = max(freq_bins // (8 if keep_freq_res else 16), 1)
        self.freq_pool_mean = nn.Conv1d(c3, c3, kernel_size=final_f, groups=c3, bias=True)
        self.freq_pool_max = nn.Conv1d(c3, c3, kernel_size=final_f, groups=c3, bias=True)
        self.out_bn = nn.BatchNorm1d(self.out_dim)

    def forward(self, mel_map: torch.Tensor) -> torch.Tensor:
        if mel_map.dim() == 3:
            mel_map = mel_map.unsqueeze(0)
        if mel_map.dtype == torch.uint8:
            x = mel_map.float() * (1.0 / 255.0)
        else:
            x = mel_map.float()

        fc = self.freq_coord.to(dtype=x.dtype, device=x.device).expand(
            x.size(0), 1, x.size(2), x.size(3)
        )
        if self.use_deltas:
            ch0 = x[:, 0:1, :, :]
            dt = torch.zeros_like(ch0)
            dt[:, :, :, 1:] = ch0[:, :, :, 1:] - ch0[:, :, :, :-1]
            df = torch.zeros_like(ch0)
            df[:, :, 1:, :] = ch0[:, :, 1:, :] - ch0[:, :, :-1, :]
            x_in = torch.cat([x, dt, df, fc], dim=1)
        else:
            x_in = torch.cat([x, fc], dim=1)

        x = F.relu(self.stem_bn(self.stem_conv(x_in)))
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if idx in (3, 5) and self.training and self.dropout_p > 0.0:
                x = F.dropout2d(x, p=self.dropout_p * 0.5, training=True)

        t_mean = x.mean(dim=-1)
        t_max = x.amax(dim=-1)
        f_mean = self.freq_pool_mean(t_mean).squeeze(-1)
        f_max = self.freq_pool_max(t_max).squeeze(-1)
        return F.relu(self.out_bn(torch.cat([f_mean, f_max], dim=-1)))


class BioacousticGNN(nn.Module):
    """4-layer residual GINEConv network + optional 1D/2D spectral encoders.

    Processes k-NN acoustic event graphs (`x` up to 16 dims, `edge_attr` 3 dims)
    and optionally fuses a compact 132-dim mel summary (`spec_dim > 0`) and/or a
    frequency-aware MicroSpec2D spectro-temporal encoder (`use_spec2d=True`)
    while staying strictly under the <100k MCU parameter budget.
    """

    def __init__(
        self,
        in_channels: int = 4,
        edge_dim: int = 3,
        hidden_channels: int = 128,
        num_layers: int = 4,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
        num_genera: int = 0,
        head_dim: int | None = None,
        spec_dim: int = 0,
        spec_hidden: int = 64,
        spec_drop_p: float = 0.0,
        use_spec2d: bool = False,
        spec2d_channels: tuple[int, int, int, int] = (16, 32, 64, 96),
        mel_in_channels: int = 2,
        mel_freq_bins: int = 64,
        spec2d_keep_freq_res: bool = False,
        spec2d_use_deltas: bool = False,
        spec2d_use_se: bool = False,
        spec2d_se_reduction: int = 8,
        use_branch_aux: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout_p = dropout
        self.spec_dim = spec_dim
        self.spec_hidden = spec_hidden
        self.spec_drop_p = spec_drop_p
        self.use_spec2d = use_spec2d
        self.spec2d_channels = tuple(spec2d_channels)
        self.mel_in_channels = mel_in_channels
        self.mel_freq_bins = mel_freq_bins
        self.spec2d_keep_freq_res = spec2d_keep_freq_res
        self.spec2d_use_deltas = spec2d_use_deltas
        self.spec2d_use_se = spec2d_use_se
        self.spec2d_se_reduction = spec2d_se_reduction
        self.use_branch_aux = use_branch_aux
        mlp_dim = max(hidden_channels // 2, 16)
        head_dim = head_dim if head_dim is not None else max(hidden_channels // 2, 32)
        self.head_dim = head_dim

        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
        )

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, mlp_dim),
                nn.BatchNorm1d(mlp_dim),
                nn.ReLU(),
                nn.Linear(mlp_dim, hidden_channels),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=edge_dim, train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.att_pool = AttentionalAggregation(
            gate_nn=nn.Sequential(
                nn.Linear(hidden_channels, mlp_dim),
                nn.ReLU(),
                nn.Linear(mlp_dim, 1),
            )
        )

        clf_in_dim = hidden_channels * 2
        if spec_dim > 0:
            self.spec_encoder: nn.Sequential | None = nn.Sequential(
                nn.Linear(spec_dim, spec_hidden),
                nn.BatchNorm1d(spec_hidden),
                nn.ReLU(),
                nn.Dropout(p=dropout),
                nn.Linear(spec_hidden, spec_hidden),
                nn.BatchNorm1d(spec_hidden),
                nn.ReLU(),
            )
            clf_in_dim += spec_hidden
        else:
            self.spec_encoder = None

        if use_spec2d:
            self.spec2d_encoder: MicroSpec2D | None = MicroSpec2D(
                in_channels=mel_in_channels,
                channels=self.spec2d_channels,
                freq_bins=mel_freq_bins,
                dropout=dropout,
                keep_freq_res=spec2d_keep_freq_res,
                use_deltas=spec2d_use_deltas,
                use_se=spec2d_use_se,
                se_reduction=spec2d_se_reduction,
            )
            clf_in_dim += self.spec2d_encoder.out_dim
        else:
            self.spec2d_encoder = None

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(clf_in_dim, head_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(head_dim, num_classes),
        )
        self.genus_head: nn.Linear | None = (
            nn.Linear(head_dim, num_genera) if num_genera > 0 else None
        )
        self.gnn_aux_head: nn.Linear | None = (
            nn.Linear(hidden_channels * 2, num_classes) if use_branch_aux else None
        )
        self.spec2d_aux_head: nn.Linear | None = (
            nn.Linear(self.spec2d_encoder.out_dim, num_classes)
            if (use_branch_aux and self.spec2d_encoder is not None)
            else None
        )

    def _apply_branch_dropout(self, h: torch.Tensor) -> torch.Tensor:
        if self.training and 0.0 < self.spec_drop_p < 1.0:
            keep_prob = 1.0 - self.spec_drop_p
            mask = (
                torch.rand((h.size(0), 1), device=h.device, dtype=h.dtype) < keep_prob
            ).to(h.dtype) / keep_prob
            return h * mask
        return h

    def _encode_gnn(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        h = self.node_encoder(x)
        for conv, bn in zip(self.convs, self.bns):
            h_res = conv(h, edge_index, edge_attr)
            h_res = bn(h_res)
            h_res = F.relu(h_res)
            h_res = F.dropout(h_res, p=self.dropout_p, training=self.training)
            h = h + h_res

        h_att = self.att_pool(h, batch)
        h_max = global_max_pool(h, batch)
        return torch.cat([h_att, h_max], dim=-1)

    def _encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor | None = None,
        spec_summary: torch.Tensor | None = None,
        mel_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        graph_emb = self._encode_gnn(x, edge_index, edge_attr, batch)

        if self.spec_encoder is not None:
            if spec_summary is None:
                spec_in = x.new_zeros((graph_emb.size(0), self.spec_dim))
            else:
                spec_in = spec_summary
                if spec_in.dim() == 1:
                    spec_in = spec_in.unsqueeze(0)
                elif spec_in.dim() == 3 and spec_in.size(1) == 1:
                    spec_in = spec_in.squeeze(1)
            h_spec = self._apply_branch_dropout(self.spec_encoder(spec_in))
            graph_emb = torch.cat([graph_emb, h_spec], dim=-1)

        if self.spec2d_encoder is not None:
            if mel_map is None:
                mel_in = x.new_zeros(
                    (graph_emb.size(0), self.mel_in_channels, self.mel_freq_bins, 64)
                )
            else:
                mel_in = mel_map
            h_spec2d = self._apply_branch_dropout(self.spec2d_encoder(mel_in))
            graph_emb = torch.cat([graph_emb, h_spec2d], dim=-1)

        return graph_emb

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor | None = None,
        spec_summary: torch.Tensor | None = None,
        mel_map: torch.Tensor | None = None,
        return_genus: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        graph_emb = self._encode_graph(
            x,
            edge_index,
            edge_attr,
            batch,
            spec_summary=spec_summary,
            mel_map=mel_map,
        )
        if return_genus and self.genus_head is not None:
            penult = self.classifier[:4](graph_emb)
            return self.classifier[4](penult), self.genus_head(penult)
        return self.classifier(graph_emb)


def count_parameters(model: nn.Module, include_aux: bool = False) -> int:
    """Return total trainable parameter count (excludes training-only aux heads by default)."""
    aux_prefixes = ("genus_head.", "gnn_aux_head.", "spec2d_aux_head.")
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not include_aux and name.startswith(aux_prefixes):
            continue
        total += p.numel()
    return total
