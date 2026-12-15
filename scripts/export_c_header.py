"""Export BN-folded, per-channel INT8 quantized BioacousticGNN weights to a C99 header.

Uses Python standard library only (no torch/numpy runtime dependency) via safe
restricted PyTorch ZIP state_dict parsing so it runs anywhere, including MCU CI.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
from pathlib import Path
import pickle
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import LABEL_TO_GENUS_IDX, NUM_CLASSES, NUM_GENERA, SPECIES  # noqa: E402

AUX_PREFIXES = ("genus_head.", "gnn_aux_head.", "spec2d_aux_head.")


class _StorageType:
    """Descriptor for safe PyTorch ZIP tensor storage types."""

    def __init__(self, dtype_name: str, fmt: str, elem_size: int) -> None:
        self.dtype_name = dtype_name
        self.fmt = fmt
        self.elem_size = elem_size


_FLOAT32_SPEC = _StorageType("float32", "f", 4)
_STORAGE_TYPES: dict[tuple[str, str], _StorageType] = {
    ("torch", "FloatStorage"): _FLOAT32_SPEC,
    ("torch", "LongStorage"): _StorageType("int64", "q", 8),
    ("torch", "IntStorage"): _StorageType("int32", "i", 4),
    ("torch", "ShortStorage"): _StorageType("int16", "h", 2),
    ("torch", "ByteStorage"): _StorageType("uint8", "B", 1),
    ("torch", "BoolStorage"): _StorageType("bool", "?", 1),
}


class _StorageRef:
    """Reference to an indexed raw tensor blob inside a PyTorch ZIP archive."""

    def __init__(self, spec: _StorageType, key: str, length: int) -> None:
        self.spec = spec
        self.key = str(key)
        self.length = int(length)


class _TensorRef:
    """Lazy view of a pickled PyTorch tensor before unpacking float data."""

    def __init__(
        self,
        storage: _StorageRef,
        offset: int,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> None:
        self.storage = storage
        self.offset = int(offset)
        self.shape = tuple(int(s) for s in shape)
        self.stride = tuple(int(s) for s in stride)

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1


def _rebuild_tensor_v2(storage, offset, shape, stride, req_grad, hooks, *extra):  # noqa: ARG001
    if not isinstance(storage, _StorageRef):
        raise pickle.UnpicklingError("Unexpected storage object in state_dict")
    return _TensorRef(storage, offset, shape, stride)


class _OrderedDict(collections.OrderedDict):
    """Restricted OrderedDict subclass supporting pickle reconstruction."""


class _RestrictedStateDictUnpickler(pickle.Unpickler):
    """Safe unpickler allowing only PyTorch state_dict tensor descriptors."""

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_load pid: {pid!r}")
        spec = pid[1]
        if not isinstance(spec, _StorageType):
            raise pickle.UnpicklingError(f"Unsupported storage type: {spec!r}")
        return _StorageRef(spec=spec, key=str(pid[2]), length=int(pid[4]))

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return _OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        spec = _STORAGE_TYPES.get((module, name))
        if spec is not None:
            return spec
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def _decode_tensor_floats(zf: zipfile.ZipFile, prefix: str, ref: _TensorRef) -> tuple[list[float], tuple[int, ...]]:
    """Unpack float32 tensor values in canonical row-major order and validate finiteness."""
    if ref.storage.spec.fmt != "f":
        raise ValueError(f"Expected float32 storage, got {ref.storage.spec.dtype_name}")
    blob_path = f"{prefix}/data/{ref.storage.key}"
    raw = zf.read(blob_path)
    expected_bytes = ref.storage.length * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"Storage {blob_path} byte mismatch: {len(raw)} != {expected_bytes}")

    total_storage = struct.unpack(f"<{ref.storage.length}f", raw)
    n = ref.numel
    if not ref.shape:
        vals = [float(total_storage[ref.offset])]
    else:
        row_major = []
        acc = 1
        for dim in reversed(ref.shape):
            row_major.append(acc)
            acc *= dim
        row_major.reverse()
        if tuple(row_major) == ref.stride:
            vals = list(total_storage[ref.offset : ref.offset + n])
        else:
            vals = []
            for flat_idx in range(n):
                coords = []
                tmp = flat_idx
                for dim in reversed(ref.shape):
                    coords.append(tmp % dim)
                    tmp //= dim
                coords.reverse()
                pos = ref.offset + sum(c * st for c, st in zip(coords, ref.stride))
                vals.append(float(total_storage[pos]))

    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Non-finite float detected in tensor storage key={ref.storage.key}")
    return vals, ref.shape


def load_pytorch_state_dict_f32(checkpoint_path: Path) -> dict[str, tuple[list[float], tuple[int, ...]]]:
    """Load PyTorch ZIP state_dict float32 tensors using pure stdlib safe unpickling."""
    with zipfile.ZipFile(checkpoint_path, mode="r") as zf:
        names = zf.namelist()
        if not names:
            raise ValueError(f"Empty checkpoint archive: {checkpoint_path}")
        prefix = names[0].split("/", 1)[0]
        byteorder_path = f"{prefix}/byteorder"
        if byteorder_path in names:
            bo = zf.read(byteorder_path).decode("ascii").strip()
            if bo != "little":
                raise ValueError(f"Unsupported checkpoint byteorder: {bo!r}")
        pkl_bytes = zf.read(f"{prefix}/data.pkl")
        raw_sd = _RestrictedStateDictUnpickler(io.BytesIO(pkl_bytes)).load()
        if not isinstance(raw_sd, dict):
            raise ValueError("Checkpoint data.pkl did not decode to a dict state_dict")

        tensors: dict[str, tuple[list[float], tuple[int, ...]]] = {}
        for key, ref in raw_sd.items():
            if not isinstance(key, str) or key.startswith(AUX_PREFIXES):
                continue
            if not isinstance(ref, _TensorRef):
                continue
            if ref.storage.spec.fmt != "f":
                continue
            tensors[key] = _decode_tensor_floats(zf, prefix, ref)
        return tensors


def _fold_layer_bn(
    sd: dict[str, tuple[list[float], tuple[int, ...]]],
    layer_prefix: str,
    bn_prefix: str,
    bn_slice: slice | None = None,
    eps: float = 1e-5,
) -> tuple[list[float], tuple[int, ...], list[float]]:
    """Fold BatchNorm1d/2d into preceding Linear/Conv weight and bias (matches edge_profiler.py)."""
    w, w_shape = sd[f"{layer_prefix}.weight"]
    out_ch = w_shape[0]
    bias_key = f"{layer_prefix}.bias"
    b = list(sd[bias_key][0]) if bias_key in sd else [0.0] * out_ch

    gamma = sd[f"{bn_prefix}.weight"][0]
    beta = sd[f"{bn_prefix}.bias"][0]
    mean = sd[f"{bn_prefix}.running_mean"][0]
    var = sd[f"{bn_prefix}.running_var"][0]
    if bn_slice is not None:
        gamma = gamma[bn_slice]
        beta = beta[bn_slice]
        mean = mean[bn_slice]
        var = var[bn_slice]

    if not (len(gamma) == len(beta) == len(mean) == len(var) == out_ch == len(b)):
        raise ValueError(f"BN dimension mismatch folding {layer_prefix} + {bn_prefix}")

    scales = [g / math.sqrt(v + eps) for g, v in zip(gamma, var)]
    row_stride = len(w) // out_ch
    w_folded: list[float] = []
    b_folded: list[float] = []
    for oc in range(out_ch):
        sc = scales[oc]
        start = oc * row_stride
        w_folded.extend(val * sc for val in w[start : start + row_stride])
        b_folded.append((b[oc] - mean[oc]) * sc + beta[oc])
    return w_folded, w_shape, b_folded


def _extract_linear(
    sd: dict[str, tuple[list[float], tuple[int, ...]]],
    layer_prefix: str,
) -> tuple[list[float], tuple[int, ...], list[float]]:
    w, w_shape = sd[f"{layer_prefix}.weight"]
    out_ch = w_shape[0]
    bias_key = f"{layer_prefix}.bias"
    b = list(sd[bias_key][0]) if bias_key in sd else [0.0] * out_ch
    return list(w), w_shape, b


def _quantize_pair(
    w: list[float],
    w_shape: tuple[int, ...],
    b: list[float],
) -> tuple[list[int], list[float], list[float]]:
    """Per-output-channel symmetric int8 weight quantization matching edge_profiler.py."""
    out_ch = w_shape[0]
    row_stride = len(w) // out_ch
    w_q: list[int] = []
    scales: list[float] = []
    for oc in range(out_ch):
        row = w[oc * row_stride : (oc + 1) * row_stride]
        max_abs = max((abs(v) for v in row), default=0.0)
        sc = (max_abs / 127.0) if max_abs > 1e-8 else 1.0
        scales.append(sc)
        for v in row:
            q_val = int(round(v / sc))
            if q_val < -127:
                q_val = -127
            elif q_val > 127:
                q_val = 127
            w_q.append(q_val)
    return w_q, scales, b


def _fmt_c_float(val: float) -> str:
    """Format float as valid C99 single-precision literal (always includes '.' or 'e')."""
    s = f"{float(val):.8g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _format_c_array(name: str, ctype: str, values: list[int] | list[float], cols: int = 16) -> str:
    """Format a 1D C99 static const array cleanly with bounded line length."""
    lines = [f"static const {ctype} {name}[{len(values)}] = {{"]
    for i in range(0, len(values), cols):
        chunk = values[i : i + cols]
        if ctype == "float":
            joined = ", ".join(_fmt_c_float(v) for v in chunk)
        else:
            joined = ", ".join(str(int(v)) for v in chunk)
        suffix = "," if i + cols < len(values) else ""
        lines.append(f"    {joined}{suffix}")
    lines.append("};")
    return "\n".join(lines)


def _format_c_string_array(name: str, items: list[str]) -> str:
    lines = [f"static const char *const {name}[{len(items)}] = {{"]
    for idx, item in enumerate(items):
        safe = item.replace("\\", "\\\\").replace('"', '\\"')
        comma = "," if idx + 1 < len(items) else ""
        lines.append(f'    "{safe}"{comma}')
    lines.append("};")
    return "\n".join(lines)


def export_c_header(
    checkpoint_path: Path,
    config_path: Path,
    out_path: Path,
) -> dict[str, int | float]:
    """Fold BatchNorm, quantize weights to int8, and write C99 firmware header."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    sd = load_pytorch_state_dict_f32(checkpoint_path)

    in_channels = int(cfg["in_channels"])
    edge_dim = int(cfg.get("edge_dim", 3))
    hidden_channels = int(cfg["hidden_channels"])
    mlp_dim = max(hidden_channels // 2, 16)
    head_dim = int(cfg["head_dim"]) if cfg.get("head_dim") is not None else max(hidden_channels // 2, 32)
    num_layers = int(cfg.get("num_layers", 4))
    num_classes = int(cfg.get("num_classes", NUM_CLASSES))
    spec_dim = int(cfg.get("spec_dim", 0))
    spec_hidden = int(cfg.get("spec_hidden", 0)) if spec_dim > 0 else 0
    use_spec2d = bool(cfg.get("use_spec2d", False))
    spec2d_channels = list(cfg.get("spec2d_channels", [16, 36, 72, 112]))
    mel_freq_bins = int(cfg.get("mel_freq_bins", 64))
    spec2d_keep_freq_res = bool(cfg.get("spec2d_keep_freq_res", False))
    spec2d_use_deltas = bool(cfg.get("spec2d_use_deltas", False))
    spec2d_use_se = bool(cfg.get("spec2d_use_se", False))
    spec2d_se_reduction = int(cfg.get("spec2d_se_reduction", 8))
    deployed_params = int(cfg.get("deployed_params", 0))

    layers_to_emit: list[tuple[str, tuple[list[float], tuple[int, ...], list[float]]]] = []
    layers_to_emit.append(("NODE_ENC", _fold_layer_bn(sd, "node_encoder.0", "node_encoder.1")))

    gine_eps: list[float] = []
    for li in range(num_layers):
        layers_to_emit.append((f"GINE_L{li}_EDGE", _extract_linear(sd, f"convs.{li}.lin")))
        layers_to_emit.append(
            (f"GINE_L{li}_MLP1", _fold_layer_bn(sd, f"convs.{li}.nn.0", f"convs.{li}.nn.1"))
        )
        layers_to_emit.append(
            (f"GINE_L{li}_MLP2", _fold_layer_bn(sd, f"convs.{li}.nn.3", f"bns.{li}"))
        )
        gine_eps.append(float(sd[f"convs.{li}.eps"][0][0]))

    layers_to_emit.append(("ATT_GATE0", _extract_linear(sd, "att_pool.gate_nn.0")))
    layers_to_emit.append(("ATT_GATE2", _extract_linear(sd, "att_pool.gate_nn.2")))

    if spec_dim > 0 and "spec_encoder.0.weight" in sd:
        layers_to_emit.append(("SPEC_FC0", _fold_layer_bn(sd, "spec_encoder.0", "spec_encoder.1")))
        layers_to_emit.append(("SPEC_FC1", _fold_layer_bn(sd, "spec_encoder.4", "spec_encoder.5")))

    if use_spec2d and "spec2d_encoder.stem_conv.weight" in sd:
        c3 = int(spec2d_channels[3])
        layers_to_emit.append(
            ("SPEC2D_STEM", _fold_layer_bn(sd, "spec2d_encoder.stem_conv", "spec2d_encoder.stem_bn"))
        )
        for bi in range(6):
            bp = f"spec2d_encoder.blocks.{bi}"
            layers_to_emit.append((f"SPEC2D_B{bi}_DW", _fold_layer_bn(sd, f"{bp}.dw", f"{bp}.dw_bn")))
            layers_to_emit.append((f"SPEC2D_B{bi}_PW", _fold_layer_bn(sd, f"{bp}.pw", f"{bp}.pw_bn")))
            if f"{bp}.se_fc1.weight" in sd:
                layers_to_emit.append((f"SPEC2D_B{bi}_SE1", _extract_linear(sd, f"{bp}.se_fc1")))
                layers_to_emit.append((f"SPEC2D_B{bi}_SE2", _extract_linear(sd, f"{bp}.se_fc2")))
        layers_to_emit.append(
            (
                "SPEC2D_POOL_MEAN",
                _fold_layer_bn(
                    sd,
                    "spec2d_encoder.freq_pool_mean",
                    "spec2d_encoder.out_bn",
                    bn_slice=slice(0, c3),
                ),
            )
        )
        layers_to_emit.append(
            (
                "SPEC2D_POOL_MAX",
                _fold_layer_bn(
                    sd,
                    "spec2d_encoder.freq_pool_max",
                    "spec2d_encoder.out_bn",
                    bn_slice=slice(c3, 2 * c3),
                ),
            )
        )

    layers_to_emit.append(("CLS_1", _extract_linear(sd, "classifier.1")))
    layers_to_emit.append(("CLS_2", _extract_linear(sd, "classifier.4")))

    quant_blocks: list[str] = []
    total_weights = 0
    total_scales = 0
    total_biases = 0
    for name, (w_f, w_shape, b_f) in layers_to_emit:
        w_q, scales, b_out = _quantize_pair(w_f, w_shape, b_f)
        total_weights += len(w_q)
        total_scales += len(scales)
        total_biases += len(b_out)
        shape_str = "x".join(str(d) for d in w_shape)
        quant_blocks.append(f"/* {name}: weight shape=({shape_str}), bias={len(b_out)} */")
        quant_blocks.append(_format_c_array(f"BGNN_{name}_W", "int8_t", w_q, cols=16))
        quant_blocks.append(_format_c_array(f"BGNN_{name}_SCALE", "float", scales, cols=8))
        quant_blocks.append(_format_c_array(f"BGNN_{name}_B", "float", b_out, cols=8))
        quant_blocks.append("")

    folded_params_total = total_weights + total_biases + len(gine_eps)
    flash_int8_bytes = total_weights + (total_scales + total_biases + len(gine_eps)) * 4

    freq_coord = [
        float(i) / float(max(mel_freq_bins - 1, 1)) for i in range(mel_freq_bins)
    ]

    header_parts = [
        "/* Auto-generated by scripts/export_c_header.py — BN-folded INT8 BioacousticGNN weights. */",
        "#ifndef BIOACOUSTIC_GNN_WEIGHTS_H",
        "#define BIOACOUSTIC_GNN_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
        "#define BGNN_NUM_CLASSES " + str(num_classes),
        "#define BGNN_NUM_GENERA " + str(NUM_GENERA),
        "#define BGNN_IN_CHANNELS " + str(in_channels),
        "#define BGNN_EDGE_DIM " + str(edge_dim),
        "#define BGNN_HIDDEN_CHANNELS " + str(hidden_channels),
        "#define BGNN_MLP_DIM " + str(mlp_dim),
        "#define BGNN_HEAD_DIM " + str(head_dim),
        "#define BGNN_NUM_LAYERS " + str(num_layers),
        "#define BGNN_MAX_PEAKS 90",
        "#define BGNN_KNN_K " + str(int(cfg.get("knn_k", 5))),
        "#define BGNN_N_MELS 64",
        "#define BGNN_SPEC_DIM " + str(spec_dim),
        "#define BGNN_SPEC_HIDDEN " + str(spec_hidden),
        "#define BGNN_USE_SPEC2D " + ("1" if use_spec2d else "0"),
        "#define BGNN_SPEC2D_C0 " + str(int(spec2d_channels[0]) if use_spec2d else 0),
        "#define BGNN_SPEC2D_C1 " + str(int(spec2d_channels[1]) if use_spec2d else 0),
        "#define BGNN_SPEC2D_C2 " + str(int(spec2d_channels[2]) if use_spec2d else 0),
        "#define BGNN_SPEC2D_C3 " + str(int(spec2d_channels[3]) if use_spec2d else 0),
        "#define BGNN_SPEC2D_KEEP_FREQ_RES " + ("1" if spec2d_keep_freq_res else "0"),
        "#define BGNN_SPEC2D_USE_DELTAS " + ("1" if spec2d_use_deltas else "0"),
        "#define BGNN_SPEC2D_USE_SE " + ("1" if spec2d_use_se else "0"),
        "#define BGNN_SPEC2D_SE_REDUCTION " + str(spec2d_se_reduction),
        "#define BGNN_DEPLOYED_PARAMS " + str(deployed_params),
        "#define BGNN_FOLDED_PARAMS " + str(folded_params_total),
        "#define BGNN_FLASH_INT8_BYTES " + str(flash_int8_bytes),
        "",
        _format_c_string_array("BGNN_SPECIES_NAMES", list(SPECIES)),
        "",
        _format_c_array(
            "BGNN_LABEL_TO_GENUS",
            "uint8_t",
            [int(LABEL_TO_GENUS_IDX[i]) for i in range(num_classes)],
            cols=15,
        ),
        "",
        _format_c_array("BGNN_GINE_EPS", "float", gine_eps, cols=4),
        "",
    ]
    if use_spec2d:
        header_parts.append(_format_c_array("BGNN_SPEC2D_FREQ_COORD", "float", freq_coord, cols=8))
        header_parts.append("")
    header_parts.extend(quant_blocks)
    header_parts.extend(["#endif /* BIOACOUSTIC_GNN_WEIGHTS_H */", ""])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header_parts), encoding="utf-8")

    return {
        "folded_params_total": folded_params_total,
        "total_weights_int8": total_weights,
        "total_scales_f32": total_scales,
        "total_biases_and_eps_f32": total_biases + len(gine_eps),
        "flash_int8_bytes": flash_int8_bytes,
        "flash_int8_kb": round(flash_int8_bytes / 1024.0, 2),
        "header_file_kb": round(out_path.stat().st_size / 1024.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "best_model.pt")
    ap.add_argument("--config", type=Path, default=ROOT / "artifacts" / "model_config.json")
    ap.add_argument("--out", type=Path, default=ROOT / "firmware" / "bioacoustic_gnn_weights.h")
    args = ap.parse_args()

    stats = export_c_header(args.checkpoint, args.config, args.out)
    print(
        f"Exported {args.out} ({stats['header_file_kb']} KB source) | "
        f"Folded params: {stats['folded_params_total']:,} | "
        f"INT8 Flash: {stats['flash_int8_kb']} KB ({stats['flash_int8_bytes']:,} B)"
    )


if __name__ == "__main__":
    main()
