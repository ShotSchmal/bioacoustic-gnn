"""Thread-safe ISO C99 INT8 inference runtime via stdlib ctypes.

Compiles firmware/bgnn_infer.c on first use into a cached shared library inside
the system temp directory (without modifying firmware/) and exposes a stateless,
zero-malloc, thread-safe infer_int8() entry point.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only environments (e.g. local Windows check)
    np = None  # type: ignore[assignment]

EXPECTED_WORKSPACE_BYTES = 113216
EXPECTED_FLASH_INT8_BYTES = 108964
EXPECTED_NUM_CLASSES = 25
EXPECTED_IN_CHANNELS = 16
EXPECTED_EDGE_DIM = 3
EXPECTED_MAX_PEAKS = 90
MEL_MAP_NUMEL = 2 * 64 * 64  # 8192

_SHIM_SOURCE = """/* Auto-generated ctypes metadata shim for bgnn_infer.h. */
#include "bgnn_infer.h"

size_t bgnn_get_workspace_bytes(void);
int bgnn_get_flash_int8_bytes(void);
int bgnn_get_num_classes(void);
int bgnn_get_in_channels(void);
int bgnn_get_edge_dim(void);
int bgnn_get_max_peaks(void);

size_t bgnn_get_workspace_bytes(void) {
    return sizeof(bgnn_workspace_t);
}

int bgnn_get_flash_int8_bytes(void) {
    return BGNN_FLASH_INT8_BYTES;
}

int bgnn_get_num_classes(void) {
    return BGNN_NUM_CLASSES;
}

int bgnn_get_in_channels(void) {
    return BGNN_IN_CHANNELS;
}

int bgnn_get_edge_dim(void) {
    return BGNN_EDGE_DIM;
}

int bgnn_get_max_peaks(void) {
    return BGNN_MAX_PEAKS;
}
"""


class BgnnGraph(ctypes.Structure):
    """ctypes mirror of bgnn_graph_t from firmware/bgnn_infer.h."""

    _fields_ = [
        ("x", ctypes.POINTER(ctypes.c_float)),
        ("edge_src", ctypes.POINTER(ctypes.c_uint16)),
        ("edge_dst", ctypes.POINTER(ctypes.c_uint16)),
        ("edge_attr", ctypes.POINTER(ctypes.c_float)),
        ("num_nodes", ctypes.c_int),
        ("num_edges", ctypes.c_int),
    ]


class _LoadedRuntime:
    """Holds the compiled CDLL handle and verified model metadata."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        lib_path: Path,
        firmware_dir: Path,
        compiler: str,
        workspace_bytes: int,
        flash_int8_bytes: int,
        num_classes: int,
        in_channels: int,
        edge_dim: int,
        max_peaks: int,
    ) -> None:
        self.lib = lib
        self.lib_path = lib_path
        self.firmware_dir = firmware_dir
        self.compiler = compiler
        self.workspace_bytes = workspace_bytes
        self.flash_int8_bytes = flash_int8_bytes
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.max_peaks = max_peaks


_LOAD_LOCK = threading.Lock()
_RUNTIME: _LoadedRuntime | None = None
_DLL_DIR_HANDLES: list[Any] = []


def find_firmware_dir() -> Path:
    """Locate firmware/ containing bgnn_infer.c, bgnn_infer.h, and weights header."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "firmware",
        here.parent / "firmware",
        here,
    ]
    required = ("bgnn_infer.c", "bgnn_infer.h", "bioacoustic_gnn_weights.h")
    for cand in candidates:
        if all((cand / fname).is_file() for fname in required):
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate firmware files in: {searched}")


def _find_c_compiler() -> str:
    """Locate a working C99 compiler executable."""
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        resolved = shutil.which(env_cc) or env_cc
        if Path(resolved).is_file():
            return str(resolved)
    for name in ("gcc", "clang", "cc"):
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        mingw_fallback = Path(r"C:\mingw64\bin\gcc.exe")
        if mingw_fallback.is_file():
            return str(mingw_fallback)
    raise RuntimeError("No C99 compiler found (checked CC, gcc, clang, cc).")


def _compute_build_hash(firmware_dir: Path) -> str:
    """Hash C99 firmware sources, shim, and platform to key the cached library."""
    hasher = hashlib.sha256()
    for fname in ("bgnn_infer.c", "bgnn_infer.h", "bioacoustic_gnn_weights.h"):
        hasher.update(fname.encode("utf-8"))
        hasher.update((firmware_dir / fname).read_bytes())
    hasher.update(_SHIM_SOURCE.encode("utf-8"))
    hasher.update(sys.platform.encode("utf-8"))
    hasher.update(str(ctypes.sizeof(ctypes.c_void_p)).encode("utf-8"))
    return hasher.hexdigest()[:12]


def _build_shared_library(firmware_dir: Path, compiler: str) -> Path:
    """Compile firmware/bgnn_infer.c + shim into a cached shared library."""
    cache_dir = Path(tempfile.gettempdir()) / "bgnn_c99_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    build_hash = _compute_build_hash(firmware_dir)
    ext = ".dll" if os.name == "nt" else ".so"
    prefix = "" if os.name == "nt" else "lib"
    lib_path = cache_dir / f"{prefix}bgnn_infer_{build_hash}{ext}"
    if lib_path.is_file() and lib_path.stat().st_size > 0:
        return lib_path

    shim_path = cache_dir / f"bgnn_ctypes_shim_{build_hash}.c"
    shim_tmp = cache_dir / f"bgnn_ctypes_shim_{build_hash}.{os.getpid()}.tmp.c"
    shim_tmp.write_text(_SHIM_SOURCE, encoding="utf-8")
    os.replace(shim_tmp, shim_path)

    tmp_out = cache_dir / f"{prefix}bgnn_infer_{build_hash}.{os.getpid()}.tmp{ext}"
    cmd = [
        compiler,
        "-std=c99",
        "-O2",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pedantic",
        "-I",
        str(firmware_dir),
    ]
    if os.name == "nt":
        cmd.extend(["-Wl,--export-all-symbols", "-static-libgcc"])
    else:
        cmd.append("-fPIC")
    cmd.extend([str(firmware_dir / "bgnn_infer.c"), str(shim_path), "-lm", "-o", str(tmp_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            f"C99 shared library compilation failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr.strip()}"
        )
    os.replace(tmp_out, lib_path)
    return lib_path


def _load_runtime() -> _LoadedRuntime:
    """Lazily compile, load, and verify the C99 runtime under a lock."""
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME

    with _LOAD_LOCK:
        if _RUNTIME is not None:
            return _RUNTIME

        firmware_dir = find_firmware_dir()
        compiler = _find_c_compiler()
        lib_path = _build_shared_library(firmware_dir, compiler)

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            cc_dir = Path(compiler).resolve().parent
            if cc_dir.is_dir():
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(str(cc_dir)))
                except OSError:
                    pass

        lib = ctypes.CDLL(str(lib_path))

        lib.bgnn_get_workspace_bytes.argtypes = []
        lib.bgnn_get_workspace_bytes.restype = ctypes.c_size_t
        lib.bgnn_get_flash_int8_bytes.argtypes = []
        lib.bgnn_get_flash_int8_bytes.restype = ctypes.c_int
        lib.bgnn_get_num_classes.argtypes = []
        lib.bgnn_get_num_classes.restype = ctypes.c_int
        lib.bgnn_get_in_channels.argtypes = []
        lib.bgnn_get_in_channels.restype = ctypes.c_int
        lib.bgnn_get_edge_dim.argtypes = []
        lib.bgnn_get_edge_dim.restype = ctypes.c_int
        lib.bgnn_get_max_peaks.argtypes = []
        lib.bgnn_get_max_peaks.restype = ctypes.c_int

        lib.bgnn_infer_int8.argtypes = [
            ctypes.POINTER(BgnnGraph),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.bgnn_infer_int8.restype = ctypes.c_int
        lib.bgnn_argmax.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        lib.bgnn_argmax.restype = ctypes.c_int

        ws_bytes = int(lib.bgnn_get_workspace_bytes())
        flash_bytes = int(lib.bgnn_get_flash_int8_bytes())
        num_classes = int(lib.bgnn_get_num_classes())
        in_channels = int(lib.bgnn_get_in_channels())
        edge_dim = int(lib.bgnn_get_edge_dim())
        max_peaks = int(lib.bgnn_get_max_peaks())

        if ws_bytes > 131072 or ws_bytes != EXPECTED_WORKSPACE_BYTES:
            raise AssertionError(
                f"Unexpected bgnn_workspace_t size: {ws_bytes} (expected {EXPECTED_WORKSPACE_BYTES})"
            )
        if flash_bytes != EXPECTED_FLASH_INT8_BYTES:
            raise AssertionError(
                f"Unexpected BGNN_FLASH_INT8_BYTES: {flash_bytes} (expected {EXPECTED_FLASH_INT8_BYTES})"
            )
        if num_classes != EXPECTED_NUM_CLASSES:
            raise AssertionError(f"Unexpected BGNN_NUM_CLASSES: {num_classes}")
        if in_channels != EXPECTED_IN_CHANNELS:
            raise AssertionError(f"Unexpected BGNN_IN_CHANNELS: {in_channels}")
        if edge_dim != EXPECTED_EDGE_DIM:
            raise AssertionError(f"Unexpected BGNN_EDGE_DIM: {edge_dim}")
        if max_peaks != EXPECTED_MAX_PEAKS:
            raise AssertionError(f"Unexpected BGNN_MAX_PEAKS: {max_peaks}")

        _RUNTIME = _LoadedRuntime(
            lib=lib,
            lib_path=lib_path,
            firmware_dir=firmware_dir,
            compiler=compiler,
            workspace_bytes=ws_bytes,
            flash_int8_bytes=flash_bytes,
            num_classes=num_classes,
            in_channels=in_channels,
            edge_dim=edge_dim,
            max_peaks=max_peaks,
        )
        return _RUNTIME


def get_runtime_info() -> dict[str, Any]:
    """Return metadata about the compiled C99 shared library and MCU envelope."""
    rt = _load_runtime()
    return {
        "library_path": str(rt.lib_path),
        "firmware_dir": str(rt.firmware_dir),
        "compiler": rt.compiler,
        "workspace_bytes": rt.workspace_bytes,
        "workspace_kb": round(rt.workspace_bytes / 1024.0, 2),
        "flash_int8_bytes": rt.flash_int8_bytes,
        "flash_int8_kb": round(rt.flash_int8_bytes / 1024.0, 2),
        "num_classes": rt.num_classes,
        "in_channels": rt.in_channels,
        "edge_dim": rt.edge_dim,
        "max_peaks": rt.max_peaks,
    }


def _flatten_matrix(data: Any, expected_cols: int, name: str) -> tuple[list[float], int]:
    """Flatten a 2D sequence or 1D sequence into row-major floats without numpy."""
    if not data:
        return [], 0
    first = data[0]
    if isinstance(first, (list, tuple)):
        rows = len(data)
        flat: list[float] = []
        for row in data:
            if len(row) != expected_cols:
                raise ValueError(f"{name} row width {len(row)} != {expected_cols}")
            flat.extend(float(v) for v in row)
        return flat, rows
    total = len(data)
    if total % expected_cols != 0:
        raise ValueError(f"{name} length {total} not divisible by {expected_cols}")
    return [float(v) for v in data], total // expected_cols


def _flatten_1d(data: Any) -> list[Any]:
    """Flatten a nested or 1D sequence into a flat list without numpy."""
    if not data:
        return []
    out: list[Any] = []
    stack = [data]
    while stack:
        item = stack.pop(0)
        if isinstance(item, (list, tuple)):
            stack = list(item) + stack
        else:
            out.append(item)
    return out


def infer_int8(
    x: Any,
    edge_src: Any,
    edge_dst: Any,
    edge_attr: Any,
    mel_map: Any,
) -> tuple[Any, float]:
    """Run thread-safe C99 INT8 inference on one 3s chunk graph + mel_map.

    Returns (logits, c99_ms) where logits is a float32 np.ndarray of shape (25,)
    when numpy is available, or a 25-element Python list[float] otherwise.
    """
    rt = _load_runtime()
    ws_buf = ctypes.create_string_buffer(rt.workspace_bytes)

    if np is not None:
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        if x_arr.ndim != 2 or x_arr.shape[1] != rt.in_channels:
            raise ValueError(f"Expected x shape (N, {rt.in_channels}), got {x_arr.shape}")
        if x_arr.shape[0] <= 0:
            raise ValueError("Graph must have at least 1 node (use dummy zero node for no_peaks).")
        num_nodes = min(int(x_arr.shape[0]), rt.max_peaks)

        mel_arr = np.ascontiguousarray(mel_map, dtype=np.uint8)
        if mel_arr.size != MEL_MAP_NUMEL:
            raise ValueError(f"Expected mel_map with {MEL_MAP_NUMEL} uint8 elements, got {mel_arr.size}")

        src_arr = np.ascontiguousarray(edge_src, dtype=np.uint16).ravel()
        dst_arr = np.ascontiguousarray(edge_dst, dtype=np.uint16).ravel()
        eattr_arr = np.ascontiguousarray(edge_attr, dtype=np.float32)
        num_edges = int(src_arr.size)
        if dst_arr.size != num_edges:
            raise ValueError(f"edge_src ({num_edges}) and edge_dst ({dst_arr.size}) length mismatch")
        if num_edges > 0:
            if eattr_arr.ndim != 2 or eattr_arr.shape != (num_edges, rt.edge_dim):
                raise ValueError(
                    f"Expected edge_attr shape ({num_edges}, {rt.edge_dim}), got {eattr_arr.shape}"
                )
            src_ptr = src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            dst_ptr = dst_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            eattr_ptr = eattr_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            src_ptr = None
            dst_ptr = None
            eattr_ptr = None

        logits_arr = np.empty(rt.num_classes, dtype=np.float32)
        graph = BgnnGraph(
            x=x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            edge_src=src_ptr,
            edge_dst=dst_ptr,
            edge_attr=eattr_ptr,
            num_nodes=num_nodes,
            num_edges=num_edges,
        )
        mel_ptr = mel_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = logits_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        t0 = time.perf_counter()
        rc = rt.lib.bgnn_infer_int8(ctypes.byref(graph), mel_ptr, ws_buf, out_ptr)
        c99_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise RuntimeError(f"bgnn_infer_int8 failed with code {rc}")
        return logits_arr, c99_ms

    # Pure-stdlib path (used when numpy is unavailable, e.g. local Python 3.15 verification).
    x_flat, num_nodes = _flatten_matrix(x, rt.in_channels, "x")
    if num_nodes <= 0:
        raise ValueError("Graph must have at least 1 node (use dummy zero node for no_peaks).")
    num_nodes = min(num_nodes, rt.max_peaks)

    src_list = [int(v) for v in _flatten_1d(edge_src)]
    dst_list = [int(v) for v in _flatten_1d(edge_dst)]
    num_edges = len(src_list)
    if len(dst_list) != num_edges:
        raise ValueError(f"edge_src ({num_edges}) and edge_dst ({len(dst_list)}) length mismatch")

    mel_list = [int(v) & 0xFF for v in _flatten_1d(mel_map)]
    if len(mel_list) != MEL_MAP_NUMEL:
        raise ValueError(f"Expected mel_map with {MEL_MAP_NUMEL} uint8 elements, got {len(mel_list)}")

    x_c = (ctypes.c_float * len(x_flat))(*x_flat)
    mel_c = (ctypes.c_uint8 * MEL_MAP_NUMEL)(*mel_list)
    if num_edges > 0:
        eattr_flat, eattr_rows = _flatten_matrix(edge_attr, rt.edge_dim, "edge_attr")
        if eattr_rows != num_edges:
            raise ValueError(f"edge_attr rows ({eattr_rows}) != num_edges ({num_edges})")
        src_c = (ctypes.c_uint16 * num_edges)(*src_list)
        dst_c = (ctypes.c_uint16 * num_edges)(*dst_list)
        eattr_c = (ctypes.c_float * len(eattr_flat))(*eattr_flat)
    else:
        src_c = None
        dst_c = None
        eattr_c = None

    logits_c = (ctypes.c_float * rt.num_classes)()
    graph = BgnnGraph(
        x=x_c,
        edge_src=src_c,
        edge_dst=dst_c,
        edge_attr=eattr_c,
        num_nodes=num_nodes,
        num_edges=num_edges,
    )

    t0 = time.perf_counter()
    rc = rt.lib.bgnn_infer_int8(ctypes.byref(graph), mel_c, ws_buf, logits_c)
    c99_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"bgnn_infer_int8 failed with code {rc}")
    return [float(logits_c[i]) for i in range(rt.num_classes)], c99_ms


def _f32(val: float) -> float:
    """Round Python float to IEEE-754 binary32 to mirror C99 float literals/ops."""
    return float(ctypes.c_float(val).value)


def run_parity_self_test() -> dict[str, Any]:
    """Reproduce firmware/test_bgnn_infer.c synthetic inputs and assert exact C99 parity."""
    info = get_runtime_info()
    n_nodes = 12
    in_ch = info["in_channels"]
    synth_x: list[list[float]] = []
    synth_src: list[int] = []
    synth_dst: list[int] = []
    synth_eattr: list[list[float]] = []

    for i in range(n_nodes):
        t = _f32(_f32(i) / _f32(11.0))
        f = _f32(_f32(0.25) + _f32(_f32(0.05) * _f32(math.sin(_f32(_f32(i) * _f32(0.7))))))
        row = [_f32(t - _f32(0.5)), f]
        for j in range(2, in_ch):
            row.append(_f32(_f32(0.1) + _f32(_f32(0.03) * _f32((i + j) % 7))))
        synth_x.append(row)

        for j in range(1, 6):
            dst = (i + j) % n_nodes
            dt = _f32(_f32(_f32(dst) / _f32(11.0)) - t)
            df = _f32(_f32(0.05) * _f32(j))
            dist = _f32(math.sqrt(_f32(_f32(dt * dt) + _f32(df * df))))
            synth_src.append(i)
            synth_dst.append(dst)
            synth_eattr.append([dt, df, dist])

    synth_mel = [((i * 37 + 13) & 255) for i in range(MEL_MAP_NUMEL)]

    logits_raw, c99_ms = infer_int8(synth_x, synth_src, synth_dst, synth_eattr, synth_mel)
    logits = [float(v) for v in logits_raw]
    if len(logits) != EXPECTED_NUM_CLASSES or not all(math.isfinite(v) for v in logits):
        raise AssertionError(f"Invalid logits returned by C99 runtime: {logits}")

    pred_class = max(range(len(logits)), key=lambda idx: logits[idx])
    expected_logit0 = 0.8315016
    diff_logit0 = abs(logits[0] - expected_logit0)

    assert info["workspace_bytes"] == EXPECTED_WORKSPACE_BYTES, info
    assert info["flash_int8_bytes"] == EXPECTED_FLASH_INT8_BYTES, info
    assert pred_class == 0, f"Expected PRED_CLASS == 0, got {pred_class}"
    assert diff_logit0 < 1e-6, f"LOGIT[00] mismatch: {logits[0]:.7f} (diff={diff_logit0:.2e})"

    return {
        **info,
        "pred_class": pred_class,
        "logit0": logits[0],
        "expected_logit0": expected_logit0,
        "abs_diff_logit0": diff_logit0,
        "c99_ms": round(c99_ms, 4),
    }


if __name__ == "__main__":
    result = run_parity_self_test()
    print(f"COMPILER={result['compiler']}")
    print(f"SHARED_LIB={result['library_path']}")
    print(f"WORKSPACE_BYTES={result['workspace_bytes']}")
    print(f"FLASH_INT8_BYTES={result['flash_int8_bytes']}")
    print(f"PRED_CLASS={result['pred_class']}")
    print(f"LOGIT[00]={result['logit0']:.7f} (diff={result['abs_diff_logit0']:.2e})")
    print(f"C99_CALL_MS={result['c99_ms']:.4f}")
