"""Assemble a self-contained Hugging Face Spaces Gradio bundle in hf_space_dist/.

Pure stdlib script. Copies the C99-backed Gradio demo, firmware C99 sources,
taxonomy registry, and CC-licensed example audio, generates Spaces README.md,
and runs a strict leak/hygiene audit on the output bundle.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent

HF_README_CONTENT = """---
title: Bioacoustic GNN v4.1 (ISO C99 INT8)
emoji: 🦉
colorFrom: indigo
colorTo: emerald
sdk: gradio
sdk_version: "5.29.0"
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Bioacoustic GNN (`v4.1`) — ISO C99 INT8 Bird Call Classifier

Interactive CPU demo of an autonomous Edge MCU bird vocalization classifier covering
**25 species (5 genera x 5 closely related species)**:
`Strix`, `Phylloscopus`, `Turdus`, `Poecile`, and `Emberiza`.

## What Runs Under the Hood
- **Zero PyTorch / PyTorch Geometric at runtime:** inference executes natively inside
  `firmware/bgnn_infer.c` (ISO C99, zero `malloc`, `bgnn_workspace_t = 113,216 B` SRAM,
  `108,964 B` per-channel `INT8` weights) compiled once to a shared library and called
  via Python `ctypes`.
- **Exact `v4.1` Streaming DSP Contract:** mono `22,050 Hz` resample, 4th-order
  Butterworth `250-8000 Hz` bandpass strictly pre-RMS, top-8 energetic 3s chunks,
  `64`-band Slaney mel spectrogram, `k=5` acoustic event graph (`16` node features +
  `3` edge features), and `[2, 64, 64] uint8` spectral map for `MicroSpec2D-SE`.
- **Edge MCU Envelope (`v4.1`):** `95,857` params (`93,601` BN-folded) | `110.56 KB`
  static SRAM | `106.41 KB` INT8 Flash | `212.93 ms` latency @ `80 MHz` Cortex-M4F/M33.

Source repository: [ShotSchmal/bioacoustic-gnn](https://github.com/ShotSchmal/bioacoustic-gnn)  
Demo audio credits & Creative Commons licenses: [`examples/CREDITS.md`](examples/CREDITS.md)
"""


def _read_optional_secret(env_path: Path) -> str:
    """Read XC_API_KEY only so we can verify it never leaked into the Space bundle."""
    env_val = (os.environ.get("XC_API_KEY") or os.environ.get("XENO_CANTO_API_KEY") or "").strip()
    if env_val:
        return env_val
    if not env_path.is_file():
        return ""
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k in {"XC_API_KEY", "XENO_CANTO_API_KEY"} and v:
            return v
    return ""


def _audit_bundle(out_dir: Path, api_key: str) -> None:
    """Verify the generated Space directory contains zero secrets, host paths, or torch deps."""
    text_exts = {".py", ".md", ".txt", ".c", ".h", ".json", ".yml", ".yaml"}
    forbidden_literals = ("C:\\Users", "C:/Users", "OneDrive", "?key=", "&key=")

    for path in out_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.name == ".env" or path.name.startswith(".env."):
            raise RuntimeError(f"Forbidden secret file in bundle: {path}")
        if path.suffix.lower() not in text_exts:
            continue

        content = path.read_text(encoding="utf-8", errors="replace")
        for pat in forbidden_literals:
            if pat.lower() in content.lower():
                raise RuntimeError(f"Forbidden path/query pattern '{pat}' found in {path}")
        if api_key and len(api_key) >= 8 and api_key in content:
            raise RuntimeError(f"XC_API_KEY secret leaked into {path}")

    req_path = out_dir / "requirements.txt"
    for line in req_path.read_text(encoding="utf-8").splitlines():
        pkg = re.split(r"[<>=!~;\s]+", line.strip().lower())[0]
        if pkg in {"torch", "torchvision", "torchaudio", "torch_geometric", "torch-geometric"}:
            raise RuntimeError(f"Forbidden dependency '{line}' in {req_path}")


def build_space(out_dir: Path) -> dict[str, int]:
    """Assemble the flat HF Space directory and return summary statistics."""
    resolved_out = out_dir.resolve()
    if resolved_out == ROOT.resolve():
        raise ValueError("Output directory cannot be the repository root.")

    if resolved_out.exists():
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    demo_files = ("app.py", "c99_runtime.py", "dsp_bridge.py", "requirements.txt", "packages.txt")
    for fname in demo_files:
        src = ROOT / "demo" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required demo file: {src}")
        shutil.copy2(src, resolved_out / fname)

    fw_out = resolved_out / "firmware"
    fw_out.mkdir(parents=True, exist_ok=True)
    for fname in ("bgnn_infer.c", "bgnn_infer.h", "bioacoustic_gnn_weights.h"):
        src = ROOT / "firmware" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required firmware file: {src}")
        shutil.copy2(src, fw_out / fname)

    tax_src = ROOT / "src" / "taxonomy.py"
    if not tax_src.is_file():
        raise FileNotFoundError(f"Missing taxonomy registry: {tax_src}")
    shutil.copy2(tax_src, resolved_out / "taxonomy.py")

    ex_src = ROOT / "demo" / "examples"
    ex_out = resolved_out / "examples"
    if ex_src.is_dir():
        shutil.copytree(
            ex_src,
            ex_out,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
    else:
        ex_out.mkdir(parents=True, exist_ok=True)

    readme_path = resolved_out / "README.md"
    readme_path.write_text(HF_README_CONTENT, encoding="utf-8")

    api_key = _read_optional_secret(ROOT / ".env")
    _audit_bundle(resolved_out, api_key=api_key)

    all_files = [p for p in resolved_out.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    return {"file_count": len(all_files), "total_bytes": total_bytes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "hf_space_dist", help="Output bundle directory")
    args = ap.parse_args()

    stats = build_space(args.out)
    print(
        f"HF Space bundle ready at {args.out}: "
        f"{stats['file_count']} files, {stats['total_bytes'] / 1024.0:.1f} KB (hygiene audit PASSED)"
    )


if __name__ == "__main__":
    main()
