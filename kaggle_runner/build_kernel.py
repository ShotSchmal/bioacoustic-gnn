"""Build standalone Kaggle GPU training script kaggle_runner/train_pipeline.py."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import py_compile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
SRC_DIR = ROOT / "src"
OUT_PATH = Path(__file__).resolve().parent / "train_pipeline.py"

TEMPLATE = '''"""Auto-generated standalone Kaggle GPU training & MCU profiling pipeline for BioacousticGNN."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

SRC_ZIP_B64 = "__SRC_ZIP_B64__"
XC_KEY_B64 = "__XC_KEY_B64__"
TRAIN_ARGS = __TRAIN_ARGS_JSON__
FALLBACK_LIMIT = __FALLBACK_LIMIT__

IS_KAGGLE = Path("/kaggle/working").exists()
OUTPUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "kaggle_output"
PROJECT_DIR = Path("/tmp/bioacoustic_gnn") if IS_KAGGLE else Path.cwd() / "kaggle_tmp_work"


def run_logged(cmd: list[str], cwd: Path, log_fh) -> None:
    """Run command, streaming combined stdout/stderr to console and train.log."""
    header = f"\\n>>> RUN ({cwd}): {' '.join(cmd)}\\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    log_fh.write(header)
    log_fh.flush()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fh.write(line)
        log_fh.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {' '.join(cmd)}")


def unpack_project(project_dir: Path) -> list[str]:
    """Unpack embedded src/ archive and write .env with XC_API_KEY (never logged)."""
    project_dir.mkdir(parents=True, exist_ok=True)
    raw_zip = base64.b64decode(SRC_ZIP_B64.encode("ascii"))
    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_zip), mode="r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe zip path: {member.filename}")
            target = project_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(member.filename))
            extracted.append(member.filename)

    xc_key = base64.b64decode(XC_KEY_B64.encode("ascii")).decode("utf-8").strip() if XC_KEY_B64 else ""
    if xc_key:
        (project_dir / ".env").write_text(f"XC_API_KEY={xc_key}\\n", encoding="utf-8")
    return extracted


def find_cached_dataset() -> Path | None:
    """Locate pre-cached dataset.pt attached under /kaggle/input."""
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        return None
    matches = sorted(input_root.rglob("dataset.pt"))
    return matches[0] if matches else None


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "train.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_fh:
        log_fh.write("BioacousticGNN 25-Species Kaggle GPU Runner Started\\n")
        run_logged(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "torch-geometric",
                "librosa",
                "soundfile",
                "python-dotenv",
            ],
            cwd=OUTPUT_DIR,
            log_fh=log_fh,
        )

        extracted = unpack_project(PROJECT_DIR)
        msg = f"Unpacked {len(extracted)} files into {PROJECT_DIR}: {', '.join(extracted)}\\n"
        sys.stdout.write(msg)
        log_fh.write(msg)

        cached_ds = find_cached_dataset()
        target_ds = PROJECT_DIR / "data" / "graphs" / "dataset.pt"
        used_cache = cached_ds is not None
        if used_cache:
            assert cached_ds is not None
            target_ds.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_ds, target_ds)
            cache_msg = f"Using cached dataset.pt from {cached_ds} (skipping Xeno-canto download)\\n"
            sys.stdout.write(cache_msg)
            log_fh.write(cache_msg)
            manifest_src = cached_ds.parent / "dataset_manifest.json"
            if manifest_src.is_file():
                shutil.copy2(manifest_src, OUTPUT_DIR / "dataset_manifest.json")
        else:
            run_logged(
                [sys.executable, "-u", "src/data_pipeline.py", "--limit", str(FALLBACK_LIMIT)],
                cwd=PROJECT_DIR,
                log_fh=log_fh,
            )
            run_logged(
                [sys.executable, "-u", "src/graph_builder.py"],
                cwd=PROJECT_DIR,
                log_fh=log_fh,
            )

        run_logged(
            [sys.executable, "-u", "src/train.py", *TRAIN_ARGS],
            cwd=PROJECT_DIR,
            log_fh=log_fh,
        )

        run_logged(
            [
                sys.executable,
                "-u",
                "src/edge_profiler.py",
                "--checkpoint",
                "artifacts/best_model.pt",
                "--dataset",
                "data/graphs/dataset.pt",
                "--config",
                "artifacts/model_config.json",
            ],
            cwd=PROJECT_DIR,
            log_fh=log_fh,
        )

        artifacts_to_copy = [
            PROJECT_DIR / "artifacts" / "best_model.pt",
            PROJECT_DIR / "artifacts" / "model_config.json",
            PROJECT_DIR / "artifacts" / "confusion_matrix.png",
            PROJECT_DIR / "artifacts" / "training_curves.png",
            PROJECT_DIR / "artifacts" / "metrics.json",
            PROJECT_DIR / "artifacts" / "edge_readiness_report.json",
        ]
        if not used_cache:
            artifacts_to_copy.append(PROJECT_DIR / "data" / "graphs" / "dataset.pt")
            artifacts_to_copy.append(PROJECT_DIR / "data" / "graphs" / "dataset_manifest.json")

        for src_file in artifacts_to_copy:
            if src_file.is_file():
                dst_file = OUTPUT_DIR / src_file.name
                shutil.copy2(src_file, dst_file)
                cp_msg = f"Copied {src_file.name} -> {dst_file}\\n"
                sys.stdout.write(cp_msg)
                log_fh.write(cp_msg)

        src_report_log = PROJECT_DIR / "logs" / "train.log"
        if src_report_log.is_file():
            log_fh.write("\\n--- Final Evaluation Report (logs/train.log) ---\\n")
            log_fh.write(src_report_log.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    main()
'''


def read_xc_api_key(env_path: Path) -> str:
    """Parse XC_API_KEY from local .env without printing or leaking it."""
    if not env_path.is_file():
        raise FileNotFoundError(f"Missing {env_path}; create it with XC_API_KEY=...")
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        values[k] = v
    key = (values.get("XC_API_KEY") or values.get("XENO_CANTO_API_KEY") or "").strip()
    if not key or key == "your_xeno_canto_v3_key_here":
        raise ValueError(f"XC_API_KEY missing or placeholder in {env_path}")
    return key


def pack_src_zip_b64(src_dir: Path) -> tuple[str, list[str]]:
    """Zip all .py files under src/ (excluding __pycache__) and base64-encode."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing src directory: {src_dir}")
    buf = io.BytesIO()
    packed: list[str] = []
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            arcname = (Path("src") / path.relative_to(src_dir)).as_posix()
            zf.write(path, arcname=arcname)
            packed.append(arcname)
    if not packed:
        raise RuntimeError(f"No .py files found under {src_dir}")
    return base64.b64encode(buf.getvalue()).decode("ascii"), packed


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--feature-mode",
        choices=["base", "dynamics", "hybrid", "hybrid2d"],
        default="base",
    )
    ap.add_argument("--hidden-channels", type=int, default=128)
    ap.add_argument("--head-dim", type=int, default=None)
    ap.add_argument("--spec-hidden", type=int, default=64)
    ap.add_argument("--genus-aux-weight", type=float, default=0.0)
    ap.add_argument("--center-time", action="store_true")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--edge-drop", type=float, default=0.15)
    ap.add_argument("--jitter-std", type=float, default=0.015)
    ap.add_argument("--feat-noise", type=float, default=0.0)
    ap.add_argument("--node-mask", type=float, default=0.0)
    ap.add_argument("--spec-mask", type=int, default=6)
    ap.add_argument("--spec-noise", type=float, default=0.02)
    ap.add_argument("--spec-num-masks", type=int, default=1)
    ap.add_argument("--spec-tilt", type=float, default=0.0)
    ap.add_argument("--spec-drop", type=float, default=0.0)
    ap.add_argument("--mel-time-roll", type=int, default=16)
    ap.add_argument("--mel-freq-mask", type=int, default=8)
    ap.add_argument("--mel-time-mask", type=int, default=10)
    ap.add_argument("--mel-num-masks", type=int, default=2)
    ap.add_argument("--mel-tilt", type=float, default=0.12)
    ap.add_argument("--mel-noise", type=float, default=0.02)
    ap.add_argument("--spec2d-channels", type=str, default="16,32,64,96")
    ap.add_argument("--spec2d-keep-freq-res", action="store_true")
    ap.add_argument("--spec2d-use-deltas", action="store_true")
    ap.add_argument("--spec2d-use-se", action="store_true")
    ap.add_argument("--spec2d-se-reduction", type=int, default=8)
    ap.add_argument("--oversample-pow", type=float, default=0.0)
    ap.add_argument("--top-k-avg", type=int, default=0)
    ap.add_argument("--branch-aux-weight", type=float, default=0.0)
    ap.add_argument("--mel-mixup-alpha", type=float, default=0.0)
    ap.add_argument("--mel-mixup-p", type=float, default=0.5)
    ap.add_argument("--calibrate-prior", action="store_true")
    ap.add_argument("--mixup-alpha", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fallback-limit", type=int, default=60)
    ap.add_argument(
        "--embed-xc-key",
        action="store_true",
        help="Read XC_API_KEY from .env and embed into train_pipeline.py (disabled by default)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    src_zip_b64, packed_files = pack_src_zip_b64(SRC_DIR)
    xc_key_b64 = (
        base64.b64encode(read_xc_api_key(ENV_PATH).encode("utf-8")).decode("ascii")
        if args.embed_xc_key
        else ""
    )

    train_args = [
        "--feature-mode",
        args.feature_mode,
        "--hidden-channels",
        str(args.hidden_channels),
        "--spec-hidden",
        str(args.spec_hidden),
        "--genus-aux-weight",
        str(args.genus_aux_weight),
        "--epochs",
        str(args.epochs),
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--patience",
        str(args.patience),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--dropout",
        str(args.dropout),
        "--edge-drop",
        str(args.edge_drop),
        "--jitter-std",
        str(args.jitter_std),
        "--feat-noise",
        str(args.feat_noise),
        "--node-mask",
        str(args.node_mask),
        "--spec-mask",
        str(args.spec_mask),
        "--spec-noise",
        str(args.spec_noise),
        "--spec-num-masks",
        str(args.spec_num_masks),
        "--spec-tilt",
        str(args.spec_tilt),
        "--spec-drop",
        str(args.spec_drop),
        "--mel-time-roll",
        str(args.mel_time_roll),
        "--mel-freq-mask",
        str(args.mel_freq_mask),
        "--mel-time-mask",
        str(args.mel_time_mask),
        "--mel-num-masks",
        str(args.mel_num_masks),
        "--mel-tilt",
        str(args.mel_tilt),
        "--mel-noise",
        str(args.mel_noise),
        "--spec2d-channels",
        str(args.spec2d_channels),
        "--spec2d-se-reduction",
        str(args.spec2d_se_reduction),
        "--oversample-pow",
        str(args.oversample_pow),
        "--top-k-avg",
        str(args.top_k_avg),
        "--branch-aux-weight",
        str(args.branch_aux_weight),
        "--mel-mixup-alpha",
        str(args.mel_mixup_alpha),
        "--mel-mixup-p",
        str(args.mel_mixup_p),
        "--mixup-alpha",
        str(args.mixup_alpha),
        "--ema-decay",
        str(args.ema_decay),
        "--seed",
        str(args.seed),
    ]
    if args.head_dim is not None:
        train_args.extend(["--head-dim", str(args.head_dim)])
    if args.center_time:
        train_args.append("--center-time")
    if args.spec2d_keep_freq_res:
        train_args.append("--spec2d-keep-freq-res")
    if args.spec2d_use_deltas:
        train_args.append("--spec2d-use-deltas")
    if args.spec2d_use_se:
        train_args.append("--spec2d-use-se")
    if args.calibrate_prior:
        train_args.append("--calibrate-prior")

    rendered = (
        TEMPLATE.replace("__SRC_ZIP_B64__", src_zip_b64)
        .replace("__XC_KEY_B64__", xc_key_b64)
        .replace("__TRAIN_ARGS_JSON__", json.dumps(train_args))
        .replace("__FALLBACK_LIMIT__", str(args.fallback_limit))
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(rendered, encoding="utf-8")
    py_compile.compile(str(OUT_PATH), doraise=True)

    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(
        f"Built {OUT_PATH} ({size_kb:.1f} KB) | "
        f"args={' '.join(train_args)} | Packed: {', '.join(packed_files)}"
    )


if __name__ == "__main__":
    main()
