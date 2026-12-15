"""Build standalone Kaggle CPU Dataset Builder script kaggle_runner/dataset_builder/dataset_pipeline.py."""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path
import py_compile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
SRC_DIR = ROOT / "src"
OUT_PATH = Path(__file__).resolve().parent / "dataset_builder" / "dataset_pipeline.py"

TEMPLATE = '''"""Auto-generated Kaggle CPU pipeline: fetch 25 species from Xeno-canto & build dataset.pt."""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

SRC_ZIP_B64 = "__SRC_ZIP_B64__"
XC_KEY_B64 = "__XC_KEY_B64__"
LIMIT_PER_SPECIES = __LIMIT__
API_DELAY_SEC = __DELAY__
DOWNLOAD_WORKERS = __WORKERS__
ALLOW_QC = __ALLOW_QC__
CLEAN_PRIORITY = __CLEAN_PRIORITY__
POOL_MULT = __POOL_MULT__

IS_KAGGLE = Path("/kaggle/working").exists()
OUTPUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "kaggle_dataset_output"
PROJECT_DIR = Path("/tmp/bioacoustic_gnn_ds") if IS_KAGGLE else Path.cwd() / "kaggle_tmp_ds"


def run_logged(cmd: list[str], cwd: Path, log_fh) -> None:
    """Run command, streaming combined stdout/stderr to console and build_dataset.log."""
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

    xc_key = base64.b64decode(XC_KEY_B64.encode("ascii")).decode("utf-8").strip()
    if not xc_key:
        raise RuntimeError("Embedded XC_API_KEY is empty.")
    (project_dir / ".env").write_text(f"XC_API_KEY={xc_key}\\n", encoding="utf-8")
    return extracted


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / "build_dataset.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_fh:
        log_fh.write("BioacousticGNN 25-Species Kaggle CPU Dataset Builder Started\\n")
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

        run_logged(
            [
                sys.executable,
                "-u",
                "src/data_pipeline.py",
                "--limit",
                str(LIMIT_PER_SPECIES),
                "--delay",
                str(API_DELAY_SEC),
                "--workers",
                str(DOWNLOAD_WORKERS),
                "--allow-qc" if ALLOW_QC else "--no-allow-qc",
                "--clean-priority" if CLEAN_PRIORITY else "--no-clean-priority",
                "--pool-mult",
                str(POOL_MULT),
            ],
            cwd=PROJECT_DIR,
            log_fh=log_fh,
        )
        run_logged(
            [sys.executable, "-u", "src/graph_builder.py"],
            cwd=PROJECT_DIR,
            log_fh=log_fh,
        )

        outputs = [
            PROJECT_DIR / "data" / "graphs" / "dataset.pt",
            PROJECT_DIR / "data" / "graphs" / "dataset_manifest.json",
            PROJECT_DIR / "data" / "processed" / "download_stats.json",
        ]
        for src_file in outputs:
            if src_file.is_file():
                dst_file = OUTPUT_DIR / src_file.name
                shutil.copy2(src_file, dst_file)
                cp_msg = f"Copied {src_file.name} -> {dst_file}\\n"
                sys.stdout.write(cp_msg)
                log_fh.write(cp_msg)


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
    ap.add_argument("--limit", type=int, default=200, help="Target recordings per species")
    ap.add_argument("--delay", type=float, default=0.30, help="Xeno-canto API delay (s)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel audio download workers")
    ap.add_argument(
        "--allow-qc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow q:C fallback when q:A+q:B < limit",
    )
    ap.add_argument(
        "--clean-priority",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prioritize solo/song A/B recordings ahead of multi-species or q:C",
    )
    ap.add_argument("--pool-mult", type=int, default=3, help="Metadata pool multiplier per quality tier")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    xc_key = read_xc_api_key(ENV_PATH)
    src_zip_b64, packed_files = pack_src_zip_b64(SRC_DIR)
    xc_key_b64 = base64.b64encode(xc_key.encode("utf-8")).decode("ascii")

    rendered = (
        TEMPLATE.replace("__SRC_ZIP_B64__", src_zip_b64)
        .replace("__XC_KEY_B64__", xc_key_b64)
        .replace("__LIMIT__", str(args.limit))
        .replace("__DELAY__", str(args.delay))
        .replace("__WORKERS__", str(args.workers))
        .replace("__ALLOW_QC__", str(bool(args.allow_qc)))
        .replace("__CLEAN_PRIORITY__", str(bool(args.clean_priority)))
        .replace("__POOL_MULT__", str(args.pool_mult))
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(rendered, encoding="utf-8")
    py_compile.compile(str(OUT_PATH), doraise=True)

    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(
        f"Built {OUT_PATH} ({size_kb:.1f} KB) | limit={args.limit} "
        f"clean={args.clean_priority} qc={args.allow_qc} pool_mult={args.pool_mult} | "
        f"Packed: {', '.join(packed_files)}"
    )


if __name__ == "__main__":
    main()
