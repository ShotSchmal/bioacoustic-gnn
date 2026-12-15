"""Data pipeline: download Xeno-canto recordings, bandpass filter, chunk, and keep top energetic chunks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time

import librosa
import numpy as np
import requests
from scipy.signal import butter, sosfilt
import soundfile as sf

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import SPECIES, species_dirname  # noqa: E402

ROOT = SRC_DIR.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
STATS_PATH = PROC_DIR / "download_stats.json"

API_URL = "https://xeno-canto.org/api/3/recordings"  # v2 is discontinued (404); v3 needs XC_API_KEY


def _load_env(path: Path) -> None:
    """Load KEY=VALUE pairs from .env into os.environ (existing env vars win)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def _get_api_key() -> str:
    _load_env(ROOT / ".env")
    return (os.environ.get("XC_API_KEY") or os.environ.get("XENO_CANTO_API_KEY") or "").strip()


def _redact_key(text: str, api_key: str = "") -> str:
    """Mask API key query parameter or raw literal in any logged URL or exception message."""
    masked = re.sub(r"([?&]key=)[^&\s]+", r"\1***", str(text))
    if api_key:
        masked = masked.replace(api_key, "***")
    return masked


# Edge MCU target: board ADC samples >= 48 kHz / 16-bit with 80-100 Hz hardware HPF
# and streams decimated frames to SR = 22050 Hz without holding 3 s raw PCM in SRAM.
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
HOP_LEN = int((CHUNK_SEC - OVERLAP_SEC) * SR)
RMS_FRACTION = 0.20
MAX_CHUNKS_PER_REC = 8
DEFAULT_DELAY = 0.35
RETRIES = 4
HEADERS = {"User-Agent": "bioacoustic-gnn/0.2 (research project)"}

log = logging.getLogger("data_pipeline")


def _get(url: str, delay: float = DEFAULT_DELAY, redact_secret: str = "", **kwargs):
    """GET with retries, HTTP 429 Retry-After handling, and key-redacted error logs."""
    for attempt in range(1, RETRIES + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30, **kwargs)
            if r.status_code == 429:
                retry_after = float(r.headers.get("Retry-After", delay * (2 ** attempt)))
                log.warning(
                    "Rate limited (429) on %s; sleeping %.1fs",
                    _redact_key(url, redact_secret),
                    retry_after,
                )
                time.sleep(max(retry_after, 1.0))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            log.warning(
                "Request failed (%s/%s) %s: %s",
                attempt,
                RETRIES,
                _redact_key(url, redact_secret),
                _redact_key(str(e), redact_secret),
            )
            time.sleep(max(delay, 0.5) * (2 ** attempt))
    return None


def _parse_duration_sec(length_str: str | None) -> float | None:
    """Parse Xeno-canto length string ('MM:SS', 'H:MM:SS', or 'SS') to seconds."""
    if length_str is None:
        return None
    text = str(length_str).strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) > 3:
        return None
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        return None
    if any(not math.isfinite(v) or v < 0 for v in vals):
        return None
    if len(vals) == 1:
        return vals[0]
    if len(vals) == 2:
        return vals[0] * 60.0 + vals[1]
    return vals[0] * 3600.0 + vals[1] * 60.0 + vals[2]


def _count_also(rec: dict) -> int:
    """Count non-empty background species names in Xeno-canto 'also' metadata."""
    also = rec.get("also")
    if not also:
        return 0
    if isinstance(also, str):
        return 1 if also.strip() else 0
    return sum(1 for item in also if str(item).strip())


def _is_song(rec: dict) -> bool:
    """Return True if Xeno-canto vocalization type metadata includes song."""
    return "song" in str(rec.get("type") or "").lower()


def _recording_priority_key(rec: dict) -> tuple[int, int, int, int, int]:
    """Order recordings cleanly: solo A/B songs first, multi-species later, q:C fallback last."""
    q = str(rec.get("q") or "Z").strip().upper()
    q_rank = {"A": 0, "B": 1, "C": 2}.get(q, 3)
    is_qc = 1 if q_rank >= 2 else 0
    n_also = _count_also(rec)
    has_bg = 0 if n_also == 0 else (1 if n_also == 1 else 2)
    not_song = 0 if _is_song(rec) else 1
    return (is_qc, has_bg, not_song, q_rank, n_also)


def _query_recordings(
    species: str,
    quality: str,
    limit: int,
    seen_ids: set[str],
    api_key: str,
    delay: float = DEFAULT_DELAY,
) -> list[dict]:
    """Query Xeno-canto API v3 for a given species and quality rating (e.g. 'A', 'B', 'C')."""
    gen, sp = species.lower().split()
    query = f"gen:{gen} sp:{sp} q:{quality}"
    found: list[dict] = []
    page = 1
    while len(found) < limit:
        r = _get(
            API_URL,
            delay=delay,
            redact_secret=api_key,
            params={"query": query, "key": api_key, "page": page},
        )
        time.sleep(delay)
        if r is None:
            break
        try:
            data = r.json()
        except ValueError:
            log.error("Invalid JSON from API for %s (q:%s)", species, quality)
            break
        if "error" in data:
            log.error("API error for %s (q:%s): %s", species, quality, data.get("message", data["error"]))
            break
        recs = data.get("recordings", [])
        for rec in recs:
            rec_id = str(rec.get("id", ""))
            if not rec_id or rec_id in seen_ids:
                continue
            dur = _parse_duration_sec(rec.get("length"))
            if dur is not None and dur < CHUNK_SEC:
                continue
            seen_ids.add(rec_id)
            if not rec.get("q"):
                rec["q"] = quality
            found.append(rec)
            if len(found) >= limit:
                break
        if page >= int(data.get("numPages", 1)) or not recs:
            break
        page += 1
    return found


def fetch_recordings(
    species: str,
    limit: int,
    api_key: str,
    delay: float = DEFAULT_DELAY,
    clean_priority: bool = True,
    allow_qc: bool = True,
    pool_mult: int = 3,
) -> tuple[list[dict], dict[str, int]]:
    """Query API and rank clean solo/song A/B recordings ahead of background-species or q:C fallback."""
    seen_ids: set[str] = set()
    if clean_priority:
        pool_limit = min(max(limit * max(pool_mult, 1), limit), 600)
        found = _query_recordings(
            species, quality="A", limit=pool_limit, seen_ids=seen_ids, api_key=api_key, delay=delay
        )
        solo_a = [r for r in found if _count_also(r) == 0]
        if len(solo_a) < limit or len(found) < limit:
            extra_b = _query_recordings(
                species, quality="B", limit=pool_limit, seen_ids=seen_ids, api_key=api_key, delay=delay
            )
            found.extend(extra_b)
        if allow_qc and len(found) < limit:
            extra_c = _query_recordings(
                species, quality="C", limit=pool_limit, seen_ids=seen_ids, api_key=api_key, delay=delay
            )
            found.extend(extra_c)
        found.sort(key=_recording_priority_key)
        selected = found[:limit]
    else:
        found = _query_recordings(
            species, quality="A", limit=limit, seen_ids=seen_ids, api_key=api_key, delay=delay
        )
        if len(found) < limit:
            found.extend(
                _query_recordings(
                    species, quality="B", limit=limit - len(found), seen_ids=seen_ids, api_key=api_key, delay=delay
                )
            )
        if allow_qc and len(found) < limit:
            found.extend(
                _query_recordings(
                    species, quality="C", limit=limit - len(found), seen_ids=seen_ids, api_key=api_key, delay=delay
                )
            )
        selected = found[:limit]

    meta_counts = {
        "q_a": sum(1 for r in selected if str(r.get("q") or "").strip().upper() == "A"),
        "q_b": sum(1 for r in selected if str(r.get("q") or "").strip().upper() == "B"),
        "q_c": sum(1 for r in selected if str(r.get("q") or "").strip().upper() == "C"),
        "solo_recs": sum(1 for r in selected if _count_also(r) == 0),
        "song_recs": sum(1 for r in selected if _is_song(r)),
    }
    log.info(
        "%s: selected %d/%d recs (q:A=%d, q:B=%d, q:C=%d, solo=%d, song=%d)",
        species,
        len(selected),
        limit,
        meta_counts["q_a"],
        meta_counts["q_b"],
        meta_counts["q_c"],
        meta_counts["solo_recs"],
        meta_counts["song_recs"],
    )
    return selected, meta_counts


def _download_one(rec: dict, out_dir: Path, delay: float) -> Path | None:
    """Download one recording unless already cached on disk."""
    url = rec.get("file") or ""
    if url.startswith("//"):
        url = "https:" + url
    if not url:
        return None
    rec_id = re.sub(r"[^A-Za-z0-9_-]", "", str(rec.get("id", "")))
    if not rec_id:
        return None
    raw_ext = os.path.splitext(rec.get("file-name") or "")[1].lower()
    ext = raw_ext if raw_ext in {".mp3", ".wav", ".ogg", ".flac", ".m4a"} else ".mp3"
    path = out_dir / f"XC{rec_id}{ext}"
    if path.exists() and path.stat().st_size > 0:
        return path
    r = _get(url, delay=delay)
    if r is None or not r.content:
        return None
    path.write_bytes(r.content)
    return path


def download(
    species: str,
    limit: int,
    api_key: str,
    delay: float = DEFAULT_DELAY,
    workers: int = 4,
    clean_priority: bool = True,
    allow_qc: bool = True,
    pool_mult: int = 3,
) -> tuple[list[Path], dict[str, int]]:
    """Fetch metadata and download recordings for one species."""
    out = RAW_DIR / species_dirname(species)
    out.mkdir(parents=True, exist_ok=True)
    recs, meta_counts = fetch_recordings(
        species,
        limit,
        api_key=api_key,
        delay=delay,
        clean_priority=clean_priority,
        allow_qc=allow_qc,
        pool_mult=pool_mult,
    )

    paths: list[Path] = []
    if workers <= 1:
        for rec in recs:
            p = _download_one(rec, out, delay=delay)
            if p is not None:
                paths.append(p)
            time.sleep(delay)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_one, rec, out, delay) for rec in recs]
            for fut in as_completed(futures):
                p = fut.result()
                if p is not None:
                    paths.append(p)
        paths.sort()

    log.info("%s: %d raw files ready", species, len(paths))
    return paths, meta_counts


def process_file(path: Path, out_dir: Path) -> int:
    """Load up to 90 s mono 22050 Hz, bandpass 250-8000 Hz, cut 3 s chunks, keep top-8 by RMS."""
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=MAX_AUDIO_SEC)
    except Exception as e:
        log.error("Cannot decode %s: %s", path.name, e)
        return 0
    if len(y) < CHUNK_LEN:
        return 0
    # Strict DSP invariant: apply 250-8000 Hz Butterworth bandpass BEFORE chunking & RMS.
    y = sosfilt(_BANDPASS_SOS, y).astype(np.float32)
    chunks = [y[i:i + CHUNK_LEN] for i in range(0, len(y) - CHUNK_LEN + 1, HOP_LEN)]
    rms = np.array([np.sqrt(np.mean(c ** 2)) for c in chunks])
    threshold = RMS_FRACTION * rms.max()
    candidates = [
        (idx, c, float(e))
        for idx, (c, e) in enumerate(zip(chunks, rms))
        if e >= threshold and e > 0
    ]
    if len(candidates) > MAX_CHUNKS_PER_REC:
        candidates = sorted(candidates, key=lambda item: item[2], reverse=True)[:MAX_CHUNKS_PER_REC]
        candidates.sort(key=lambda item: item[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{path.stem}_*.wav"):
        old.unlink(missing_ok=True)

    saved = 0
    for idx, c, _ in candidates:
        sf.write(out_dir / f"{path.stem}_{idx:03d}.wav", c, SR, subtype="PCM_16")
        saved += 1
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=60, help="Recordings per species")
    ap.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="API delay in seconds")
    ap.add_argument("--workers", type=int, default=4, help="Parallel download threads per species")
    ap.add_argument(
        "--allow-qc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow q:C recordings only when q:A+q:B < limit (default: enabled)",
    )
    ap.add_argument(
        "--clean-priority",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prioritize solo/song A/B recordings ahead of multi-species or q:C (default: enabled)",
    )
    ap.add_argument("--pool-mult", type=int, default=3, help="Metadata pool multiplier per quality tier")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    api_key = _get_api_key()
    if not api_key:
        ap.error("set XC_API_KEY env var (Xeno-canto API v3 key, https://xeno-canto.org/account)")

    stats: dict[str, dict[str, int]] = {}
    proc_workers = min(4, max(args.workers, 1))
    for sp in SPECIES:
        paths, meta_counts = download(
            sp,
            limit=args.limit,
            api_key=api_key,
            delay=args.delay,
            workers=args.workers,
            clean_priority=args.clean_priority,
            allow_qc=args.allow_qc,
            pool_mult=args.pool_mult,
        )
        out_dir = PROC_DIR / species_dirname(sp)
        out_dir.mkdir(parents=True, exist_ok=True)
        if proc_workers <= 1 or len(paths) <= 1:
            n_chunks = sum(process_file(p, out_dir) for p in paths)
        else:
            with ThreadPoolExecutor(max_workers=proc_workers) as pool:
                futs = [pool.submit(process_file, p, out_dir) for p in paths]
                n_chunks = sum(fut.result() for fut in futs)
        stats[sp] = {
            **meta_counts,
            "raw_files": len(paths),
            "processed_wav": n_chunks,
        }

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(
        json.dumps(
            {
                "limit_per_species": args.limit,
                "clean_priority": args.clean_priority,
                "allow_qc": args.allow_qc,
                "pool_mult": args.pool_mult,
                "sr_hz": SR,
                "bandpass_hz": [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
                "max_chunks_per_rec": MAX_CHUNKS_PER_REC,
                "species": stats,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nSpecies | q:A | q:B | q:C | solo | song | raw files | processed .wav")
    for sp, s in stats.items():
        print(
            f"{sp} | {s['q_a']} | {s['q_b']} | {s['q_c']} | "
            f"{s['solo_recs']} | {s['song_recs']} | {s['raw_files']} | {s['processed_wav']}"
        )
    total_raw = sum(v["raw_files"] for v in stats.values())
    total_wav = sum(v["processed_wav"] for v in stats.values())
    total_qc = sum(v["q_c"] for v in stats.values())
    total_solo = sum(v["solo_recs"] for v in stats.values())
    total_song = sum(v["song_recs"] for v in stats.values())
    print(f"TOTAL | - | - | {total_qc} | {total_solo} | {total_song} | {total_raw} | {total_wav}")


if __name__ == "__main__":
    main()
