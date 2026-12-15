"""Fetch 6 open-license (CC BY / CC BY-SA) field recordings from Xeno-canto API v3 for demo/examples/.

Uses Python standard library only. Reads XC_API_KEY from .env / environment and never
logs secrets or API URLs containing ?key=. Enforces <= 300 KB per file and < 2 MB total.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import SPECIES_TO_LABEL, TAXONOMY  # noqa: E402

API_URL = "https://xeno-canto.org/api/3/recordings"
EXAMPLES_DIR = ROOT / "demo" / "examples"
CREDITS_PATH = EXAMPLES_DIR / "CREDITS.md"
MANIFEST_PATH = EXAMPLES_DIR / "examples_manifest.json"
USER_AGENT = "bioacoustic-gnn/0.2 (demo examples fetcher)"

TARGET_SPECIES: tuple[str, ...] = (
    "Strix aluco",
    "Phylloscopus collybita",
    "Phylloscopus sibilatrix",
    "Turdus merula",
    "Poecile montanus",
    "Emberiza citrinella",
)

MAX_FILE_BYTES = 300_000
MAX_TOTAL_BYTES = 2_000_000
MAX_PAGES_PER_SPECIES = 6
RETRIES = 4
RETRY_HTTP_CODES = {429, 500, 502, 503, 504}


def _load_xc_api_key(env_path: Path) -> str:
    """Read XC_API_KEY from environment or .env without echoing its value."""
    key = (os.environ.get("XC_API_KEY") or os.environ.get("XENO_CANTO_API_KEY") or "").strip()
    if key:
        return key
    if not env_path.is_file():
        raise FileNotFoundError(f"Missing {env_path}; cannot read XC_API_KEY.")
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k in {"XC_API_KEY", "XENO_CANTO_API_KEY"} and v:
            return v
    raise ValueError(f"XC_API_KEY is missing or empty in {env_path}")


def _redact(text: str, api_key: str = "") -> str:
    """Redact API keys from strings before printing or raising."""
    masked = re.sub(r"([?&]key=)[^&\s]+", r"\1***", str(text))
    if api_key:
        masked = masked.replace(api_key, "***")
    return masked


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
    """Count non-empty background species entries in Xeno-canto 'also' metadata."""
    also = rec.get("also")
    if not also:
        return 0
    if isinstance(also, str):
        return 1 if also.strip() else 0
    return sum(1 for item in also if str(item).strip())


def _parse_license(lic_raw: str | None) -> tuple[bool, int, int, str, str]:
    """Validate and rank Creative Commons license.

    Returns (allowed, has_nc, lic_rank, human_name, normalized_url).
    Rejects -nd (no derivatives) and unrecognized licenses.
    """
    if not lic_raw:
        return False, 1, 99, "", ""
    url = str(lic_raw).strip()
    if url.startswith("//"):
        url = "https:" + url
    elif url.startswith("http://"):
        url = "https://" + url[len("http://"):]

    low = url.lower()
    if "creativecommons.org/publicdomain/zero" in low:
        return True, 0, 0, "CC0 1.0", url

    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)/([0-9.]+)?", low)
    if not m:
        return False, 1, 99, "", url
    code = m.group(1)
    ver = m.group(2) or "4.0"
    parts = set(code.split("-"))
    if "nd" in parts or "by" not in parts:
        return False, 1, 99, "", url

    has_nc = 1 if "nc" in parts else 0
    if code == "by":
        rank = 0
    elif code == "by-sa":
        rank = 1
    elif code == "by-nc":
        rank = 2
    elif code == "by-nc-sa":
        rank = 3
    else:
        rank = 4
    human = f"CC {code.upper()} {ver}"
    return True, has_nc, rank, human, url


def _fetch_json_retry(url: str, api_key: str, delay: float) -> dict:
    """Fetch JSON from Xeno-canto API with exponential backoff on transient errors."""
    last_err: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in RETRY_HTTP_CODES and attempt < RETRIES:
                wait_s = max(delay, 1.0) * (2 ** (attempt - 1))
                print(f"  transient HTTP {exc.code}, retrying in {wait_s:.1f}s ...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"Xeno-canto HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_err = exc
            if attempt < RETRIES:
                wait_s = max(delay, 1.0) * (2 ** (attempt - 1))
                print(f"  transient network error ({type(exc).__name__}), retrying in {wait_s:.1f}s ...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(_redact(str(exc), api_key)) from exc
    raise RuntimeError(_redact(str(last_err), api_key))


def _query_tag(
    query: str,
    api_key: str,
    delay: float,
    max_pages: int,
    stop_on_pure_cc: int = 5,
) -> list[dict]:
    """Query Xeno-canto API v3 for a query string across up to max_pages."""
    recs: list[dict] = []
    pure_cc_short = 0
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({"query": query, "key": api_key, "page": page})
        payload = _fetch_json_retry(f"{API_URL}?{params}", api_key=api_key, delay=delay)
        if "error" in payload:
            msg = _redact(str(payload.get("message", payload["error"])), api_key)
            raise RuntimeError(f"Xeno-canto API error for '{query}': {msg}")

        page_recs = payload.get("recordings", [])
        if not page_recs:
            break
        recs.extend(page_recs)
        for rec in page_recs:
            dur = _parse_duration_sec(rec.get("length"))
            allowed, has_nc, _, _, _ = _parse_license(rec.get("lic"))
            if allowed and not has_nc and dur is not None and 3.5 <= dur <= 15.0:
                pure_cc_short += 1

        num_pages = int(payload.get("numPages", 1) or 1)
        if pure_cc_short >= stop_on_pure_cc or page >= num_pages:
            break
        time.sleep(delay)
    return recs


def _query_species_candidates(
    species: str,
    api_key: str,
    delay: float,
) -> list[dict]:
    """Collect open-license recordings prioritizing CC BY / CC BY-SA (q:A then q:B)."""
    gen, sp = species.lower().split()
    all_recs: list[dict] = []

    # Query pure CC BY / CC BY-SA (non-NC) first across q:A and q:B.
    for q_tier in ("A", "B"):
        for lic_tag in ("by", "by-sa"):
            try:
                tagged = _query_tag(
                    f"gen:{gen} sp:{sp} q:{q_tier} lic:{lic_tag}",
                    api_key=api_key,
                    delay=delay,
                    max_pages=3,
                    stop_on_pure_cc=10,
                )
                all_recs.extend(tagged)
            except RuntimeError:
                pass
            time.sleep(delay)

    # Fallback: general q:A pages in case a species lacks short <=300KB non-NC files.
    non_nc_ready = sum(
        1
        for r in all_recs
        if _parse_license(r.get("lic"))[0]
        and _parse_license(r.get("lic"))[1] == 0
        and (_parse_duration_sec(r.get("length")) or 0.0) <= 25.0
        and (_parse_duration_sec(r.get("length")) or 0.0) >= 3.5
    )
    if non_nc_ready < 3:
        all_recs.extend(
            _query_tag(
                f"gen:{gen} sp:{sp} q:A",
                api_key=api_key,
                delay=delay,
                max_pages=4,
                stop_on_pure_cc=5,
            )
        )
    return all_recs


def _select_ranked_candidates(recs: list[dict], max_dur_sec: float) -> list[tuple[dict, dict]]:
    """Filter and rank candidate recordings by non-NC open license, quality, solo, and duration."""
    ranked: list[tuple[tuple[int, int, int, int, int, float], dict, dict]] = []
    seen: set[str] = set()
    for rec in recs:
        rec_id = re.sub(r"[^0-9]", "", str(rec.get("id", "")))
        if not rec_id or rec_id in seen:
            continue
        seen.add(rec_id)

        dur = _parse_duration_sec(rec.get("length"))
        if dur is None or dur < 3.5 or dur > max_dur_sec:
            continue

        file_url = str(rec.get("file") or "").strip()
        if not file_url:
            continue

        allowed, has_nc, lic_rank, lic_name, lic_url = _parse_license(rec.get("lic"))
        if not allowed:
            continue

        q_val = str(rec.get("q") or "Z").strip().upper()
        q_rank = {"A": 0, "B": 1, "C": 2}.get(q_val, 3)
        n_also = _count_also(rec)
        not_song = 0 if "song" in str(rec.get("type") or "").lower() else 1
        sort_key = (has_nc, q_rank, lic_rank, 1 if n_also > 0 else 0, not_song, abs(dur - 8.0))
        meta = {
            "xc_id": rec_id,
            "dur": dur,
            "lic_name": lic_name,
            "lic_url": lic_url,
            "has_nc": bool(has_nc),
        }
        ranked.append((sort_key, rec, meta))

    ranked.sort(key=lambda item: item[0])
    return [(rec, meta) for _, rec, meta in ranked]


def _detect_extension(rec: dict, headers) -> str:
    """Resolve safe audio extension from Xeno-canto metadata or response headers."""
    raw_name = str(rec.get("file-name") or "").strip().lower()
    ext = Path(raw_name).suffix
    if ext in {".wav", ".mp3", ".ogg", ".flac", ".m4a"}:
        return ext
    ctype = (headers.get("Content-Type") or "").lower()
    if "wav" in ctype:
        return ".wav"
    if "ogg" in ctype:
        return ".ogg"
    if "flac" in ctype:
        return ".flac"
    return ".mp3"


def _download_under_limit(
    rec: dict,
    max_bytes: int,
    api_key: str,
    delay: float,
) -> tuple[bytes, str] | None:
    """Download audio bytes only if total size <= max_bytes (with retry on transient errors)."""
    url = str(rec.get("file") or "").strip()
    if url.startswith("//"):
        url = "https:" + url
    if not url:
        return None

    for attempt in range(1, RETRIES + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                cl_hdr = resp.headers.get("Content-Length")
                if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > max_bytes:
                    return None
                data = resp.read(max_bytes + 1)
                if not data or len(data) > max_bytes:
                    return None
                ext = _detect_extension(rec, resp.headers)
                return data, ext
        except urllib.error.HTTPError as exc:
            if exc.code in RETRY_HTTP_CODES and attempt < RETRIES:
                time.sleep(max(delay, 1.0) * (2 ** (attempt - 1)))
                continue
            print(f"  skip XC{rec.get('id')}: HTTP {exc.code}")
            return None
        except Exception as exc:
            if attempt < RETRIES:
                time.sleep(max(delay, 1.0) * (2 ** (attempt - 1)))
                continue
            print(f"  skip XC{rec.get('id')}: {_redact(str(exc), api_key)}")
            return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delay", type=float, default=0.40, help="Polite API delay in seconds")
    ap.add_argument("--max-bytes", type=int, default=MAX_FILE_BYTES, help="Max bytes per file")
    args = ap.parse_args()

    api_key = _load_xc_api_key(ROOT / ".env")
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    total_bytes = 0

    for idx, sp_name in enumerate(TARGET_SPECIES, start=1):
        sp_info = TAXONOMY[SPECIES_TO_LABEL[sp_name]]
        print(f"[{idx}/{len(TARGET_SPECIES)}] Querying {sp_name} ...")
        recs = _query_species_candidates(sp_name, api_key=api_key, delay=args.delay)

        chosen = None
        for max_dur in (15.0, 25.0, 45.0):
            candidates = _select_ranked_candidates(recs, max_dur_sec=max_dur)
            for rec, meta in candidates:
                downloaded = _download_under_limit(
                    rec,
                    max_bytes=args.max_bytes,
                    api_key=api_key,
                    delay=args.delay,
                )
                time.sleep(args.delay)
                if downloaded is None:
                    continue
                payload_bytes, ext = downloaded
                if total_bytes + len(payload_bytes) > MAX_TOTAL_BYTES:
                    continue
                chosen = (rec, meta, payload_bytes, ext)
                break
            if chosen is not None:
                break

        if chosen is None:
            raise RuntimeError(
                f"Could not find an open-license (non-ND) <= {args.max_bytes} B recording for {sp_name}"
            )

        rec, meta, payload_bytes, ext = chosen
        prefix = f"{idx:02d}_{sp_info.dirname}_XC"
        for stale in EXAMPLES_DIR.glob(f"{prefix}*"):
            stale.unlink(missing_ok=True)

        filename = f"{prefix}{meta['xc_id']}{ext}"
        out_file = EXAMPLES_DIR / filename
        out_file.write_bytes(payload_bytes)
        total_bytes += len(payload_bytes)

        recordist = str(rec.get("rec") or "Unknown").strip()
        country = str(rec.get("cnt") or "Unknown").strip()
        quality = str(rec.get("q") or "A").strip().upper()
        source_url = f"https://xeno-canto.org/{meta['xc_id']}"

        entry = {
            "filename": filename,
            "species": sp_info.scientific_name,
            "russian_name": sp_info.russian_name,
            "genus": sp_info.genus,
            "xc_id": f"XC{meta['xc_id']}",
            "recordist": recordist,
            "country": country,
            "duration_sec": round(float(meta["dur"]), 1),
            "quality": quality,
            "license_name": meta["lic_name"],
            "license_url": meta["lic_url"],
            "source_url": source_url,
            "size_bytes": len(payload_bytes),
        }
        manifest.append(entry)
        print(
            f"  saved {filename} ({len(payload_bytes) / 1024:.1f} KB, "
            f"{entry['duration_sec']}s, {entry['license_name']})"
        )

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Bioacoustic GNN Demo Audio Credits",
        "",
        "Field recordings sourced from [Xeno-canto](https://xeno-canto.org/) under Creative Commons",
        "licenses permitting redistribution and transformation (no `-ND` restrictions).",
        "",
        "| File | Species | Genus | XC ID | Recordist | Country | Length | Quality | License | Source |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :---: | :--- | :--- |",
    ]
    for item in manifest:
        lines.append(
            f"| `{item['filename']}` | *{item['species']}* ({item['russian_name']}) | "
            f"`{item['genus']}` | {item['xc_id']} | {item['recordist']} | {item['country']} | "
            f"{item['duration_sec']}s | `q:{item['quality']}` | "
            f"[{item['license_name']}]({item['license_url']}) | [{item['xc_id']}]({item['source_url']}) |"
        )
    lines.append("")
    lines.append(f"**Total bundle size:** {total_bytes / 1024.0:.1f} KB ({len(manifest)} files)")
    CREDITS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nDone: {len(manifest)} examples, total {total_bytes / 1024.0:.1f} KB -> {EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
