"""Pre-flight Xeno-canto API v3 availability check for 25 target species and same-genus backups.

Uses only Python standard library so it works in lightweight/headless setups without torch/numpy.
Never prints or logs XC_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from taxonomy import TAXONOMY  # noqa: E402

API_URL = "https://xeno-canto.org/api/3/recordings"
OUT_PATH = ROOT / "artifacts" / "taxonomy_preflight.json"

BACKUP_SPECIES_BY_GENUS: dict[str, list[str]] = {
    "Strix": ["Strix occidentalis", "Strix virgata", "Strix seloputo"],
    "Phylloscopus": ["Phylloscopus borealis", "Phylloscopus bonelli", "Phylloscopus ibericus"],
    "Turdus": ["Turdus torquatus", "Turdus migratorius"],
    "Poecile": ["Poecile carolinensis", "Poecile gambeli", "Poecile rufescens"],
    "Emberiza": ["Emberiza cirlus", "Emberiza cia", "Emberiza rustica"],
}


def load_xc_api_key(env_path: Path) -> str:
    """Read XC_API_KEY from environment or .env without ever echoing its value."""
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


def query_count(species: str, quality: str, api_key: str, timeout: float = 20.0) -> tuple[int | None, str | None]:
    """Query Xeno-canto API v3 for numRecordings of gen:<g> sp:<s> q:<quality>."""
    parts = species.lower().split()
    if len(parts) != 2:
        return None, f"Invalid binomial name: {species}"
    query = f"gen:{parts[0]} sp:{parts[1]} q:{quality}"
    params = urllib.parse.urlencode({"query": query, "key": api_key, "per_page": 1, "page": 1})
    req = urllib.request.Request(
        f"{API_URL}?{params}",
        headers={"User-Agent": "bioacoustic-gnn/0.2 (taxonomy preflight)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}"
    except Exception as exc:
        return None, type(exc).__name__

    if "error" in payload:
        return None, str(payload.get("message", payload["error"]))
    try:
        return int(payload.get("numRecordings", 0)), None
    except (TypeError, ValueError):
        return None, "Invalid numRecordings"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary-only", action="store_true", help="Check only the 25 primary species")
    ap.add_argument("--check-qc", action="store_true", help="Also query q:C counts and print Total (A+B+C)")
    ap.add_argument("--delay", type=float, default=0.35, help="Delay between API requests in seconds")
    args = ap.parse_args()

    api_key = load_xc_api_key(ROOT / ".env")
    results: list[dict] = []

    if args.check_qc:
        print("| Idx | Genus | Species | Rare | q:A | q:B | q:C | Total (A+B) | Total (A+B+C) | Min Req | Status |")
        print("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    else:
        print("| Idx | Genus | Species | Rare | q:A | q:B | Total (A+B) | Min Req | Status |")
        print("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")

    for sp in TAXONOMY:
        cnt_a, err_a = query_count(sp.scientific_name, "A", api_key)
        time.sleep(args.delay)
        cnt_b, err_b = query_count(sp.scientific_name, "B", api_key)
        time.sleep(args.delay)
        cnt_c: int | None = None
        err_c: str | None = None
        if args.check_qc:
            cnt_c, err_c = query_count(sp.scientific_name, "C", api_key)
            time.sleep(args.delay)

        min_req = 25 if sp.is_rare else 40
        if err_a or err_b:
            total = None
            status = f"ERROR ({err_a or err_b})"
        else:
            assert cnt_a is not None and cnt_b is not None
            total = cnt_a + cnt_b
            status = "PASS" if total >= min_req else "LOW"

        total_abc: int | None = None
        if args.check_qc and total is not None and not err_c and cnt_c is not None:
            total_abc = total + cnt_c

        row = {
            "role": "primary",
            "idx": sp.idx,
            "genus": sp.genus,
            "species": sp.scientific_name,
            "is_rare": sp.is_rare,
            "q_a": cnt_a,
            "q_b": cnt_b,
            "total_ab": total,
            "min_required": min_req,
            "status": status,
        }
        if args.check_qc:
            row["q_c"] = cnt_c
            row["total_abc"] = total_abc
        results.append(row)

        if args.check_qc:
            print(
                f"| {sp.idx} | {sp.genus} | {sp.scientific_name} | "
                f"{'yes' if sp.is_rare else 'no'} | "
                f"{cnt_a if cnt_a is not None else '-'} | "
                f"{cnt_b if cnt_b is not None else '-'} | "
                f"{cnt_c if cnt_c is not None else '-'} | "
                f"{total if total is not None else '-'} | "
                f"{total_abc if total_abc is not None else '-'} | "
                f"{min_req} | {status} |"
            )
        else:
            print(
                f"| {sp.idx} | {sp.genus} | {sp.scientific_name} | "
                f"{'yes' if sp.is_rare else 'no'} | "
                f"{cnt_a if cnt_a is not None else '-'} | "
                f"{cnt_b if cnt_b is not None else '-'} | "
                f"{total if total is not None else '-'} | "
                f"{min_req} | {status} |"
            )

    if not args.primary_only:
        print("\n### Same-Genus Backup Candidates\n")
        if args.check_qc:
            print("| Genus | Species | q:A | q:B | q:C | Total (A+B) | Total (A+B+C) | Status |")
            print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        else:
            print("| Genus | Species | q:A | q:B | Total (A+B) | Status |")
            print("| :--- | :--- | ---: | ---: | ---: | :--- |")
        for genus, candidates in BACKUP_SPECIES_BY_GENUS.items():
            for cand in candidates:
                cnt_a, err_a = query_count(cand, "A", api_key)
                time.sleep(args.delay)
                cnt_b, err_b = query_count(cand, "B", api_key)
                time.sleep(args.delay)
                cnt_c = None
                err_c = None
                if args.check_qc:
                    cnt_c, err_c = query_count(cand, "C", api_key)
                    time.sleep(args.delay)
                if err_a or err_b:
                    total = None
                    status = f"ERROR ({err_a or err_b})"
                else:
                    assert cnt_a is not None and cnt_b is not None
                    total = cnt_a + cnt_b
                    status = "PASS" if total >= 40 else ("RARE_OK" if total >= 25 else "LOW")
                total_abc = total + cnt_c if (args.check_qc and total is not None and not err_c and cnt_c is not None) else None
                row = {
                    "role": "backup",
                    "idx": None,
                    "genus": genus,
                    "species": cand,
                    "is_rare": None,
                    "q_a": cnt_a,
                    "q_b": cnt_b,
                    "total_ab": total,
                    "min_required": 40,
                    "status": status,
                }
                if args.check_qc:
                    row["q_c"] = cnt_c
                    row["total_abc"] = total_abc
                results.append(row)
                if args.check_qc:
                    print(
                        f"| {genus} | {cand} | "
                        f"{cnt_a if cnt_a is not None else '-'} | "
                        f"{cnt_b if cnt_b is not None else '-'} | "
                        f"{cnt_c if cnt_c is not None else '-'} | "
                        f"{total if total is not None else '-'} | "
                        f"{total_abc if total_abc is not None else '-'} | {status} |"
                    )
                else:
                    print(
                        f"| {genus} | {cand} | "
                        f"{cnt_a if cnt_a is not None else '-'} | "
                        f"{cnt_b if cnt_b is not None else '-'} | "
                        f"{total if total is not None else '-'} | {status} |"
                    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    primary_rows = [r for r in results if r["role"] == "primary"]
    summary = {
        "primary_total": len(primary_rows),
        "primary_pass": sum(1 for r in primary_rows if r["status"] == "PASS"),
        "primary_low": [r["species"] for r in primary_rows if r["status"] == "LOW"],
        "primary_errors": [r["species"] for r in primary_rows if str(r["status"]).startswith("ERROR")],
        "records": results,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved pre-flight summary to {OUT_PATH} ({summary['primary_pass']}/{summary['primary_total']} PASS)")


if __name__ == "__main__":
    main()
