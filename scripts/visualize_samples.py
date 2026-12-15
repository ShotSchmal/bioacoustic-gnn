"""Render one random sample graph per available species into artifacts/."""
from __future__ import annotations

import glob
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import graph_builder as g  # noqa: E402
from taxonomy import TAXONOMY  # noqa: E402

random.seed(1)
for sp in TAXONOMY:
    wavs = sorted(glob.glob(str(ROOT / "data" / "processed" / sp.dirname / "*.wav")))
    if not wavs:
        continue
    sample_wav = random.choice(wavs)
    out_png = ROOT / "artifacts" / f"sample_graph_class_{sp.idx:02d}_{sp.dirname}.png"
    g.visualize_graph_on_spectrogram(sample_wav, str(out_png))
    print(f"[{sp.idx:02d}] {sp.scientific_name} -> {out_png}")
