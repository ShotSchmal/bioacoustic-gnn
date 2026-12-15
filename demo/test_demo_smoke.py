"""End-to-end smoke & C99 parity test for the assembled Hugging Face Space bundle."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> None:
    """Write mono float32 [-1, 1] array to 16-bit PCM WAV using Python stdlib wave."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--space-dir",
        type=Path,
        default=Path("hf_space_dist"),
        help="Path to built HF Space directory",
    )
    args = ap.parse_args()

    space_dir = args.space_dir.resolve()
    if not space_dir.is_dir():
        raise FileNotFoundError(f"Space directory does not exist: {space_dir}")

    # Prioritize the assembled Space bundle so we verify standalone flat-layout imports.
    sys.path.insert(0, str(space_dir))

    import c99_runtime  # noqa: E402
    import dsp_bridge  # noqa: E402
    import app  # noqa: E402

    assert Path(app.__file__).resolve().parent == space_dir, (
        f"Imported app from unexpected location: {app.__file__}"
    )
    assert "torch" not in sys.modules, "torch must NOT be imported by the Space demo!"
    assert "torch_geometric" not in sys.modules, "torch_geometric must NOT be imported!"

    parity = c99_runtime.run_parity_self_test()
    assert parity["workspace_bytes"] == 113216
    assert parity["pred_class"] == 0
    assert parity["abs_diff_logit0"] < 1e-6
    print(
        f"C99 parity OK: ws={parity['workspace_bytes']} B, pred={parity['pred_class']}, "
        f"logit0={parity['logit0']:.7f} (diff={parity['abs_diff_logit0']:.2e})"
    )

    # Exercise Gradio UI construction as well.
    demo_blocks = app.build_demo()
    assert demo_blocks is not None

    with tempfile.TemporaryDirectory(prefix="bgnn_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        silence_wav = tmp / "silence_3s.wav"
        _write_pcm16_wav(silence_wav, np.zeros(dsp_bridge.CHUNK_LEN, dtype=np.float32), sr=dsp_bridge.SR)
        status_s, sp_s, gen_s, tel_s, fig_s = app.predict(str(silence_wav))
        assert "Silence" in status_s or "no_peaks" in status_s, status_s
        assert len(sp_s) == 5 and len(gen_s) == 5
        assert fig_s is not None
        assert "DSP + Graph:" in tel_s and "C99 INT8 Inference:" in tel_s
        print("Silence 3s smoke OK (flagged no_peaks/silence)")

        t_short = np.linspace(0.0, 1.0, dsp_bridge.SR, endpoint=False, dtype=np.float32)
        tone_short = (
            0.35 * np.sin(2.0 * np.pi * 2200.0 * t_short) * np.sin(np.pi * t_short)
        ).astype(np.float32)
        short_wav = tmp / "tone_1s.wav"
        _write_pcm16_wav(short_wav, tone_short, sr=dsp_bridge.SR)
        status_t, sp_t, gen_t, tel_t, fig_t = app.predict(str(short_wav))
        assert "zero-padded" in status_t, status_t
        assert len(sp_t) == 5 and len(gen_t) == 5
        assert math.isclose(sum(gen_t.values()), 1.0, abs_tol=1e-4)
        assert fig_t is not None
        print("Short 1s clip smoke OK (right zero-padded)")

    ex_dir = space_dir / "examples"
    manifest_path = ex_dir / "examples_manifest.json"
    expected_by_file: dict[str, str] = {}
    if manifest_path.is_file():
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            expected_by_file[str(item["filename"])] = str(item["species"])

    audio_exts = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
    example_files = sorted(
        p for p in ex_dir.iterdir() if p.is_file() and p.suffix.lower() in audio_exts
    )
    assert example_files, f"No example audio files found in {ex_dir}"

    print("\n| Example File | Expected Species | Top Predicted Species | Conf | Top Genus |")
    print("| :--- | :--- | :--- | ---: | :--- |")
    for ex_file in example_files:
        status_e, sp_e, gen_e, tel_e, fig_e = app.predict(str(ex_file))
        assert len(sp_e) == 5, f"Expected 5 top species for {ex_file.name}"
        assert len(gen_e) == 5, f"Expected 5 genera for {ex_file.name}"
        assert math.isclose(sum(gen_e.values()), 1.0, abs_tol=1e-4), gen_e
        assert all(math.isfinite(v) for v in sp_e.values())
        assert fig_e is not None
        assert "DSP + Graph:" in tel_e and "C99 INT8 Inference:" in tel_e
        assert "Audio Error" not in status_e, status_e

        top_sp_label, top_sp_prob = next(iter(sp_e.items()))
        top_gen_label, top_gen_prob = next(iter(gen_e.items()))
        exp_sp = expected_by_file.get(ex_file.name, "-")
        print(
            f"| {ex_file.name} | {exp_sp} | {top_sp_label} | "
            f"{top_sp_prob * 100:.1f}% | {top_gen_label} ({top_gen_prob * 100:.1f}%) |"
        )

    assert "torch" not in sys.modules, "torch unexpectedly imported during predict()"
    assert "torch_geometric" not in sys.modules, "torch_geometric unexpectedly imported!"
    print(f"\nAll {len(example_files)} bundled examples + synthetic cases passed zero-PyTorch smoke test.")


if __name__ == "__main__":
    main()
