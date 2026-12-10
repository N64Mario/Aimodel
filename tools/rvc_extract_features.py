"""RVC training step "extract features", done with our HuBERT loader instead of fairseq.

Drop-in for RVC 2.2 ``infer/modules/train/extract_feature_print.py``: reads
``<exp>/1_16k_wavs/*.wav`` and writes ``<exp>/3_feature768/<name>.npy`` (frames x 768,
float32), fp16 on the GPU like RVC. Using the same extractor for training and for live
conversion keeps them consistent. Runs in RVC's Python env with this repo on PYTHONPATH:

    PYTHONPATH=/path/to/repo python tools/rvc_extract_features.py EXP_DIR HUBERT_PT [v2]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from engine.voice.rvc.hubert import load_hubert


def main(exp: Path, hubert: Path, version: str = "v2") -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_hubert(hubert, device)
    half = device == "cuda"
    if half:
        model = model.half()
    src = exp / "1_16k_wavs"
    out = exp / ("3_feature768" if version == "v2" else "3_feature256")
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix == ".wav")
    bad = 0
    for i, wav in enumerate(files):
        dst = out / (wav.stem + ".npy")
        if dst.exists():
            continue
        audio, sr = sf.read(wav, dtype="float32")
        assert sr == 16000, f"{wav}: {sr} Hz"
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        x = torch.from_numpy(audio).to(device)
        feats = model.features(x.half() if half else x, version).squeeze(0).float().cpu().numpy()
        if np.isnan(feats).any():
            bad += 1
            print(f"{wav.name}: NaN in features, skipped")
            continue
        np.save(dst, feats, allow_pickle=False)
        if i % max(1, len(files) // 10) == 0:
            print(f"features {i + 1}/{len(files)} {wav.name} {feats.shape}")
    print(f"all-feature-done ({len(files)} files, {bad} skipped)")
    return 0 if bad < len(files) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), *(sys.argv[3:4] or ["v2"])))
