"""Check our HuBERT + RMVPE against RVC's own (fairseq / librosa) results on training clips.

Runs in RVC's Python env on the pod, after RVC's f0 step:

    PYTHONPATH=/path/to/repo python tools/rvc_check_parity.py EXP_DIR HUBERT_PT RMVPE_PT OUT.json

* pitch: ours vs RVC's ``2b-f0nsf/*.wav.npy`` (voicing agreement, cents difference).
* features: ours vs fairseq ``extract_features(output_layer=12)``, if fairseq is installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from engine.voice.rvc.hubert import load_hubert
from engine.voice.rvc.pitch import Rmvpe


def check_pitch(exp: Path, rmvpe: Path, files: list[Path]) -> dict[str, Any]:
    ours = Rmvpe(rmvpe, "cuda" if torch.cuda.is_available() else "cpu")
    agree, cents = [], []
    for wav in files:
        ref_path = exp / "2b-f0nsf" / (wav.name + ".npy")
        if not ref_path.exists():
            continue
        audio, _ = sf.read(wav, dtype="float32")
        ref = np.load(ref_path)
        mine = ours.f0(audio)
        n = min(len(ref), len(mine))
        ref, mine = ref[:n], mine[:n]
        agree.append(float(np.mean((ref > 0) == (mine > 0))))
        both = (ref > 0) & (mine > 0)
        if both.any():
            cents.extend(np.abs(1200 * np.log2(mine[both] / ref[both])).tolist())
    c = np.array(cents) if cents else np.array([np.nan])
    return {
        "files": len(agree),
        "voicing_agreement": float(np.mean(agree)) if agree else None,
        "cents_median": float(np.median(c)),
        "cents_p99": float(np.percentile(c, 99)),
        "ok": bool(agree and np.mean(agree) > 0.97 and np.median(c) < 5),
    }


def check_features(hubert: Path, files: list[Path]) -> dict[str, Any]:
    try:
        import fairseq  # type: ignore[import-not-found]
    except Exception as e:
        return {"skipped": f"fairseq not available ({type(e).__name__})"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([str(hubert)], suffix="")
    ref_model = models[0].to(device).float().eval()
    ours = load_hubert(hubert, device).float()
    cos, maxdiff = [], []
    for wav in files:
        audio, _ = sf.read(wav, dtype="float32")
        x = torch.from_numpy(audio).to(device).unsqueeze(0)
        with torch.no_grad():
            ref = ref_model.extract_features(
                source=x, padding_mask=torch.zeros_like(x, dtype=torch.bool), output_layer=12
            )[0]
            mine = ours.features(x)
        n = min(ref.shape[1], mine.shape[1])
        ref, mine = ref[0, :n], mine[0, :n]
        cos.append(float(torch.nn.functional.cosine_similarity(ref, mine, dim=-1).min()))
        maxdiff.append(float((ref - mine).abs().max()))
    return {
        "files": len(cos),
        "min_cosine": min(cos),
        "max_abs_diff": max(maxdiff),
        "ok": min(cos) > 0.999,
    }


def main(exp: Path, hubert: Path, rmvpe: Path, out: Path, n: int = 8) -> int:
    all_wavs = sorted((exp / "1_16k_wavs").glob("*.wav"))
    files = all_wavs[:: max(1, len(all_wavs) // n)][:n]
    report = {"pitch": check_pitch(exp, rmvpe, files), "features": check_features(hubert, files)}
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
