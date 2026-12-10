"""An RVC voice running on ONNX Runtime: NVIDIA (CUDA), any DirectX 12 GPU (DirectML) or CPU.

Drop-in for ``RvcVoice`` in ``RvcStream`` (same ``pitch`` / ``convert_segment`` / ``sample_rate``)
but needs no PyTorch: the voice and the shared encoders were exported by ``export.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from engine.voice.rvc.npdsp import (
    FRAME_16K,
    RMVPE_PAD,
    LogMel,
    VoiceParams,
    coarse_pitch,
    decode_salience,
    index_blend,
)

F32 = npt.NDArray[np.float32]
log = logging.getLogger(__name__)

PROVIDERS = {
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
    "cpu": "CPUExecutionProvider",
}


def encoder_paths(models_dir: Path, version: str = "v2") -> tuple[Path, Path]:
    """Where the shared encoders' ONNX files live (next to their ``.pt`` downloads)."""
    d = models_dir / "rvc"
    return d / f"hubert_base_{version}.onnx", d / "rmvpe.onnx"


def pick_providers(device: str = "auto") -> list[str]:
    """``auto`` = NVIDIA CUDA if this ONNX Runtime has it, else DirectML, else the CPU."""
    import onnxruntime as ort

    have = ort.get_available_providers()
    if device == "auto":
        for name in ("cuda", "dml"):
            if PROVIDERS[name] in have:
                return [PROVIDERS[name], PROVIDERS["cpu"]]
        return [PROVIDERS["cpu"]]
    if device not in PROVIDERS:
        raise ValueError(f"unknown device {device!r} (auto, cuda, dml, cpu)")
    if PROVIDERS[device] not in have:
        raise RuntimeError(f"{device} is not available in this ONNX Runtime ({', '.join(have)})")
    return [PROVIDERS[device]] + ([PROVIDERS["cpu"]] if device != "cpu" else [])


def _session(path: Path, providers: list[str]) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    if PROVIDERS["dml"] in providers:
        so.enable_mem_pattern = False  # DirectML requirement
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), so, providers=providers)


class OnnxVoice:
    def __init__(
        self,
        model_path: Path,
        hubert_path: Path,
        rmvpe_path: Path,
        index_path: Path | None = None,
        device: str = "auto",
    ) -> None:
        self.providers = pick_providers(device)
        self.synth = _session(model_path, self.providers)
        meta = self.synth.get_modelmeta().custom_metadata_map
        if meta.get("format") != "aip-rvc-1":
            raise ValueError(f"{model_path.name} is not a voice exported by this app")
        self.version = meta["version"]
        self.has_f0 = meta["f0"] == "1"
        self.sample_rate = int(meta["sample_rate"])
        self.synth_inputs = {i.name for i in self.synth.get_inputs()}
        """An exported graph drops inputs it doesn't use (pitch, for voices without pitch)."""
        self.hubert = _session(hubert_path, self.providers)
        hub_version = self.hubert.get_modelmeta().custom_metadata_map.get("version")
        if hub_version != self.version:
            raise ValueError(f"{hubert_path.name} is for {hub_version} voices, not {self.version}")
        self.rmvpe = _session(rmvpe_path, self.providers) if self.has_f0 else None
        self.mel = LogMel()
        self.index: Any = None
        self.index_vectors: F32 | None = None
        if index_path is not None:
            import faiss

            self.index = faiss.read_index(str(index_path))
            self.index_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        log.info(
            "voice %s (onnx): %s, %d Hz, f0=%s, index=%s, %s",
            model_path.name, self.version, self.sample_rate, self.has_f0,
            index_path is not None, self.providers[0],
        )  # fmt: skip

    def pitch(self, audio_16k: F32, threshold: float) -> F32:
        """F0 in Hz per 10 ms frame (``len // 160 + 1`` values)."""
        n = len(audio_16k) // FRAME_16K + 1
        if self.rmvpe is None:
            return np.zeros(n, np.float32)
        mel = self.mel(audio_16k)
        pad = RMVPE_PAD * ((n - 1) // RMVPE_PAD + 1) - n
        mel = np.pad(mel, ((0, 0), (0, pad)))[None]
        sal = self.rmvpe.run(None, {"mel": mel})[0][0, :n]
        return decode_salience(sal, threshold)

    def convert_segment(
        self,
        audio_16k: F32,
        f0_hz: F32,
        return_frames: int,
        params: VoiceParams,
        index_from_frame: int = 0,
    ) -> F32:
        """Same contract as ``RvcVoice.convert_segment``."""
        n_frames = len(audio_16k) // FRAME_16K
        return_frames = min(return_frames, n_frames)
        x = np.ascontiguousarray(audio_16k, np.float32)[None]
        feats = self.hubert.run(None, {"audio": x})[0][0]  # (F50, C)
        feats = np.concatenate([feats, feats[-1:]], axis=0)
        feats0 = feats.copy() if self.has_f0 and params.protect < 0.5 else None
        if params.index_rate > 0 and self.index is not None and self.index_vectors is not None:
            start = max(0, index_from_frame // 2)
            feats[start:] = index_blend(
                feats[start:], self.index, self.index_vectors, params.index_rate
            )
        feats = np.repeat(feats, 2, axis=0)
        p_len = min(n_frames, len(feats))
        feats = feats[:p_len]
        pitch: npt.NDArray[np.int64] = np.ones((1, p_len), np.int64)
        pitchf: F32 = np.zeros((1, p_len), np.float32)
        if self.has_f0:
            f0 = f0_hz[:p_len].astype(np.float32) * np.float32(2.0 ** (params.pitch_shift / 12.0))
            pitch = coarse_pitch(f0)[None]
            pitchf = f0[None]
            if feats0 is not None:
                mask = np.where(f0 > 0, 1.0, params.protect).astype(np.float32)[:, None]
                feats = feats * mask + np.repeat(feats0, 2, axis=0)[:p_len] * (1.0 - mask)
        feed = {
            "feats": np.ascontiguousarray(feats[None], np.float32),
            "lengths": np.array([p_len], np.int64),
            "pitch": pitch,
            "pitchf": pitchf,
            "skip": np.array(p_len - return_frames, np.int64),
        }
        out = self.synth.run(None, {k: v for k, v in feed.items() if k in self.synth_inputs})[0]
        return np.asarray(out[0, 0], np.float32)
