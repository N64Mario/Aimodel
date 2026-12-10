"""NumPy-only maths shared by the PyTorch and ONNX voice paths (no torch import here).

Mel spectrogram for RMVPE, RMVPE salience decoding, RVC's coarse pitch and the ``.index``
feature blend. The ONNX path (``onnx_voice.py``) uses only this module plus ONNX Runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
HOP_16K = 160
"""One pitch value per 10 ms."""
FRAME_16K = HOP_16K
"""Synthesizer frame: 10 ms at 16 kHz."""
N_FFT = 1024
N_MELS = 128
F_MIN, F_MAX = 30.0, 8000.0
RMVPE_PAD = 32
"""The RMVPE network needs a frame count that is a multiple of this."""


def _hz_to_mel_htk(f: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz_htk(m: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = 16000, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = F_MIN,
    fmax: float = F_MAX,
) -> F32:  # fmt: skip
    """``librosa.filters.mel(..., htk=True)`` with its default Slaney area normalization."""
    fft_freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    lo, hi = _hz_to_mel_htk(np.array(fmin, np.float64)), _hz_to_mel_htk(np.array(fmax, np.float64))
    mel_pts = np.linspace(lo, hi, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_htk(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]))[:, None]
    return weights.astype(np.float32)


class LogMel:
    """``torch.stft(center=True, reflect)`` magnitude -> mel -> log, as RMVPE expects."""

    def __init__(self) -> None:
        self.basis = mel_filterbank()
        n = np.arange(N_FFT)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / N_FFT)).astype(np.float32)

    def __call__(self, audio_16k: F32) -> F32:
        """(samples,) -> (128, samples // 160 + 1)."""
        x = np.pad(np.asarray(audio_16k, np.float32), N_FFT // 2, mode="reflect")
        n = 1 + len(audio_16k) // HOP_16K
        frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP_16K][:n]
        mag = np.abs(np.fft.rfft(frames * self.window, axis=1)).astype(np.float32)
        return np.log(np.maximum(self.basis @ mag.T, 1e-5)).astype(np.float32)


@dataclass
class VoiceParams:
    pitch_shift: float = 0.0
    """Semitones, e.g. +12 for a male voice into a female model."""
    index_rate: float = 0.5
    """0 = ignore the .index, 1 = fully replace features with the nearest training features."""
    protect: float = 0.33
    """0.5 = off; lower keeps more of the input on unvoiced sounds (less robotic s/t/breaths)."""
    f0_threshold: float = 0.03
    """RMVPE voicing threshold."""


_CENTS = np.pad(20.0 * np.arange(360) + 1997.3794084376191, (4, 4)).astype(np.float32)


def decode_salience(sal: F32, threshold: float = 0.03) -> F32:
    """Weighted average of the 9 bins around each frame's peak -> Hz (0 = unvoiced)."""
    center = np.argmax(sal, axis=1) + 4
    padded = np.pad(sal, ((0, 0), (4, 4)))
    idx = center[:, None] + np.arange(-4, 5)[None, :]
    rows = np.arange(len(sal))[:, None]
    w = padded[rows, idx]
    c = _CENTS[idx]
    cents = (w * c).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
    cents[padded.max(axis=1) <= threshold] = 0.0
    f0 = 10.0 * 2.0 ** (cents / 1200.0)
    f0[cents == 0] = 0.0
    return f0.astype(np.float32)


F0_MIN, F0_MAX = 50.0, 1100.0
_MEL_MIN = 1127.0 * np.log(1.0 + F0_MIN / 700.0)
_MEL_MAX = 1127.0 * np.log(1.0 + F0_MAX / 700.0)


def coarse_pitch(f0: F32) -> npt.NDArray[np.int64]:
    """RVC's 1-255 pitch index (1 = unvoiced) for the model's pitch embedding."""
    mel = 1127.0 * np.log(1.0 + f0.astype(np.float64) / 700.0)
    voiced = mel > 0
    mel[voiced] = (mel[voiced] - _MEL_MIN) * 254.0 / (_MEL_MAX - _MEL_MIN) + 1.0
    mel[mel <= 1] = 1.0
    mel[mel > 255] = 255.0
    return np.rint(mel).astype(np.int64)


def index_blend(feats: F32, index: Any, vectors: F32, rate: float) -> F32:
    """RVC retrieval: mix each feature with its 8 nearest training features (1/d^2 weights)."""
    x = np.ascontiguousarray(feats, np.float32)
    score, ix = index.search(x, k=8)
    w = np.square(1.0 / np.maximum(score, 1e-12))
    w /= w.sum(axis=1, keepdims=True)
    near = np.sum(vectors[ix] * w[:, :, None], axis=1).astype(np.float32)
    return (near * rate + x * (1.0 - rate)).astype(np.float32)
