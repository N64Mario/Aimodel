"""RMVPE pitch tracker (the F0 method RVC recommends), without librosa.

Same maths as RVC WebUI 2.2.231006 ``infer/lib/rmvpe.py``: 128-band HTK mel spectrogram of
16 kHz audio (1024-point FFT, 10 ms hop, 30-8000 Hz), the E2E network, then a local weighted
average of the 360 pitch bins (20 cents each) around the peak. Unvoiced frames are 0 Hz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor

from engine.voice.rvc.infer_pack.rmvpe_net import E2E

F32 = npt.NDArray[np.float32]
HOP_16K = 160
"""One pitch value per 10 ms."""
N_FFT = 1024
N_MELS = 128
F_MIN, F_MAX = 30.0, 8000.0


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


class Rmvpe:
    """``f0(audio_16k) -> Hz per 10 ms frame`` (``len(audio) // 160 + 1`` frames, centered)."""

    def __init__(self, model_path: Path, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        net = E2E(4, 1, (2, 2))
        net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.net = net.eval().to(self.device)
        self.mel_basis = torch.from_numpy(mel_filterbank()).to(self.device)
        self.window = torch.hann_window(N_FFT, device=self.device)
        cents = 20.0 * np.arange(360) + 1997.3794084376191
        self.cents = np.pad(cents, (4, 4)).astype(np.float32)  # 368

    @torch.no_grad()
    def mel(self, audio: Tensor) -> Tensor:
        spec = torch.stft(audio, N_FFT, hop_length=HOP_16K, win_length=N_FFT,
                          window=self.window, center=True, return_complex=True)  # fmt: skip
        mag = spec.abs()
        return torch.log(torch.clamp(self.mel_basis @ mag, min=1e-5))

    @torch.no_grad()
    def salience(self, audio_16k: F32) -> F32:
        x = torch.from_numpy(np.ascontiguousarray(audio_16k, dtype=np.float32)).to(self.device)
        mel = self.mel(x.unsqueeze(0))  # (1, 128, frames)
        n = mel.shape[-1]
        pad = 32 * ((n - 1) // 32 + 1) - n
        if pad:
            mel = F.pad(mel, (0, pad))
        hidden = self.net(mel)[:, :n]
        return hidden.squeeze(0).float().cpu().numpy()

    def decode(self, sal: F32, threshold: float = 0.03) -> F32:
        """Weighted average of the 9 bins around each frame's peak -> Hz (0 = unvoiced)."""
        center = np.argmax(sal, axis=1) + 4
        padded = np.pad(sal, ((0, 0), (4, 4)))
        idx = center[:, None] + np.arange(-4, 5)[None, :]
        rows = np.arange(len(sal))[:, None]
        w = padded[rows, idx]
        c = self.cents[idx]
        cents = (w * c).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
        cents[padded.max(axis=1) <= threshold] = 0.0
        f0 = 10.0 * 2.0 ** (cents / 1200.0)
        f0[cents == 0] = 0.0
        return f0.astype(np.float32)

    def f0(self, audio_16k: F32, threshold: float = 0.03) -> F32:
        return self.decode(self.salience(audio_16k), threshold)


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
