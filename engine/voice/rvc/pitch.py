"""RMVPE pitch tracker (the F0 method RVC recommends), without librosa.

Same maths as RVC WebUI 2.2.231006 ``infer/lib/rmvpe.py``: 128-band HTK mel spectrogram of
16 kHz audio (1024-point FFT, 10 ms hop, 30-8000 Hz), the E2E network, then a local weighted
average of the 360 pitch bins (20 cents each) around the peak. Unvoiced frames are 0 Hz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from engine.voice.rvc.infer_pack.rmvpe_net import E2E
from engine.voice.rvc.npdsp import (  # noqa: F401  (re-exported)
    F32,
    HOP_16K,
    N_FFT,
    RMVPE_PAD,
    coarse_pitch,
    decode_salience,
    mel_filterbank,
)


class Rmvpe:
    """``f0(audio_16k) -> Hz per 10 ms frame`` (``len(audio) // 160 + 1`` frames, centered)."""

    def __init__(self, model_path: Path, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        net = E2E(4, 1, (2, 2))
        net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.net = net.eval().to(self.device)
        self.mel_basis = torch.from_numpy(mel_filterbank()).to(self.device)
        self.window = torch.hann_window(N_FFT, device=self.device)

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
        pad = RMVPE_PAD * ((n - 1) // RMVPE_PAD + 1) - n
        if pad:
            mel = F.pad(mel, (0, pad))
        hidden = self.net(mel)[:, :n]
        return hidden.squeeze(0).float().cpu().numpy()

    def decode(self, sal: F32, threshold: float = 0.03) -> F32:
        return decode_salience(sal, threshold)

    def f0(self, audio_16k: F32, threshold: float = 0.03) -> F32:
        return self.decode(self.salience(audio_16k), threshold)
