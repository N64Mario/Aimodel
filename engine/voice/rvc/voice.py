"""An RVC voice model (``.pth`` + optional ``.index``) plus the shared encoders it needs.

``RvcVoice.convert_segment`` is the one conversion step that both the live stream and file
conversion use: 16 kHz audio with its pitch -> the model's voice at its own sample rate, for the
last ``return_frames`` 10 ms frames only (the frames before them are context).

Steps (same as RVC WebUI 2.2 ``Pipeline.vc`` and its realtime tool): HuBERT features (50/s) ->
optional index blend toward the voice's training features -> doubled to 100/s -> "protect"
keeps unvoiced sounds (s, t, breaths) closer to the input -> synthesizer with pitch.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from engine.voice.rvc.ckpt import load_weights
from engine.voice.rvc.hubert import HubertEncoder, load_hubert
from engine.voice.rvc.npdsp import FRAME_16K, VoiceParams, coarse_pitch, index_blend
from engine.voice.rvc.pitch import Rmvpe

F32 = npt.NDArray[np.float32]
log = logging.getLogger(__name__)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class RvcVoice:
    def __init__(
        self,
        model_path: Path,
        hubert_path: Path,
        rmvpe_path: Path,
        index_path: Path | None = None,
        device: str = "auto",
        half: bool | None = None,
    ) -> None:
        self.device = pick_device(device)
        self.half = (self.device.type == "cuda") if half is None else half
        dtype = torch.float16 if self.half else torch.float32
        self.dtype = dtype

        net, info = load_synth(model_path, self.half)
        self.version, self.has_f0, self.sample_rate = info.version, info.has_f0, info.sample_rate
        self.net_g = net.to(self.device, dtype)
        self.upp = self.sample_rate // 100
        """Output samples per 10 ms frame."""

        self.hubert: HubertEncoder = load_hubert(hubert_path, self.device).to(dtype)
        self.rmvpe = Rmvpe(rmvpe_path, self.device) if self.has_f0 else None
        self.index: Any = None
        self.index_vectors: F32 | None = None
        if index_path is not None:
            import faiss

            self.index = faiss.read_index(str(index_path))
            self.index_vectors = self.index.reconstruct_n(0, self.index.ntotal)
        self.sid = torch.tensor([0], device=self.device)
        log.info(
            "voice %s: %s, %d Hz, f0=%s, index=%s, %s %s",
            model_path.name, self.version, self.sample_rate, self.has_f0,
            index_path is not None, self.device, "fp16" if self.half else "fp32",
        )  # fmt: skip

    def pitch(self, audio_16k: F32, threshold: float) -> F32:
        """F0 in Hz per 10 ms frame (``len // 160 + 1`` values)."""
        if self.rmvpe is None:
            return np.zeros(len(audio_16k) // FRAME_16K + 1, np.float32)
        return self.rmvpe.f0(audio_16k, threshold)

    def _retrieve(self, feats: torch.Tensor, rate: float) -> torch.Tensor:
        if self.index is None or self.index_vectors is None or rate <= 0:
            return feats
        mixed = index_blend(feats[0].float().cpu().numpy(), self.index, self.index_vectors, rate)
        return torch.from_numpy(mixed).to(feats.device, feats.dtype).unsqueeze(0)

    @torch.no_grad()
    def convert_segment(
        self,
        audio_16k: F32,
        f0_hz: F32,
        return_frames: int,
        params: VoiceParams,
        index_from_frame: int = 0,
    ) -> F32:
        """Convert and return the voice for the last ``return_frames`` 10 ms frames.

        ``audio_16k`` length must be a multiple of 160. ``f0_hz`` has one value per 10 ms frame
        (at least ``len(audio_16k) // 160``), before the pitch shift. Features from
        ``index_from_frame`` on are blended with the index (skip context to save time).
        """
        n_frames = len(audio_16k) // FRAME_16K
        return_frames = min(return_frames, n_frames)
        x = torch.from_numpy(np.ascontiguousarray(audio_16k, np.float32)).to(self.device)
        feats = self.hubert.features(x.to(self.dtype), self.version)  # (1, F50, C)
        feats = torch.cat((feats, feats[:, -1:]), dim=1)
        # "protect" mixes back the features from *before* the index blend (as RVC does).
        feats0 = feats.clone() if self.has_f0 and params.protect < 0.5 else None
        if params.index_rate > 0 and self.index is not None:
            start = max(0, index_from_frame // 2)
            feats[:, start:] = self._retrieve(feats[:, start:], params.index_rate)

        def up(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        feats = up(feats)
        p_len = min(n_frames, feats.shape[1])
        feats = feats[:, :p_len]
        pitch = pitchf = None
        if self.has_f0:
            f0 = f0_hz[:p_len].astype(np.float32) * float(2.0 ** (params.pitch_shift / 12.0))
            pitch = torch.from_numpy(coarse_pitch(f0)).to(self.device).unsqueeze(0)
            pitchf = torch.from_numpy(f0).to(self.device).unsqueeze(0)
            if feats0 is not None:
                f0_mask = torch.where(pitchf > 0, 1.0, params.protect).to(self.dtype)
                feats = feats * f0_mask.unsqueeze(-1) + up(feats0)[:, :p_len] * (
                    1.0 - f0_mask.unsqueeze(-1)
                )
        lengths = torch.tensor([p_len], device=self.device)
        return self._synthesize(feats, lengths, pitch, pitchf, return_frames)

    def _synthesize(
        self,
        feats: torch.Tensor,
        lengths: torch.Tensor,
        pitch: torch.Tensor | None,
        pitchf: torch.Tensor | None,
        return_frames: int,
    ) -> F32:
        # net_g.infer() with its ``rate`` argument, but cutting an exact frame count.
        net: Any = self.net_g  # vendored RVC module, untyped
        g = net.emb_g(self.sid).unsqueeze(-1)
        m_p, logs_p, x_mask = net.enc_p(feats, pitch, lengths)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z_p, x_mask = z_p[:, :, -return_frames:], x_mask[:, :, -return_frames:]
        z = net.flow(z_p, x_mask, g=g, reverse=True)
        if pitchf is not None:
            o = net.dec(z * x_mask, pitchf[:, -return_frames:].to(self.dtype), g=g)
        else:
            o = net.dec(z * x_mask, g=g)
        return o[0, 0].float().cpu().numpy()


@dataclass
class SynthInfo:
    version: str
    """"v1" (256-dim features, HuBERT layer 9) or "v2" (768-dim, layer 12)."""
    has_f0: bool
    sample_rate: int

    @property
    def feat_dim(self) -> int:
        return 768 if self.version == "v2" else 256


def load_synth(model_path: Path, half: bool = False) -> tuple[torch.nn.Module, SynthInfo]:
    """The synthesizer of an RVC ``.pth`` voice file (eval mode, on the CPU)."""
    cpt = load_weights(model_path)
    version = str(cpt.get("version", "v1"))
    has_f0 = bool(cpt.get("f0", 1))
    config: list[Any] = list(cpt["config"])
    config[-3] = cpt["weight"]["emb_g.weight"].shape[0]  # number of speakers
    net = _build_synth(version, has_f0, config, half)
    missing, unexpected = net.load_state_dict(cpt["weight"], strict=False)
    if unexpected or [k for k in missing if not k.startswith("enc_q.")]:
        raise ValueError(f"{model_path}: weights don't fit ({missing[:3]}, {unexpected[:3]})")
    _bake_weight_norm(net)
    return net.eval(), SynthInfo(version, has_f0, int(config[-1]))


def _bake_weight_norm(net: torch.nn.Module) -> None:
    """Turn training-time weight norm (``weight = g * v / |v|``) into plain fixed weights.

    Same output, fewer steps per call, and DirectML needs fixed transposed-conv weights.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in net.modules():
            if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
                torch.nn.utils.remove_weight_norm(m)


def _build_synth(version: str, has_f0: bool, config: list[Any], half: bool) -> torch.nn.Module:
    from engine.voice.rvc.infer_pack import models as m

    cls = {
        ("v1", True): m.SynthesizerTrnMs256NSFsid,
        ("v1", False): m.SynthesizerTrnMs256NSFsid_nono,
        ("v2", True): m.SynthesizerTrnMs768NSFsid,
        ("v2", False): m.SynthesizerTrnMs768NSFsid_nono,
    }[(version, has_f0)]
    net: torch.nn.Module = cls(*config, is_half=half)
    if hasattr(net, "enc_q"):
        del net.enc_q  # only used in training
    return net
