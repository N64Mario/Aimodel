"""ContentVec / HuBERT-base speech encoder, loaded straight from RVC's ``hubert_base.pt``.

RVC loads this checkpoint with fairseq, which is unmaintained and does not install on Python
3.11. This is a small re-implementation of the parts RVC uses (fairseq ``HubertModel`` with
``extract_features(output_layer=12)`` for v2 voices, ``final_proj`` of layer 9 for v1), with the
same parameter names, so the fairseq weights load directly. Matching fairseq's output is checked
on the RunPod box, where RVC's own fairseq install exists (``tools/rvc_check_hubert.py``).

Input: mono float32 audio at 16 kHz (not normalized, as in RVC). Output: one 768-dim vector
per 20 ms (320 samples).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from engine.voice.rvc.ckpt import load_legacy_checkpoint

# (channels, kernel, stride) of fairseq's default conv feature extractor.
_CONV_LAYERS = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2
HOP_16K = 320
"""Samples per output frame (20 ms at 16 kHz)."""


class _ConvFeatures(nn.Module):
    """fairseq ``ConvFeatureExtractionModel`` in "default" mode (GroupNorm on layer 0 only)."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_c = 1
        for i, (c, k, s) in enumerate(_CONV_LAYERS):
            parts: list[nn.Module] = [nn.Conv1d(in_c, c, k, stride=s, bias=False), nn.Identity()]
            if i == 0:
                parts.append(nn.GroupNorm(c, c, affine=True))
            parts.append(nn.GELU())
            layers.append(nn.Sequential(*parts))
            in_c = c
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)  # (B, 1, T)
        layer: Any
        for i, layer in enumerate(self.conv_layers):
            if i == 0:
                # fairseq's Fp32GroupNorm: input AND weights in float32, even in an fp16 model.
                y = layer[0](x)
                gn = layer[2]
                y = F.group_norm(
                    y.float(), gn.num_groups, gn.weight.float(), gn.bias.float(), gn.eps
                ).to(y.dtype)
                x = layer[3](y)
            else:
                x = layer(x)
        return x  # (B, 512, frames)


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        h = self.heads

        def split(y: Tensor) -> Tensor:
            return y.view(b, t, h, d // h).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


class _Layer(nn.Module):
    """Post-norm transformer layer (``layer_norm_first=False`` in HuBERT base)."""

    def __init__(self, dim: int = 768, ffn: int = 3072, heads: int = 12) -> None:
        super().__init__()
        self.self_attn = _SelfAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.self_attn_layer_norm(x + self.self_attn(x))
        return self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))


class _PosConv(nn.Module):
    """Grouped positional convolution with fairseq's weight norm (``dim=2``) baked in at load."""

    def __init__(self, dim: int = 768, kernel: int = 128, groups: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=groups)
        self.kernel = kernel

    def forward(self, x: Tensor) -> Tensor:  # x: (B, T, C)
        y = self.conv(x.transpose(1, 2))
        if self.kernel % 2 == 0:  # fairseq SamePad drops the extra last frame
            y = y[:, :, :-1]
        return F.gelu(y).transpose(1, 2)


class _Encoder(nn.Module):
    def __init__(self, n_layers: int = 12) -> None:
        super().__init__()
        self.pos_conv = _PosConv()
        self.layer_norm = nn.LayerNorm(768)
        self.layers = nn.ModuleList(_Layer() for _ in range(n_layers))

    def forward(self, x: Tensor, output_layer: int) -> Tensor:
        x = self.layer_norm(x + self.pos_conv(x))
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 == output_layer:
                break
        return x


class HubertEncoder(nn.Module):
    """``features(audio_16k) -> (B, frames, 768)``; frames = 20 ms each."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_extractor = _ConvFeatures()
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 768)
        self.encoder = _Encoder()
        self.final_proj = nn.Linear(768, 256)

    @torch.no_grad()
    def features(self, audio: Tensor, version: str = "v2") -> Tensor:
        """``audio``: (B, samples) or (samples,) at 16 kHz. v2 -> 768 dims, v1 -> 256 dims."""
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        x = self.feature_extractor(audio).transpose(1, 2)
        x = self.post_extract_proj(self.layer_norm(x))
        if version == "v1":
            return self.final_proj(self.encoder(x, output_layer=9))
        return self.encoder(x, output_layer=12)


def frames_for(samples_16k: int) -> int:
    """Number of feature frames the conv stack yields for ``samples_16k`` input samples."""
    n = samples_16k
    for _, k, s in _CONV_LAYERS:
        n = (n - k) // s + 1
    return max(n, 0)


def _fairseq_to_ours(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k, v in sd.items():
        if k in ("mask_emb", "label_embs_concat") or k.startswith("encoder.pos_conv.0.weight_"):
            continue
        if k.startswith("encoder.pos_conv.0."):
            out[k.replace("encoder.pos_conv.0.", "encoder.pos_conv.conv.")] = v
        else:
            out[k] = v
    g, v = sd["encoder.pos_conv.0.weight_g"], sd["encoder.pos_conv.0.weight_v"]
    # torch weight_norm(dim=2): w = g * v / ||v||, the norm taken over every dim except 2.
    norm = v.pow(2).sum(dim=(0, 1), keepdim=True).sqrt()
    out["encoder.pos_conv.conv.weight"] = g * v / norm
    return out


def load_hubert(path: Path, device: torch.device | str = "cpu") -> HubertEncoder:
    """Load RVC's ``hubert_base.pt`` (fairseq format) without fairseq."""
    ck = load_legacy_checkpoint(path)
    model = HubertEncoder()
    missing, unexpected = model.load_state_dict(_fairseq_to_ours(ck["model"]), strict=False)
    if missing or unexpected:
        raise ValueError(f"hubert checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return model.eval().to(device)


assert math.prod(s for _, _, s in _CONV_LAYERS) == HOP_16K
