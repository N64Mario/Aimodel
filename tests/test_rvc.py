"""RVC voice model (Phase 2 step 3): streaming joins, pitch maths, checkpoint loading, config.

The real models are big and slow on a CPU, so the stream is tested with a fake converter that
returns its input; the GPU run on RunPod checks the real voice (tools/runpod_train_voice.sh).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from common.config import AudioConfig
from engine.voice.setup import loop_config

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from engine.voice.rvc.ckpt import load_legacy_checkpoint  # noqa: E402
from engine.voice.rvc.hubert import HOP_16K, _fairseq_to_ours, frames_for  # noqa: E402
from engine.voice.rvc.pitch import coarse_pitch, mel_filterbank  # noqa: E402
from engine.voice.rvc.stream import RvcStream, StreamConfig  # noqa: E402
from engine.voice.rvc.voice import FRAME_16K, VoiceParams  # noqa: E402

SR = 48000
F32 = np.ndarray


class EchoVoice:
    """Fake voice: returns the input itself (as 48 kHz) for the requested last frames."""

    sample_rate = SR

    def __init__(self) -> None:
        self.windows: list[np.ndarray] = []
        self.pitch_calls: list[int] = []

    def pitch(self, audio_16k: F32, threshold: float) -> F32:
        self.pitch_calls.append(len(audio_16k))
        return np.full(len(audio_16k) // FRAME_16K + 1, 150.0, np.float32)

    def convert_segment(
        self, audio_16k: F32, f0_hz: F32, return_frames: int, params: VoiceParams,
        index_from_frame: int = 0,
    ) -> F32:  # fmt: skip
        assert len(f0_hz) >= len(audio_16k) // FRAME_16K
        self.windows.append(audio_16k)
        # the stream keeps the 48 kHz window; return it via the stream under test
        return self.source[-return_frames * 480 :].copy()

    source: np.ndarray = np.zeros(0, np.float32)


def run_stream(signal: np.ndarray, cfg: StreamConfig) -> tuple[np.ndarray, RvcStream]:
    voice = EchoVoice()
    stream = RvcStream(voice, VoiceParams(), cfg, SR)
    out = []
    for i in range(0, len(signal) - stream.block_n + 1, stream.block_n):
        block = signal[i : i + stream.block_n].copy()
        # Feed the fake the exact 48 kHz window the stream holds after appending this block.
        voice.source = np.concatenate([stream.win[stream.block_n :], block])
        out.append(stream.process(block))
    return np.concatenate(out), stream


def test_stream_echo_is_input_delayed_without_glitches() -> None:
    cfg = StreamConfig(block_ms=100, context_ms=300, crossfade_ms=40, sola_search_ms=10)
    t = np.arange(SR * 2) / SR
    sig = (0.3 * np.sin(2 * np.pi * 217 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(
        np.float32
    )
    out, stream = run_stream(sig, cfg)
    delay = (cfg.crossfade_ms + cfg.sola_search_ms) * SR // 1000
    assert cfg.added_delay_ms == 50
    start = stream.block_n * 3  # after warm-up
    np.testing.assert_allclose(out[start:], sig[start - delay : len(out) - delay], atol=1e-4)


def test_stream_silence_skips_model_and_fades() -> None:
    cfg = StreamConfig(block_ms=100, context_ms=100, crossfade_ms=20, sola_search_ms=10)
    voice = EchoVoice()
    stream = RvcStream(voice, VoiceParams(), cfg, SR)
    loud = np.full(stream.block_n, 0.2, np.float32)
    voice.source = np.concatenate([stream.win[stream.block_n :], loud])
    stream.process(loud)
    calls = len(voice.windows)
    out = stream.process(np.zeros(stream.block_n, np.float32))
    assert len(voice.windows) == calls  # model skipped
    assert stream.silent_blocks == 1
    assert np.all(out[stream.fade_n :] == 0)
    assert abs(out[0]) > 0  # previous tail fades out instead of a hard cut


def test_stream_rejects_wrong_block_and_bad_config() -> None:
    stream = RvcStream(EchoVoice(), VoiceParams(), StreamConfig(block_ms=100), SR)
    with pytest.raises(ValueError, match="4800-sample"):
        stream.process(np.zeros(100, np.float32))
    with pytest.raises(ValueError, match="multiple of 10"):
        StreamConfig(block_ms=105)
    with pytest.raises(ValueError, match="crossfade"):
        StreamConfig(block_ms=50, crossfade_ms=60)


def test_stream_tracks_pitch_only_for_new_audio_after_first_block() -> None:
    cfg = StreamConfig(block_ms=100, context_ms=500, crossfade_ms=20, sola_search_ms=10)
    sig = (0.2 * np.sin(np.arange(SR) * 0.03)).astype(np.float32)
    _, stream = run_stream(sig, cfg)
    voice = stream.voice
    assert isinstance(voice, EchoVoice)
    full = stream.win_n // 3
    assert voice.pitch_calls[0] == full
    assert all(n < full for n in voice.pitch_calls[1:])


# --- pitch maths ------------------------------------------------------------------------


def test_mel_filterbank_shape_and_slaney_area() -> None:
    fb = mel_filterbank()
    assert fb.shape == (128, 513)
    assert fb.min() >= 0
    assert np.all(fb.sum(axis=1) > 0)
    # Slaney norm: every triangle has area 1 (in Hz). Wide filters sample it well enough.
    bin_hz = 8000 / 512
    area = fb.sum(axis=1) * bin_hz
    np.testing.assert_allclose(area[60:], 1.0, rtol=0.03)
    # HTK scale: filter centres rise monotonically from 30 Hz to 8 kHz
    centres = fb.argmax(axis=1)
    assert np.all(np.diff(centres) >= 0) and centres[-1] > 500


def test_coarse_pitch_range() -> None:
    f0 = np.array([0.0, 50.0, 200.0, 1100.0, 3000.0], np.float32)
    c = coarse_pitch(f0)
    assert c[0] == 1 and c[1] == 1
    assert 1 < c[2] < 255
    assert c[3] == 255 and c[4] == 255


# --- HuBERT loading ------------------------------------------------------------------------


def test_hubert_frames_and_hop() -> None:
    assert HOP_16K == 320
    assert frames_for(16000) == 49
    assert frames_for(400) == 1


def test_fairseq_weight_norm_is_baked_in() -> None:
    g = torch.rand(1, 1, 4) + 0.5
    v = torch.randn(6, 3, 4)
    out = _fairseq_to_ours(
        {"encoder.pos_conv.0.weight_g": g, "encoder.pos_conv.0.weight_v": v,
         "encoder.pos_conv.0.bias": torch.zeros(6), "mask_emb": torch.zeros(6)}
    )  # fmt: skip
    conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(3, 6, 4), dim=2)
    conv.weight_g.data, conv.weight_v.data = g, v
    conv(torch.zeros(1, 3, 8))  # recompute weight from g, v
    torch.testing.assert_close(out["encoder.pos_conv.conv.weight"], conv.weight.detach())
    assert "mask_emb" not in out and "encoder.pos_conv.conv.bias" in out


class _Evil:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, ("echo should-not-run",))


def test_legacy_checkpoint_loader_refuses_foreign_code(tmp_path: Path) -> None:
    path = tmp_path / "x.pt"
    torch.save({"model": {"w": torch.ones(2)}, "cfg": _Evil()}, path, pickle_protocol=2)
    ck = load_legacy_checkpoint(path)
    assert torch.equal(ck["model"]["w"], torch.ones(2))
    assert type(ck["cfg"]).__name__ == "_Placeholder"  # os.system never called
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)  # the default safe loader refuses it


# --- config + loop -------------------------------------------------------------------------


def test_config_voice_model_switches_loop_to_rvc_blocks() -> None:
    a = AudioConfig(voice_model=Path("me.pth"), rvc_block_ms=120)
    lc = loop_config(a)
    assert lc.block_ms == 120
    assert lc.max_queue_ms > lc.block_ms
    assert loop_config(AudioConfig()).block_ms == 20


def test_config_rvc_sizes_validated() -> None:
    with pytest.raises(ValidationError, match="multiple of 10"):
        AudioConfig(rvc_block_ms=155)
    with pytest.raises(ValidationError, match="crossfade"):
        AudioConfig(rvc_block_ms=50, rvc_crossfade_ms=60)


def test_hubert_conv_features_work_in_low_precision() -> None:
    """The model runs in fp16 on GPUs; GroupNorm must still run in float32 (fairseq does)."""
    from engine.voice.rvc.hubert import _ConvFeatures

    torch.manual_seed(0)
    net = _ConvFeatures().eval()
    x = torch.randn(1, 4000)
    ref = net(x)
    low = net.to(torch.bfloat16)(x.to(torch.bfloat16))  # bf16: low precision that CPUs support
    assert low.dtype == torch.bfloat16
    torch.testing.assert_close(low.float(), ref, atol=0.1, rtol=0.1)
