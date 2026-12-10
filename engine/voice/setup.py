"""Build the voice loop pieces from the app config."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from common.config import AudioConfig
from engine.voice.dsp import Chain, Gain, GateConfig, NoiseGate, Processor
from engine.voice.loop import LoopConfig

if TYPE_CHECKING:
    from engine.voice.rvc.stream import RvcStream


def uses_voice_model(a: AudioConfig) -> bool:
    return a.voice_model is not None


def loop_config(a: AudioConfig) -> LoopConfig:
    # With a voice model the loop hands the model whole RVC blocks.
    block_ms = a.rvc_block_ms if uses_voice_model(a) else a.block_ms
    return LoopConfig(
        sample_rate=a.sample_rate,
        block_ms=block_ms,
        jitter_ms=a.jitter_ms,
        max_queue_ms=max(a.max_queue_ms, block_ms + a.jitter_ms + 10),
    )


def resolve_voice_file(path: Path, voices_dir: Path) -> Path:
    """An absolute or existing path is used as is; a bare name is looked up in My Voices."""
    if path.is_absolute() or path.exists():
        return path
    return voices_dir / path


def build_voice_stream(a: AudioConfig, models_dir: Path, voices_dir: Path) -> RvcStream:
    """Load the RVC voice (downloads the shared base models on first use)."""
    from engine.models import ensure_model
    from engine.voice.rvc.stream import RvcStream, StreamConfig
    from engine.voice.rvc.voice import RvcVoice, VoiceParams

    assert a.voice_model is not None
    voice = RvcVoice(
        resolve_voice_file(a.voice_model, voices_dir),
        hubert_path=ensure_model("rvc_hubert_base", models_dir, timeout_s=600),
        rmvpe_path=ensure_model("rvc_rmvpe", models_dir, timeout_s=600),
        index_path=None if a.voice_index is None else resolve_voice_file(a.voice_index, voices_dir),
        device=a.rvc_device,
    )
    params = VoiceParams(pitch_shift=a.pitch_shift, index_rate=a.index_rate, protect=a.protect)
    cfg = StreamConfig(
        block_ms=a.rvc_block_ms, context_ms=a.rvc_context_ms, crossfade_ms=a.rvc_crossfade_ms
    )
    return RvcStream(voice, params, cfg, a.sample_rate)


def build_chain(
    a: AudioConfig, models_dir: Path | None = None, voices_dir: Path | None = None
) -> Chain:
    """Noise gate -> voice model (if one is set) -> output gain."""
    procs: list[Processor] = []
    if a.gate:
        procs.append(
            NoiseGate(GateConfig(open_db=a.gate_open_db, hold_ms=a.gate_hold_ms), a.sample_rate)
        )
    if uses_voice_model(a):
        if models_dir is None or voices_dir is None:
            raise ValueError("a voice model needs models_dir and voices_dir")
        procs.append(build_voice_stream(a, models_dir, voices_dir))
    procs.append(Gain(a.output_gain_db))
    return Chain(procs)
