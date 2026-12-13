"""Build the voice loop pieces from the app config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from common.config import AudioConfig
from engine.voice.dsp import Chain, Gain, GateConfig, NoiseGate, Processor, SyncDelay
from engine.voice.loop import LoopConfig

if TYPE_CHECKING:
    from engine.voice.rvc.stream import RvcStream, SegmentConverter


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


def voice_index_for(a: AudioConfig, model: Path, voices_dir: Path) -> Path | None:
    """The configured index, else ``<voice>.index`` next to the voice file (if it exists)."""
    if a.voice_index is not None:
        return resolve_voice_file(a.voice_index, voices_dir)
    sibling = model.with_suffix(".index")
    return sibling if sibling.exists() else None


def voice_version(model: Path) -> str:
    """RVC version of an imported ``.onnx`` voice, from the ``.json`` written next to it."""
    meta = model.with_suffix(".json")
    if meta.exists():
        return str(json.loads(meta.read_text(encoding="utf-8")).get("version", "v2"))
    return "v2"


def voice_key(a: AudioConfig, voices_dir: Path) -> tuple[str, str, str]:
    """What identifies a loaded voice: (model file, index file, device)."""
    assert a.voice_model is not None
    model = resolve_voice_file(a.voice_model, voices_dir)
    index = voice_index_for(a, model, voices_dir)
    return str(model), str(index or ""), a.rvc_device


def load_voice(a: AudioConfig, models_dir: Path, voices_dir: Path) -> SegmentConverter:
    """Load the voice (``.onnx``: ONNX Runtime; ``.pth``: PyTorch) and its shared encoders."""
    assert a.voice_model is not None
    model = resolve_voice_file(a.voice_model, voices_dir)
    if not model.exists():
        raise FileNotFoundError(f"voice file not found: {model}")
    index = voice_index_for(a, model, voices_dir)
    voice: SegmentConverter
    if model.suffix.lower() == ".onnx":
        from engine.voice.rvc.onnx_voice import OnnxVoice, encoder_paths

        hubert, rmvpe = encoder_paths(models_dir, voice_version(model))
        if not (hubert.exists() and rmvpe.exists()):
            from engine.voice.rvc.export import ensure_encoders_onnx

            hubert, rmvpe = ensure_encoders_onnx(models_dir, voice_version(model))
        voice = OnnxVoice(model, hubert, rmvpe, index, device=a.rvc_device)
    else:
        from engine.models import ensure_model
        from engine.voice.rvc.voice import RvcVoice

        if a.rvc_device == "dml":
            raise ValueError("DirectML (dml) needs an imported .onnx voice: aip voice import")
        voice = RvcVoice(
            model,
            hubert_path=ensure_model("rvc_hubert_base", models_dir, timeout_s=600),
            rmvpe_path=ensure_model("rvc_rmvpe", models_dir, timeout_s=600),
            index_path=index,
            device=a.rvc_device,
        )
    return voice


def build_voice_stream(
    a: AudioConfig, models_dir: Path, voices_dir: Path, voice: SegmentConverter | None = None
) -> RvcStream:
    """The streaming voice changer; pass ``voice`` to reuse one that is already loaded."""
    from engine.voice.rvc.npdsp import VoiceParams
    from engine.voice.rvc.stream import RvcStream, StreamConfig

    if voice is None:
        voice = load_voice(a, models_dir, voices_dir)

    params = VoiceParams(pitch_shift=a.pitch_shift, index_rate=a.index_rate, protect=a.protect)
    cfg = StreamConfig(
        block_ms=a.rvc_block_ms, context_ms=a.rvc_context_ms, crossfade_ms=a.rvc_crossfade_ms
    )
    return RvcStream(voice, params, cfg, a.sample_rate)


def build_chain(
    a: AudioConfig,
    models_dir: Path | None = None,
    voices_dir: Path | None = None,
    voice: SegmentConverter | None = None,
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
        procs.append(build_voice_stream(a, models_dir, voices_dir, voice))
    procs.append(Gain(a.output_gain_db))
    return Chain(procs)


def apply_live_update(chain: Chain, msg: dict[str, Any]) -> None:
    """Apply live changes to a running chain (no restart).

    ``msg`` = ``{"voice": {"pitch_shift", "index_rate", "protect"}, "gate_open_db",
    "output_gain_db"}``, any subset. Unknown fields are ignored.
    """
    import dataclasses

    from engine.voice.rvc.stream import RvcStream

    voice = msg.get("voice") or {}
    for proc in chain.processors:
        if isinstance(proc, RvcStream) and voice:
            fields = {k: float(v) for k, v in voice.items()
                      if k in ("pitch_shift", "index_rate", "protect")}  # fmt: skip
            proc.params = dataclasses.replace(proc.params, **fields)
        elif isinstance(proc, NoiseGate) and "gate_open_db" in msg:
            proc.cfg = dataclasses.replace(proc.cfg, open_db=float(msg["gate_open_db"]))
        elif isinstance(proc, SyncDelay) and "sync_delay_ms" in msg:
            proc.set_delay_ms(float(msg["sync_delay_ms"]))
        elif isinstance(proc, Gain) and "output_gain_db" in msg:
            proc.factor = float(10 ** (float(msg["output_gain_db"]) / 20))
        elif hasattr(proc, "update") and voice and not isinstance(proc, (NoiseGate, Gain)):
            proc.update(voice=voice)  # the cloud voice: only voice changes go to the pod
