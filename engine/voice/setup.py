"""Build the voice loop pieces from the app config."""

from __future__ import annotations

from common.config import AudioConfig
from engine.voice.dsp import Chain, Gain, GateConfig, NoiseGate, Processor
from engine.voice.loop import LoopConfig


def loop_config(a: AudioConfig) -> LoopConfig:
    return LoopConfig(
        sample_rate=a.sample_rate,
        block_ms=a.block_ms,
        jitter_ms=a.jitter_ms,
        max_queue_ms=a.max_queue_ms,
    )


def build_chain(a: AudioConfig) -> Chain:
    """Noise gate -> (voice model, Phase 2 step 3) -> output gain."""
    procs: list[Processor] = []
    if a.gate:
        procs.append(
            NoiseGate(GateConfig(open_db=a.gate_open_db, hold_ms=a.gate_hold_ms), a.sample_rate)
        )
    procs.append(Gain(a.output_gain_db))
    return Chain(procs)
