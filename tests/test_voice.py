"""Voice loop (Phase 2 step 1): ring buffer, noise gate, device matching, core loop, files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.config import AudioConfig
from engine.avatar.mouth import MouthMailbox
from engine.voice.devices import DeviceNotFound, find_device, host_api_index, is_feedback_loop
from engine.voice.dsp import F32, Chain, Gain, GateConfig, NoiseGate, rms_db
from engine.voice.fileio import read_wav, write_wav
from engine.voice.lipsync import MouthFeed
from engine.voice.loop import LoopConfig, VoiceCore, process_offline
from engine.voice.ring import AudioRing
from engine.voice.setup import build_chain, loop_config

SR = 48000


def tone(seconds: float, db: float, hz: float = 220.0) -> F32:
    t = np.arange(int(SR * seconds)) / SR
    amp = 10 ** (db / 20) * np.sqrt(2)  # RMS of a sine = amp / sqrt(2)
    out: F32 = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    return out


# --- ring -------------------------------------------------------------------------------


def test_ring_fifo_and_wraparound() -> None:
    r = AudioRing(8)
    out = np.zeros(5, np.float32)
    for start in range(0, 40, 5):
        r.write(np.arange(start, start + 5, dtype=np.float32))
        assert r.read_into(out) == 5
        assert out.tolist() == list(range(start, start + 5))
    assert r.dropped == 0


def test_ring_drops_oldest_when_full() -> None:
    r = AudioRing(4)
    assert r.write(np.arange(3, dtype=np.float32)) == 0
    assert r.write(np.arange(3, 6, dtype=np.float32)) == 2
    out = np.zeros(4, np.float32)
    assert r.read_into(out) == 4
    assert out.tolist() == [2, 3, 4, 5]
    assert r.dropped == 2


def test_ring_oversized_write_keeps_newest() -> None:
    r = AudioRing(4)
    r.write(np.arange(10, dtype=np.float32))
    out = np.zeros(4, np.float32)
    assert r.read_into(out) == 4
    assert out.tolist() == [6, 7, 8, 9]


def test_ring_partial_read_and_trim() -> None:
    r = AudioRing(16)
    r.write(np.arange(10, dtype=np.float32))
    assert r.trim(4) == 6
    out = np.full(6, -1, np.float32)
    assert r.read_into(out) == 4
    assert out.tolist() == [6, 7, 8, 9, -1, -1]


# --- dsp --------------------------------------------------------------------------------


def test_rms_db() -> None:
    assert rms_db(tone(0.1, -20)) == pytest.approx(-20, abs=0.1)
    assert rms_db(np.zeros(100, np.float32)) == -120.0


def run_blocks(proc: NoiseGate | Chain, x: F32, n: int = 960) -> F32:
    out = np.zeros_like(x)
    for i in range(0, len(x) - n + 1, n):
        out[i : i + n] = proc.process(x[i : i + n].copy())
    return out


def test_gate_mutes_quiet_and_passes_voice() -> None:
    gate = NoiseGate(GateConfig(open_db=-50, hold_ms=100), SR)
    quiet = run_blocks(gate, tone(0.5, -65))
    assert np.abs(quiet).max() == 0.0
    loud_in = tone(0.5, -20)
    loud = run_blocks(gate, loud_in)
    # after the 5 ms attack the voice passes unchanged
    assert np.allclose(loud[2400:], loud_in[2400:], atol=1e-6)


def test_gate_hold_then_release_without_clicks() -> None:
    gate = NoiseGate(GateConfig(open_db=-50, hold_ms=100, release_ms=80), SR)
    x = np.concatenate([tone(0.3, -20), tone(0.6, -70)])
    y = run_blocks(gate, x)
    tail_start = int(0.3 * SR)
    # hold: the first 100 ms of the quiet part are not touched
    held = slice(tail_start, tail_start + int(0.09 * SR))
    assert np.allclose(y[held], x[held], atol=1e-6)
    assert np.abs(y[-SR // 10 :]).max() == 0.0  # closed at the end
    assert gate.gain == 0.0
    # ramp: no sample-to-sample jump bigger than the signal itself allows
    assert np.abs(np.diff(y)).max() < 0.02


def test_gate_hysteresis_keeps_open_between_thresholds() -> None:
    gate = NoiseGate(GateConfig(open_db=-50, hysteresis_db=6, hold_ms=0), SR)
    run_blocks(gate, tone(0.1, -30))
    run_blocks(gate, tone(0.5, -53))  # below open, above close (-56)
    assert gate.is_open


def test_gain_and_clip() -> None:
    g = Gain(6.0)
    y = g.process(np.array([0.1, 0.9, -0.9], np.float32))
    assert y[0] == pytest.approx(0.1995, abs=1e-3)
    assert y[1] == 1.0 and y[2] == -1.0


# --- devices ----------------------------------------------------------------------------

APIS = [
    {"name": "MME", "default_input_device": 0, "default_output_device": 1},
    {"name": "Windows WASAPI", "default_input_device": 2, "default_output_device": 3},
]


def dev(name: str, api: int, i: int, o: int) -> dict[str, object]:
    return {
        "name": name,
        "hostapi": api,
        "max_input_channels": i,
        "max_output_channels": o,
        "default_samplerate": 48000.0,
    }


DEVS = [
    dev("CABLE Input (VB-Audio Virtual C", 0, 0, 2),
    dev("Speakers (MME)", 0, 0, 2),
    dev("Microphone (USB Mic)", 1, 1, 0),
    dev("Speakers (Realtek)", 1, 0, 2),
    dev("CABLE Input 16ch (VB-Audio Virtual Cable)", 1, 0, 16),
    dev("CABLE Input (VB-Audio Virtual Cable)", 1, 0, 2),
    dev("CABLE Output (VB-Audio Virtual Cable)", 1, 2, 0),
]


def test_find_device_prefers_exact_name_on_wasapi() -> None:
    d = find_device(DEVS, APIS, "CABLE Input", "output")
    assert d.index == 5
    assert d.host_api == "Windows WASAPI"


def test_find_device_default_and_kind() -> None:
    assert find_device(DEVS, APIS, None, "input").index == 2
    assert find_device(DEVS, APIS, None, "output").index == 3
    assert find_device(DEVS, APIS, "cable output", "input").index == 6
    with pytest.raises(DeviceNotFound):
        find_device(DEVS, APIS, "CABLE Output", "output")  # it's an input device


def test_feedback_loop_detected() -> None:
    cable_out = find_device(DEVS, APIS, "CABLE Output", "input")
    cable_in = find_device(DEVS, APIS, "CABLE Input", "output")
    mic = find_device(DEVS, APIS, "USB Mic", "input")
    assert is_feedback_loop(cable_out, cable_in)
    assert not is_feedback_loop(mic, cable_in)


def test_host_api_missing() -> None:
    with pytest.raises(DeviceNotFound):
        host_api_index(APIS, "asio")


# --- core loop --------------------------------------------------------------------------


class Doubler:
    def process(self, block: F32) -> F32:
        block *= 2
        return block


def test_offline_matches_processor() -> None:
    x = tone(0.5, -20)
    y, core = process_offline(x, LoopConfig(sample_rate=SR, block_ms=20), Doubler())
    assert np.allclose(y, 2 * x[: len(y)])
    assert core.blocks == len(y) // 960
    assert len(core.process_stats) == core.blocks


def test_core_jitter_buffer_and_underrun() -> None:
    cfg = LoopConfig(sample_rate=SR, block_ms=20, jitter_ms=10, max_queue_ms=80)
    core = VoiceCore(cfg, Doubler())
    out = np.zeros(480, np.float32)  # 10 ms output callback
    core.push_input(np.ones(960, np.float32))
    assert core.step()
    assert not core.step()  # nothing left
    core.pull_output(out)  # 20 ms queued, needs 10 + 10: starts
    assert out.tolist() == [2.0] * 480
    core.pull_output(out)
    assert out.tolist() == [2.0] * 480
    core.pull_output(out)  # empty -> silence, underrun, re-buffer
    assert core.underruns == 1 and not out.any()


def test_core_caps_queue_delay() -> None:
    cfg = LoopConfig(sample_rate=SR, block_ms=20, jitter_ms=10, max_queue_ms=40)
    core = VoiceCore(cfg, Doubler())
    for _ in range(10):  # 200 ms in, nobody plays it
        core.push_input(np.ones(960, np.float32))
        core.step()
    assert core.out_ring.available() <= cfg.ms_to_n(40)
    assert core.out_ring.dropped > 0


def test_build_chain_from_config() -> None:
    a = AudioConfig(gate_open_db=-40, output_gain_db=0)
    assert loop_config(a).block_n == 960
    chain = build_chain(a)
    assert isinstance(chain.processors[0], NoiseGate)
    y = run_blocks(chain, tone(0.2, -60))
    assert not y.any()
    chain = build_chain(AudioConfig(gate=False))
    assert not any(isinstance(p, NoiseGate) for p in chain.processors)


def test_config_rejects_queue_below_jitter() -> None:
    with pytest.raises(ValueError):
        AudioConfig(jitter_ms=50, max_queue_ms=40)


# --- lip-sync feed + files --------------------------------------------------------------


def test_mouth_feed_opens_on_voice() -> None:
    box = MouthMailbox()
    feed = MouthFeed(box, SR, 960)
    # quiet room noise first (sets the meter's noise floor), then a loud voice
    noise = (np.random.default_rng(0).standard_normal(SR // 2) * 10 ** (-70 / 20)).astype(
        np.float32
    )
    x = np.concatenate([noise, noise[: SR // 4] + tone(0.25, -20, hz=700)])
    for i in range(0, len(x) - 959, 960):
        feed(x[i : i + 960])
    assert feed.value > 0.5
    with pytest.raises(ValueError):
        feed(np.zeros(100, np.float32))


def test_wav_roundtrip(tmp_path: Path) -> None:
    x = tone(0.1, -10)
    p = tmp_path / "a.wav"
    write_wav(p, x, SR)
    y, sr = read_wav(p)
    assert sr == SR
    assert np.allclose(x, y, atol=1e-4)


# --- voice held back to match the lips (cloud) --------------------------------------------------


def test_sync_delay_holds_the_voice_back_exactly() -> None:
    from engine.voice.dsp import SyncDelay

    sr, n = 48000, 480
    d = SyncDelay(sr, delay_ms=100)  # 4800 samples
    x = np.arange(20 * n, dtype=np.float32) / (20 * n)
    out = np.concatenate([d.process(x[i : i + n].copy()) for i in range(0, len(x), n)])
    assert np.allclose(out[:4800], 0.0)
    assert np.allclose(out[4800:], x[: len(x) - 4800])


def test_sync_delay_changes_without_jumps() -> None:
    from engine.voice.dsp import SyncDelay

    sr, n = 48000, 480
    d = SyncDelay(sr)
    t = np.arange(60 * n) / sr
    x = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    outs = []
    for k, i in enumerate(range(0, len(x), n)):
        if k == 20:
            d.set_delay_ms(250)
        if k == 40:
            d.set_delay_ms(120)
        outs.append(d.process(x[i : i + n].copy()))
    out = np.concatenate(outs)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert np.abs(np.diff(out)).max() < 0.1  # crossfaded: no click (a 220 Hz sine moves < 0.015)
    assert d.delay_ms == 120.0
    # before any delay is set, the voice passes straight through
    d2 = SyncDelay(sr)
    blk = x[:n].copy()
    assert np.array_equal(d2.process(blk.copy()), blk)


def test_sync_delay_is_set_live_and_clamped() -> None:
    from engine.voice.dsp import Chain, SyncDelay
    from engine.voice.setup import apply_live_update

    d = SyncDelay(48000)
    apply_live_update(Chain([d]), {"sync_delay_ms": 340})
    assert d.delay_ms == 340.0
    d.set_delay_ms(5000)
    assert d.delay_ms == 1000.0


def test_voice_is_held_back_by_the_difference() -> None:
    from app.controller import sync_delay

    assert sync_delay(None, 100.0) is None
    assert sync_delay(430.0, 190.0) == 240.0  # video 0.43 s, voice 0.19 s
    assert sync_delay(100.0, 300.0) == 0.0  # the voice is already later: never negative
    assert sync_delay(5000.0, 0.0) == 1000.0
