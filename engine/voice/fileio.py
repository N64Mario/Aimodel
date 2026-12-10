"""Read any media file's audio (via ffmpeg, dev only) and write mono WAV files for checks."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]


def read_audio(path: Path, sample_rate: int) -> F32:
    """Mono float32 audio of a media file at ``sample_rate`` (needs ffmpeg on PATH)."""
    if not path.exists():
        raise FileNotFoundError(path)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
           "-f", "f32le", "-"]  # fmt: skip
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found: needed to read audio files") from None
    return np.frombuffer(raw, np.float32).copy()


def write_wav(path: Path, x: F32, sample_rate: int) -> None:
    """16-bit mono WAV (clipped to -1..1)."""
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[F32, int]:
    """Mono float32 samples + sample rate of a 16-bit WAV written by :func:`write_wav`."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit WAV is supported")
        sr, ch = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    x: F32 = pcm.astype(np.float32) / np.float32(32767)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1, dtype=np.float32)
    return x, sr
