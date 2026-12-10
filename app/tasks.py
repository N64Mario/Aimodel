"""Slow, Qt-free actions the pages run in the background (see ``app.jobs``)."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.config import Settings

TRY_SECONDS = 20.0


def check_character(image: Path, models_dir: Path) -> list[dict[str, Any]]:
    """The picture's quality check as plain dicts (saved next to the picture)."""
    from engine.avatar.character import check_quality, detect_faces, read_image

    img = read_image(image)
    issues = check_quality(img, detect_faces(img, models_dir))
    return [asdict(i) for i in issues]


def try_voice(s: Settings, source: Path, seconds: float = TRY_SECONDS) -> dict[str, Any]:
    """Run the current voice settings over the first ``seconds`` of a recording.

    Returns the output wav path and how fast it ran (real-time factor: under ~0.8 is OK live).
    """
    from engine.voice.fileio import read_audio, write_wav
    from engine.voice.loop import process_offline
    from engine.voice.setup import build_chain, loop_config

    sr = s.audio.sample_rate
    audio = read_audio(source, sr)[: int(seconds * sr)]
    if len(audio) < sr // 2:
        raise ValueError("The recording is shorter than half a second.")
    chain = build_chain(s.audio, s.paths.models, s.paths.voices)
    t0 = time.perf_counter()
    out, _core = process_offline(audio, loop_config(s.audio), chain)
    took = time.perf_counter() - t0
    dst = s.paths.cache / "try-voice.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)
    write_wav(dst, out, sr)
    return {"path": dst, "seconds": len(out) / sr, "rtf": took / max(len(audio) / sr, 1e-6)}


def import_voice(s: Settings, pth: Path, name: str, index: Path | None, replace: bool) -> Path:
    from engine.voice.rvc.export import import_voice as _import

    return _import(pth, s.paths.voices, s.paths.models, name=name, index=index,
                   replace=replace, consent=True)  # fmt: skip
