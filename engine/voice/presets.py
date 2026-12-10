"""Voice presets: named, saved voice settings the user switches between with one click.

A preset is a small JSON file in ``My Voices/presets/``. It holds only the "sound" settings
(which voice, pitch, index strength, protect); devices and latency stay in the main config.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from common.config import AudioConfig

_NAME = re.compile(r"^[\w][\w .-]{0,47}$")


class VoicePreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice_model: Path | None = None
    voice_index: Path | None = None
    pitch_shift: float = Field(0.0, ge=-24.0, le=24.0)
    index_rate: float = Field(0.5, ge=0.0, le=1.0)
    protect: float = Field(0.33, ge=0.0, le=0.5)

    @classmethod
    def from_audio(cls, a: AudioConfig) -> VoicePreset:
        return cls(**{k: getattr(a, k) for k in cls.model_fields})

    def apply(self, a: AudioConfig) -> None:
        for k in type(self).model_fields:
            setattr(a, k, getattr(self, k))


def presets_dir(voices_dir: Path) -> Path:
    return voices_dir / "presets"


def _path(voices_dir: Path, name: str) -> Path:
    if not _NAME.match(name):
        raise ValueError(f"preset name {name!r}: use letters, digits, space, . - _ (max 48)")
    return presets_dir(voices_dir) / f"{name}.json"


def save_preset(voices_dir: Path, name: str, preset: VoicePreset) -> Path:
    path = _path(voices_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_preset(voices_dir: Path, name: str) -> VoicePreset:
    path = _path(voices_dir, name)
    if not path.exists():
        have = ", ".join(list_presets(voices_dir)) or "none yet"
        raise FileNotFoundError(f"no preset {name!r} (saved presets: {have})")
    return VoicePreset.model_validate(json.loads(path.read_text(encoding="utf-8")))


def list_presets(voices_dir: Path) -> list[str]:
    d = presets_dir(voices_dir)
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


def delete_preset(voices_dir: Path, name: str) -> bool:
    path = _path(voices_dir, name)
    if path.exists():
        path.unlink()
        return True
    return False
