"""The user's libraries: My Characters, My Voices, backgrounds (plain files in the data folder).

No Qt here, so it is easy to test. Adding a file copies it into the library (the user's original
stays where it was); deleting removes only the library copy.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VOICE_TYPES = (".onnx", ".pth")


def safe_name(text: str, fallback: str = "item") -> str:
    """A file-name-safe version of ``text`` (letters, digits, space, - _ .)."""
    name = re.sub(r"[^\w .-]+", "", text, flags=re.UNICODE).strip(" .")
    return name[:60] or fallback


def unique_path(folder: Path, stem: str, suffix: str) -> Path:
    path = folder / f"{stem}{suffix}"
    i = 2
    while path.exists():
        path = folder / f"{stem} ({i}){suffix}"
        i += 1
    return path


def _images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_TYPES]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)  # newest first


def add_image(folder: Path, src: Path, name: str | None = None) -> Path:
    if src.suffix.lower() not in IMAGE_TYPES:
        raise ValueError(f"{src.name}: pictures must be {', '.join(IMAGE_TYPES)}")
    folder.mkdir(parents=True, exist_ok=True)
    dst = unique_path(folder, safe_name(name or src.stem, "picture"), src.suffix.lower())
    shutil.copy2(src, dst)
    return dst


def remove_file(folder: Path, path: Path) -> None:
    """Delete a library file (and its ``.json`` notes). Refuses anything outside ``folder``."""
    path = path.resolve()
    if path.parent != folder.resolve():
        raise ValueError(f"{path} is not in {folder}")
    path.unlink(missing_ok=True)
    path.with_suffix(".check.json").unlink(missing_ok=True)
    extras = extras_dir(path)
    if extras.is_dir() and extras.parent == folder.resolve():
        shutil.rmtree(extras, ignore_errors=True)


# --- characters ---------------------------------------------------------------------------


def characters(folder: Path) -> list[Path]:
    return _images(folder)


def backgrounds(folder: Path) -> list[Path]:
    return _images(folder)


# --- extra photos of a character (Pro, engine/avatar/liveportrait/multi_photo.py) -------------

MAX_EXTRAS = 6
EXTRA_BLOCKING = {"no_face", "many_faces"}
"""An extra photo may look sideways or down (that's the point); it just needs one face."""


def extras_dir(character: Path) -> Path:
    """``Anna.png`` keeps its extra photos in ``Anna.extras/`` next to it."""
    return character.with_name(f"{character.stem}.extras")


def extra_photos(character: Path) -> list[Path]:
    folder = extras_dir(character)
    if not folder.is_dir():
        return []
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_TYPES]
    return sorted(files, key=lambda f: (f.stat().st_mtime, f.name))[:MAX_EXTRAS]


def add_extra(character: Path, src: Path) -> Path:
    if len(extra_photos(character)) >= MAX_EXTRAS:
        raise ValueError(f"A character can have up to {MAX_EXTRAS} extra photos.")
    return add_image(extras_dir(character), src)


def remove_extra(character: Path, path: Path) -> None:
    remove_file(extras_dir(character), path)


def save_check(image: Path, issues: list[dict[str, Any]]) -> None:
    """Remember the quality check of a character picture next to it."""
    image.with_suffix(".check.json").write_text(json.dumps(issues), encoding="utf-8")


def load_check(image: Path) -> list[dict[str, Any]] | None:
    f = image.with_suffix(".check.json")
    if not f.exists() or f.stat().st_mtime < image.stat().st_mtime:
        return None
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


# --- voices -------------------------------------------------------------------------------


@dataclass(frozen=True)
class VoiceEntry:
    path: Path
    name: str
    kind: str
    """"onnx" (imported, fast) or "pth" (PyTorch)."""
    has_index: bool
    meta: dict[str, Any]

    @property
    def file_name(self) -> str:
        return self.path.name


def voices(folder: Path) -> list[VoiceEntry]:
    """Voices in My Voices. An imported ``X.onnx`` hides a ``X.pth`` of the same name."""
    if not folder.exists():
        return []
    out: dict[str, VoiceEntry] = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.suffix.lower() not in VOICE_TYPES:
            continue
        meta: dict[str, Any] = {}
        mf = f.with_suffix(".json")
        if mf.exists():
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
        e = VoiceEntry(f, str(meta.get("name") or f.stem), f.suffix.lower()[1:],
                       f.with_suffix(".index").exists(), meta)  # fmt: skip
        if f.stem not in out or e.kind == "onnx":
            out[f.stem] = e
    return sorted(out.values(), key=lambda e: e.name.lower())


def remove_voice(folder: Path, entry: VoiceEntry) -> None:
    """Delete the voice and its .index / .json (and a same-name .pth / .onnx)."""
    if entry.path.resolve().parent != folder.resolve():
        raise ValueError(f"{entry.path} is not in {folder}")
    for suffix in (".onnx", ".pth", ".index", ".json"):
        entry.path.with_suffix(suffix).unlink(missing_ok=True)


def find_index_for(pth: Path) -> Path | None:
    """The ``.index`` that usually ships next to an RVC ``.pth`` (same name, or the only one)."""
    same = pth.with_suffix(".index")
    if same.exists():
        return same
    found = sorted(pth.parent.glob("*.index"))
    if len(found) == 1:
        return found[0]
    stem = pth.stem.lower()
    named = [f for f in found if stem in f.stem.lower()]
    return named[0] if len(named) == 1 else None
