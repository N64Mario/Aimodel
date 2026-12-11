"""Build the video renderer from the settings (shared by the CLI and the app's video engine)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.config import Settings
from engine.avatar.mouth import MouthSignal


def make_renderer(s: Settings, *, mouth: MouthSignal | None = None, profile: bool = False) -> Any:
    """Debug overlay (no character) or the LivePortrait avatar.

    ``mouth`` drives lip sync from the voice when ``avatar.lip_sync`` is on (the live voice
    engine, or the audio of a test video).
    """
    if s.avatar.renderer == "debug":
        from engine.avatar.debug_overlay import DebugOverlayRenderer

        return DebugOverlayRenderer()

    from engine.avatar.character import prepare_character, read_image
    from engine.avatar.liveportrait.network import LivePortraitNet, pick_device
    from engine.avatar.liveportrait.renderer import LivePortraitRenderer

    assert s.avatar.character_image is not None
    char = prepare_character(
        s.avatar.character_image,
        s.paths.models,
        canvas_height=s.avatar.canvas_height,
        with_matte=s.avatar.background != "original",
    )
    bg = None
    if s.avatar.background == "image":
        if s.output.background_path is None:
            raise ValueError("background is 'image' but no background picture is chosen")
        bg = read_image(s.output.background_path)
    net = LivePortraitNet(
        s.paths.models,
        pick_device(s.avatar.device),
        s.avatar.fp16,
        compile=s.avatar.compile,
        cuda_graphs=s.avatar.cuda_graphs,
    )
    if s.avatar.lip_sync == "off":
        mouth = None
    extras = [p for p in s.avatar.extra_images if Path(p).exists()]
    return LivePortraitRenderer(net, char, s.avatar, background=bg, mouth=mouth, profile=profile,
                                extras=extras, models_dir=s.paths.models)  # fmt: skip


def renderer_device(renderer: Any) -> str:
    """ "cuda" / "cpu" for the avatar, "cpu" for the debug overlay (for the status line)."""
    net = getattr(renderer, "net", None)
    dev = getattr(net, "device", None)
    return str(getattr(dev, "type", "cpu"))
