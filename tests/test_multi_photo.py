"""Pro mode: a character with extra photos (engine/avatar/liveportrait/multi_photo.py)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from app import library
from engine.avatar.liveportrait.multi_photo import Chooser, face_mask

MAIN = (0.0, 0.0)
DOWN = (17.0, 3.0)
LEFT = (0.0, 48.0)


def run(c: Chooser, pitch: float, yaw: float, frames: int, t0: float, step_ms: float = 33.3):
    out = []
    for n in range(frames):
        out.append(c.update(pitch, yaw, t0 + n * step_ms))
    return out, t0 + frames * step_ms


def test_main_photo_while_looking_ahead() -> None:
    c = Chooser([MAIN, DOWN, LEFT], fade_s=0.33, margin_deg=8)
    out, _ = run(c, 2, 3, 30, 0)
    assert all(i == 0 and w == 0 for i, w in out)


def test_fades_in_over_the_fade_time_and_stays() -> None:
    c = Chooser([MAIN, DOWN, LEFT], fade_s=0.33, margin_deg=8)
    out, _ = run(c, 25, 10, 20, 0)
    assert out[0] == (0, 0.0) or out[0][1] < 0.15  # starts at (almost) nothing
    weights = [w for _i, w in out]
    assert weights == sorted(weights)  # only rises
    full = next(n for n, w in enumerate(weights) if w >= 1.0)
    assert 9 <= full <= 12  # ~0.33 s at 30 fps
    assert {i for i, w in out if w > 0} == {1}


def test_small_wobble_on_the_boundary_does_not_switch() -> None:
    # halfway between main (yaw 0) and the left photo (yaw 48): neither is 8 degrees better
    c = Chooser([MAIN, LEFT], fade_s=0.33, margin_deg=8)
    t = 0.0
    for yaw in (21, 27, 22, 26, 23, 25) * 5:
        i, w = c.update(0, yaw, t)
        t += 33.3
        assert i == 0 and w == 0


def test_another_extra_waits_until_the_first_has_faded_out() -> None:
    c = Chooser([MAIN, DOWN, LEFT], fade_s=0.2, margin_deg=8)
    _, t = run(c, 20, 3, 15, 0)  # looking down: the down photo is fully in
    assert c.current == 1 and c.weight == 1.0
    out, _ = run(c, 0, 50, 20, t)  # turns left
    shown = [i for i, w in out if w > 0]
    first_left = shown.index(2)
    assert all(i == 1 for i in shown[:first_left])  # down photo first fades out...
    assert out[-1] == (2, 1.0)  # ...then the left photo fades in


def test_no_fade_switches_at_once() -> None:
    c = Chooser([MAIN, DOWN], fade_s=0.0, margin_deg=8)
    assert c.update(25, 3, 0) == (1, 1.0)
    assert c.update(0, 0, 33) == (0, 0.0)


def test_face_mask_is_soft_and_inside_the_face() -> None:
    ang = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    pts = np.stack([256 + 100 * np.cos(ang), 256 + 130 * np.sin(ang)], 1).astype(np.float32)
    m = face_mask(pts, 512)
    assert m[256, 256] == pytest.approx(1.0, abs=1e-3)
    assert m[256, 400] == 0.0 and m[20, 20] == 0.0  # outside the face: untouched
    edge = m[256, 340:360]
    assert 0 < edge.min() < edge.max() < 1 or edge.max() == 0  # feathered, not a hard cut


# --- the extra photos in My Characters -----------------------------------------------------


def _png(path: Path) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    return path


def test_extra_photos_are_kept_with_their_character(tmp_path: Path) -> None:
    chars = tmp_path / "characters"
    src = tmp_path / "in"
    src.mkdir()
    anna = library.add_image(chars, _png(src / "Anna.png"))
    assert library.extra_photos(anna) == []
    a = library.add_extra(anna, _png(src / "left.png"))
    b = library.add_extra(anna, _png(src / "down.jpg"))
    assert library.extra_photos(anna) == [a, b] or set(library.extra_photos(anna)) == {a, b}
    assert library.characters(chars) == [anna]  # extras don't show up as characters
    library.remove_extra(anna, a)
    assert library.extra_photos(anna) == [b]
    library.remove_file(chars, anna)  # removing the character removes its extra photos too
    assert not library.extras_dir(anna).exists()


def test_at_most_six_extra_photos(tmp_path: Path) -> None:
    chars = tmp_path / "characters"
    anna = library.add_image(chars, _png(tmp_path / "Anna.png"))
    for n in range(library.MAX_EXTRAS):
        library.add_extra(anna, _png(tmp_path / f"p{n}.png"))
    with pytest.raises(ValueError, match="up to 6"):
        library.add_extra(anna, _png(tmp_path / "one more.png"))


# --- cloud: the extra photos are uploaded and used on the pod ------------------------------


def test_extra_photos_go_to_the_cloud_worker(tmp_path: Path) -> None:
    from common.config import Settings
    from engine.cloud.remote import cloud_files
    from worker.server import apply_files

    main = _png(tmp_path / "anna.png")
    extras = [_png(tmp_path / "left.png"), _png(tmp_path / "down.png")]
    s = Settings(data_dir=tmp_path / "data")
    s.avatar = s.avatar.model_copy(update={"renderer": "liveportrait", "character_image": main,
                                           "extra_images": extras})  # fmt: skip
    files = cloud_files(s, "video")
    assert files["extra_0"] == extras[0] and files["extra_1"] == extras[1]
    on_pod = {k: Path(f"/up/{k}.png") for k in files}
    raw = {"avatar": {"character_image": str(main), "extra_images": [str(e) for e in extras]}}
    out = apply_files(raw, on_pod)
    assert out["avatar"]["character_image"] == str(Path("/up/character.png"))
    assert out["avatar"]["extra_images"] == [str(Path("/up/extra_0.png")),
                                             str(Path("/up/extra_1.png"))]  # fmt: skip


# --- the real thing (needs the models; run by hand) ----------------------------------------


@pytest.mark.slow
def test_renderer_fades_in_the_down_photo() -> None:  # pragma: no cover - manual
    """uv run pytest -m slow tests/test_multi_photo.py (needs data/models and the samples)."""
    import cv2

    from common.config import Settings
    from engine.avatar.factory import make_renderer
    from engine.io.frames import Frame
    from engine.tracking.mediapipe_tracker import MediaPipeTracker

    root = Path(os.environ.get("AIP_MULTI_PHOTO_DIR", "H:/tmp/mp"))
    if not (root / "main_front.jpg").exists():
        pytest.skip("cropped sample photos not found")
    s = Settings()
    s.avatar = s.avatar.model_copy(update={
        "renderer": "liveportrait", "character_image": root / "main_front.jpg",
        "extra_images": [root / "extra_down.jpg"], "device": "cpu", "neutral_window_s": 0.0,
        "extra_fade_s": 0.0,
    })  # fmt: skip
    s.tracking.pose = s.tracking.hands = False
    r = make_renderer(s)
    assert r.extras is not None and len(r.extras.sources) == 1
    cap = cv2.VideoCapture("samples/phase4/driving.mp4")
    tracker = MediaPipeTracker(s.tracking, s.paths.models)
    want = {0, 2016}
    shown = None
    for i in range(2017):
        ok, img = cap.read()
        assert ok
        t = tracker.process(Frame(img, i, i * 1000 / 30))
        if i in want:
            out = r.render(Frame(img, i, i * 1000 / 30), t)
            assert out.shape[:2] == r.char.canvas.shape[:2]
            shown = r.extras.shown
    tracker.close()
    assert shown == "extra_down"  # looking down: the down photo is used
