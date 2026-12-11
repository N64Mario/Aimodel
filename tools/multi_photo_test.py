"""Phase 7 "Pro mode" experiment: does a character with extra photos look better when turning?

    uv run python tools/multi_photo_test.py VIDEO MAIN.jpg EXTRA.jpg [EXTRA.jpg ...] OUT_DIR
        [--pick 8] [--cpu]

For the frames with the biggest head turns, renders: driver | main photo only (today) | the
photo whose head angle is closest to the wanted one. An extra photo keeps its own face shape
(canonical keypoints) but gets the same absolute head pose as the main photo would (pose taken
from the main photo + the user's motion), so the target angle is identical in both columns;
its face is pasted into the main picture the usual way. Offline only, nothing in the app uses
this yet. Prints the angles so the choice can be checked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    import cv2
    import torch

    import engine.avatar.liveportrait.renderer as rmod
    from aip.cli import _make_renderer
    from common.config import Settings
    from engine.avatar.character import _euler_from_matrix, detect_faces, read_image
    from engine.avatar.liveportrait.crop import landmarks_px, source_crop
    from engine.avatar.liveportrait.motion import transform_keypoints
    from engine.io.frames import Frame
    from engine.output.video import letterbox
    from engine.tracking.mediapipe_tracker import MediaPipeTracker

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("video", type=Path)
    ap.add_argument("main", type=Path)
    ap.add_argument("rest", nargs="+", type=Path, help="extra photos, then OUT_DIR")
    ap.add_argument("--pick", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--frames", help="comma-separated frame numbers instead of --pick")
    ap.add_argument("--clip", help="START:END frames: render a video with fades between photos")
    ap.add_argument("--fade", type=int, default=10, help="frames a fade takes (clip)")
    ap.add_argument("--margin", type=float, default=8.0, help="degrees before switching (clip)")
    a = ap.parse_args()
    extras_paths, out_dir = a.rest[:-1], a.rest[-1]

    s = Settings()
    s.avatar = s.avatar.model_copy(update={"renderer": "liveportrait", "character_image": a.main})
    if a.cpu or not torch.cuda.is_available():
        s.avatar.device = "cpu"
    s.tracking.pose = s.tracking.hands = False

    # two passes over the video, so only the chosen frames are ever kept in memory
    def scan(keep: set[int]) -> tuple[dict[int, float], dict[int, Any], dict[int, Any], float]:
        cap = cv2.VideoCapture(str(a.video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        tracker = MediaPipeTracker(s.tracking, s.paths.models)
        yaws: dict[int, float] = {}
        kept: dict[int, Any] = {}
        kept_tracks: dict[int, Any] = {}
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = tracker.process(Frame(img, i, i * 1000 / fps))
            yaws[i] = 0.0 if t.face is None else _euler_from_matrix(t.face.transform)[1]
            if i in keep:
                kept[i], kept_tracks[i] = img, t
            i += 1
        tracker.close()
        cap.release()
        return yaws, kept, kept_tracks, fps

    listed = sorted({int(x) for x in a.frames.split(",")}) if a.frames else None
    if a.clip:
        c0, c1 = (int(x) for x in a.clip.split(":"))
        listed = list(range(c0, c1))
    yaws, _, _, fps = scan(set()) if listed is None else ({}, {}, {}, 30.0)
    order = sorted((i for i in yaws if i > 0), key=lambda i: abs(yaws[i]), reverse=True)
    chosen: list[int] = []
    for i in order:  # both directions, spread out
        if all(abs(i - j) > fps for j in chosen):
            chosen.append(i)
        if len(chosen) == a.pick:
            break
    chosen = listed or sorted(chosen)
    _, frames, tracks, _ = scan({0, *chosen})

    r = _make_renderer(s)
    net = r.net
    canvas_h = r.char.canvas.shape[0]

    # --- extra photos: their own face features, computed once ---
    sources: list[dict[str, Any]] = [{"name": a.main.stem, "src": r.src, "f_s": r.f_s,
                                       "x_s": r.x_s}]  # fmt: skip
    for p in extras_paths:
        img = read_image(p)
        faces = detect_faces(img, s.paths.models)
        if not faces:
            print(f"{p.name}: no face found, skipped")
            continue
        h, w = img.shape[:2]
        scale = canvas_h / h
        canvas = cv2.resize(img, (round(w * scale / 2) * 2, canvas_h), interpolation=cv2.INTER_AREA)
        pts = landmarks_px(faces[0].landmarks, canvas.shape[1], canvas_h)
        crop = source_crop(pts)
        crop512 = cv2.warpAffine(canvas, crop.m_o2c[:2], (512, 512), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
        small = cv2.resize(crop512, (256, 256), interpolation=cv2.INTER_AREA)
        x = net.to_input(torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        src = net.motion(x)
        sources.append({"name": p.stem, "src": src, "f_s": net.appearance(x),
                        "x_s": transform_keypoints(src)})  # fmt: skip
    for sc in sources:
        sp = sc["src"].to_params()
        sc["pitch"], sc["yaw"] = float(sp[0]), float(sp[1])
        print(f"photo {sc['name']:<14} pitch {sc['pitch']:+6.1f}  yaw {sc['yaw']:+6.1f}")

    def face_only(new: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Fix 2: line ``new``'s face up with ``base``'s (similarity transform on the landmarks),
        then take only the face (forehead to chin), feathered into ``base``."""
        fn, fb = detect_faces(new, s.paths.models), detect_faces(base, s.paths.models)
        if not fn or not fb:
            return base
        h, w = new.shape[:2]
        pn = landmarks_px(fn[0].landmarks, w, h)
        pb = landmarks_px(fb[0].landmarks, w, h)
        m, _ = cv2.estimateAffinePartial2D(pn, pb)
        if m is None:
            return base
        new = cv2.warpAffine(
            new, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        pts = pb.astype(np.int32)
        mask = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1.0)
        k = max(3, int((pts[:, 0].max() - pts[:, 0].min()) * 0.12) | 1)
        mask = cv2.erode(mask, np.ones((k // 2 | 1, k // 2 | 1), np.uint8))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
        return (mask * new + (1 - mask) * base).astype(np.uint8)

    # capture what the renderer passes to relative_keypoints (the user's motion)
    seen: dict[str, Any] = {}
    real_rel = rmod.relative_keypoints

    def spy(src: Any, drv: Any, drv0: Any, **kw: Any) -> torch.Tensor:
        seen.update(drv=drv, drv0=drv0, kw=kw)
        return real_rel(src, drv, drv0, **kw)

    rmod.relative_keypoints = spy  # type: ignore[assignment]
    r.render(Frame(frames[0], 0, 0.0), tracks[0])  # calibration
    s.avatar = s.avatar.model_copy(update={"neutral_window_s": 0.0})
    r.cfg = s.avatar
    out_dir.mkdir(parents=True, exist_ok=True)
    main_p = r.src.to_params()

    def angles() -> tuple[float, float]:
        dp, d0 = seen["drv"].to_params(), seen["drv0"].to_params()
        return float(main_p[0] + (dp[0] - d0[0])), float(main_p[1] + (dp[1] - d0[1]))

    def cost(sc: dict[str, Any], pitch: float, yaw: float) -> float:
        return abs(sc["yaw"] - yaw) + 0.5 * abs(sc["pitch"] - pitch)

    def extra_render(sc: dict[str, Any], today: np.ndarray) -> np.ndarray:
        sp = sc["src"].to_params()
        # fix 1: the main photo's head size and place (pose, t, scale); the extra photo's
        # own face shape and expression baseline
        mixed = sc["src"].with_params(np.concatenate([main_p[:7], sp[7:]]))
        x_d = real_rel(mixed, seen["drv"], seen["drv0"], **seen["kw"])
        if s.avatar.stitching:
            x_d = net.stitch(sc["x_s"], x_d)
        face = net.warp_decode(sc["f_s"], sc["x_s"], x_d)
        return face_only(r.composer.compose(face), today)

    hh = 560
    if a.clip:  # one video: driver | main photo only | with extra photos (faded)
        writer = None
        current = sources[0]  # the extra photo being faded in or out
        w = 0.0
        for n, i in enumerate(chosen):
            today = r.render(Frame(frames[i], i, i * 1000 / fps), tracks[i]).copy()
            pitch, yaw = angles()
            best = min(sources, key=lambda sc: cost(sc, pitch, yaw))
            # switch only when clearly better (no flicker on the boundary)
            want = best if cost(best, pitch, yaw) + a.margin < cost(current if w > 0 else
                                                                    sources[0], pitch, yaw) \
                else (current if w > 0 else sources[0])  # fmt: skip
            if want is not sources[0] and (w == 0 or want is current):
                current = want
                w = min(1.0, w + 1 / a.fade)
            else:
                w = max(0.0, w - 1 / a.fade)
            multi = today
            if w > 0:
                multi = (w * extra_render(current, today) + (1 - w) * today).astype(np.uint8)
            tiles = [letterbox(m, round(hh * m.shape[1] / m.shape[0]), hh)
                     for m in (frames[i], today, multi)]  # fmt: skip
            sheet = np.hstack(tiles)
            cv2.putText(sheet, f"{current['name'] if w > 0 else 'main'} {w:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)  # fmt: skip
            if writer is None:
                writer = cv2.VideoWriter(str(out_dir / "clip.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (sheet.shape[1], sheet.shape[0]))  # fmt: skip
            writer.write(sheet)
            print(f"frame {i} ({n + 1}/{len(chosen)}) pitch {pitch:+.0f} yaw {yaw:+.0f} "
                  f"-> {current['name']} {w:.1f}", flush=True)  # fmt: skip
        if writer is not None:
            writer.release()
        rmod.relative_keypoints = real_rel  # type: ignore[assignment]
        return 0

    for i in chosen:
        r.f_pose.reset()
        r.f_exp.reset()
        frame = Frame(frames[i], i, i * 1000 / fps)
        today = r.render(frame, tracks[i]).copy()
        want_pitch, want_yaw = angles()
        best = min(sources, key=lambda sc: cost(sc, want_pitch, want_yaw))
        multi = today if best is sources[0] else extra_render(best, today)
        tiles = [letterbox(m, round(hh * m.shape[1] / m.shape[0]), hh)
                 for m in (frames[i], today, multi)]  # fmt: skip
        out = out_dir / f"frame{i:05d}.jpg"
        sheet = np.hstack(tiles)
        cv2.putText(sheet, f"wanted yaw {want_yaw:+.0f}  used: {best['name']}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)  # fmt: skip
        cv2.imwrite(str(out), sheet)
        print(f"{out.name}  wanted pitch {want_pitch:+.0f} yaw {want_yaw:+.0f} -> {best['name']}")
    rmod.relative_keypoints = real_rel  # type: ignore[assignment]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
