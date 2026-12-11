"""Pro mode: a character with extra photos (head turned, looking down, ...).

One photo has to be stretched for every head angle; past ~20-30 degrees the eyes and face look
less natural. With extra photos of the same character, the photo whose head angle is closest
to the wanted one is animated too, and only its face (forehead to chin) is faded into the main
picture. Checked offline first (tools/multi_photo_test.py, 2026-12-11):

- The extra photo gets the main photo's head pose, place and size and keeps its own face
  shape, so the target angle is identical; the result is then lined up with the main face
  (landmarks, similarity transform) because the two faces' keypoints aren't centred alike.
- Only the face is blended (feathered hull of the landmarks): hair, neck and clothes stay from
  the main photo, so there is no seam.
- Switching fades over ``extra_fade_s`` and happens only when another photo is clearly closer
  (``extra_margin_deg``), so the face doesn't flicker on a boundary.

While an extra photo is shown, the face networks run twice per frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from engine.avatar.liveportrait.motion import KpInfo, relative_keypoints, transform_keypoints

log = logging.getLogger(__name__)

F32 = npt.NDArray[np.float32]


@dataclass
class ExtraSource:
    name: str
    f_s: torch.Tensor
    src: KpInfo
    x_s: torch.Tensor
    pitch: float
    yaw: float


def load_extra(net: Any, path: Path, models_dir: Path, canvas_height: int) -> ExtraSource | None:
    """An extra photo's face features, computed once. None (with a warning) if it has no face."""
    import cv2

    from engine.avatar.character import detect_faces, read_image
    from engine.avatar.liveportrait.crop import landmarks_px, source_crop

    try:
        img = read_image(path)
    except (OSError, ValueError) as e:
        log.warning("extra photo %s skipped: %s", path.name, e)
        return None
    faces = detect_faces(img, models_dir, max_faces=1)
    if not faces:
        log.warning("extra photo %s skipped: no face found", path.name)
        return None
    h, w = img.shape[:2]
    scale = canvas_height / h
    canvas = cv2.resize(img, (round(w * scale / 2) * 2, canvas_height),
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)  # fmt: skip
    pts = landmarks_px(faces[0].landmarks, canvas.shape[1], canvas_height)
    crop = source_crop(pts)
    crop512 = cv2.warpAffine(canvas, crop.m_o2c[:2], (512, 512), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
    small = cv2.resize(crop512, (256, 256), interpolation=cv2.INTER_AREA)
    x = net.to_input(torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    src = net.motion(x)
    p = src.to_params()
    return ExtraSource(path.stem, net.appearance(x), src, transform_keypoints(src),
                       float(p[0]), float(p[1]))  # fmt: skip


class Chooser:
    """Which photo to show, and how far it's faded in. Photo 0 is the main photo.

    ``update`` returns (index, weight): the extra photo being shown (0 = none) and its weight
    0..1. A different extra photo is faded in only after the current one has faded out.
    """

    def __init__(self, angles: list[tuple[float, float]], fade_s: float, margin_deg: float) -> None:
        self.angles = angles  # (pitch, yaw) per photo
        self.fade_ms = fade_s * 1000
        self.margin = margin_deg
        self.current = 0
        self.weight = 0.0
        self._t: float | None = None

    def cost(self, i: int, pitch: float, yaw: float) -> float:
        p, y = self.angles[i]
        return abs(y - yaw) + 0.5 * abs(p - pitch)

    def update(self, pitch: float, yaw: float, t_ms: float) -> tuple[int, float]:
        dt = 0.0 if self._t is None else max(0.0, t_ms - self._t)
        self._t = t_ms
        step = 1.0 if self.fade_ms <= 0 else dt / self.fade_ms
        active = self.current if self.weight > 0 else 0
        best = min(range(len(self.angles)), key=lambda i: self.cost(i, pitch, yaw))
        target = (
            best
            if self.cost(best, pitch, yaw) + self.margin < self.cost(active, pitch, yaw)
            else active
        )
        if target != 0 and (self.weight == 0 or target == self.current):
            self.current = target
            self.weight = min(1.0, self.weight + step)
        else:
            self.weight = max(0.0, self.weight - step)
        return (self.current if self.weight > 0 else 0), self.weight

    def reset(self) -> None:
        self.current, self.weight, self._t = 0, 0.0, None


class FaceBlender:
    """Lines the extra photo's face up with the main face and blends in just the face."""

    def __init__(self, models_dir: Path) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        from engine.models import ensure_model

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(ensure_model("face_landmarker", models_dir))
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def _points(self, rgb256: npt.NDArray[np.uint8]) -> F32 | None:
        import mediapipe as mp

        res = self._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb256))
        if not res.face_landmarks:
            return None
        return np.array([(p.x * 512, p.y * 512) for p in res.face_landmarks[0]], np.float32)

    def blend(self, main: torch.Tensor, extra: torch.Tensor, weight: float) -> torch.Tensor:
        """Both 1x3x512x512 RGB in [0, 1]; returns the main face with the extra face blended in."""
        import cv2

        a = _to_u8(main)
        b = _to_u8(extra)
        pa = self._points(
            np.ascontiguousarray(cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA))
        )
        pb = self._points(
            np.ascontiguousarray(cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA))
        )
        if pa is None or pb is None:
            return main
        m, _ = cv2.estimateAffinePartial2D(pb, pa)
        if m is None:
            return main
        b = cv2.warpAffine(
            b, m, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        mask = face_mask(pa, 512)
        w = (mask * weight)[..., None]
        out = a.astype(np.float32) * (1 - w) + b.astype(np.float32) * w
        t = torch.from_numpy(out / 255).to(main.device, main.dtype).permute(2, 0, 1)[None]
        return t.contiguous()

    def close(self) -> None:
        self._lm.close()


def face_mask(pts: F32, size: int) -> F32:
    """Feathered mask of the face (convex hull of the landmarks, forehead to chin), 0..1."""
    import cv2

    mask = np.zeros((size, size), np.float32)
    hull = cv2.convexHull(pts.astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1.0)
    width = float(pts[:, 0].max() - pts[:, 0].min())
    k = max(3, int(width * 0.12) | 1)
    e = max(1, k // 2) | 1
    mask = cv2.erode(mask, np.ones((e, e), np.uint8))
    return np.asarray(cv2.GaussianBlur(mask, (k, k), 0), np.float32)


def _to_u8(face: torch.Tensor) -> npt.NDArray[np.uint8]:
    img = (face[0].detach().float().clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0)
    return np.ascontiguousarray(img.cpu().numpy())


class ExtraPhotos:
    """The extra photos of one character, used by the LivePortrait renderer."""

    def __init__(self, net: Any, main_src: KpInfo, sources: list[ExtraSource], models_dir: Path,
                 fade_s: float, margin_deg: float) -> None:  # fmt: skip
        self.net = net
        self.sources = sources
        self.main_p = main_src.to_params()
        angles = [(float(self.main_p[0]), float(self.main_p[1]))]
        angles += [(sc.pitch, sc.yaw) for sc in sources]
        self.chooser = Chooser(angles, fade_s, margin_deg)
        self.blender = FaceBlender(models_dir)
        self.shown: str | None = None
        for sc in sources:
            log.info("extra photo %s: pitch %+.0f yaw %+.0f", sc.name, sc.pitch, sc.yaw)

    def apply(
        self,
        face: torch.Tensor,
        drv: KpInfo,
        drv0: KpInfo,
        *,
        t_ms: float,
        pose_strength: float,
        stitching: bool,
        lip: torch.Tensor | None = None,
        eye: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The main animated face with the right extra photo faded in (or unchanged)."""
        dp, d0 = drv.to_params(), drv0.to_params()
        pitch = float(self.main_p[0] + (dp[0] - d0[0]) * pose_strength)
        yaw = float(self.main_p[1] + (dp[1] - d0[1]) * pose_strength)
        i, w = self.chooser.update(pitch, yaw, t_ms)
        name = self.sources[i - 1].name if i else None
        if name != self.shown:
            log.info("extra photo: %s", name or "main photo only")
            self.shown = name
        if i == 0 or w <= 0:
            return face
        sc = self.sources[i - 1]
        sp = sc.src.to_params()
        mixed = sc.src.with_params(np.concatenate([self.main_p[:7], sp[7:]]).astype(np.float32))
        x_d = relative_keypoints(mixed, drv, drv0, pose_strength=pose_strength)
        if lip is not None:  # before stitching, like the main face
            x_d = x_d + lip
        if stitching:
            x_d = self.net.stitch(sc.x_s, x_d)
        if eye is not None:
            x_d = x_d + eye
        main = face.clone()  # the next network call may reuse the main face's buffer
        extra = self.net.warp_decode(sc.f_s, sc.x_s, x_d)
        return self.blender.blend(main, extra, w)

    def reset(self) -> None:
        self.chooser.reset()

    def close(self) -> None:
        self.blender.close()
