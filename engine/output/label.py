"""Small "AI-generated" tag on the outgoing video (platform disclosure rules).

TikTok, YouTube and Meta ask creators to label realistic AI-generated people. The tag is drawn
on the virtual-camera output only, in a corner where it rarely covers the face: a dark rounded
pill with white text, sized to the frame (text about 2.6 % of the shorter side).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from engine.io.frames import Image

F32 = npt.NDArray[np.float32]
TEXT = "AI-generated"


class AiLabel:
    """``apply(img)`` returns a copy of ``img`` with the tag (the input is never changed)."""

    def __init__(self, text: str = TEXT, corner: str = "bottom-right") -> None:
        self.text, self.corner = text, corner
        self._cache: dict[tuple[int, int], tuple[int, int, F32, F32]] = {}

    def _patch(self, w: int, h: int) -> tuple[int, int, F32, F32]:
        """(x, y, colour, alpha) of the tag for a w x h frame; built once per size."""
        import cv2

        got = self._cache.get((w, h))
        if got is not None:
            return got
        # sized from the short side, so portrait frames don't get a huge tag
        scale = max(min(w, h) * 0.026 / 22.0, 0.35)  # Hershey cap height ~22 px at scale 1
        thick = max(1, round(scale * 1.6))
        (tw, th), base = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad_x, pad_y = round(th * 0.7), round(th * 0.55)
        pw, ph = tw + 2 * pad_x, th + base + 2 * pad_y
        margin = round(min(w, h) * 0.025)
        x = w - pw - margin if self.corner.endswith("right") else margin
        y = h - ph - margin if self.corner.startswith("bottom") else margin
        # pill shape: rectangle with round ends
        alpha = np.zeros((ph, pw), np.uint8)
        r = ph // 2
        cv2.rectangle(alpha, (r, 0), (pw - r - 1, ph - 1), 255, -1)
        cv2.circle(alpha, (r, r), r, 255, -1, cv2.LINE_AA)
        cv2.circle(alpha, (pw - r - 1, r), r, 255, -1, cv2.LINE_AA)
        bg_alpha = alpha.astype(np.float32) / 255.0 * 0.55
        colour = np.zeros((ph, pw, 3), np.float32)
        text_mask = np.zeros((ph, pw), np.uint8)
        cv2.putText(text_mask, self.text, (pad_x, pad_y + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    255, thick, cv2.LINE_AA)  # fmt: skip
        t = text_mask.astype(np.float32) / 255.0
        a = np.clip(bg_alpha + t * (1.0 - bg_alpha), 0.0, 1.0)
        # premultiplied: white text over a black 55 % pill
        colour[:] = (t * 255.0)[:, :, None]
        out = (max(0, x), max(0, y), colour, a[:, :, None])
        self._cache[(w, h)] = out
        return out

    def apply(self, img: Image) -> Image:
        h, w = img.shape[:2]
        x, y, colour, a = self._patch(w, h)
        ph, pw = a.shape[:2]
        if x + pw > w or y + ph > h:
            return img  # frame too small for the tag
        out = img.copy()
        roi = out[y : y + ph, x : x + pw].astype(np.float32)
        out[y : y + ph, x : x + pw] = (roi * (1.0 - a) + colour).round().astype(np.uint8)
        return out
