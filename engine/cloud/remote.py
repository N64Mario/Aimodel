"""Cloud stand-ins for the local renderer and voice changer (used by the app's engines).

``RemoteRenderer`` and ``RemoteVoice`` have the same interfaces as the local ones, so the
pipelines, devices, preview, virtual camera and VB-Cable output all stay exactly the same.
"""

from __future__ import annotations

import collections
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from common.timing import LatencyStats, now_ms
from engine.cloud import protocol as p
from engine.cloud.link import CloudLink
from engine.io.frames import Frame, Image
from engine.tracking.types import TrackingResult

log = logging.getLogger(__name__)

F32 = npt.NDArray[np.float32]
SEND_LONG_SIDE = 512
SEND_QUALITY = 75
"""Camera pictures go up at most 512 px (the pod only tracks the face in them): ~15 kB, not
~30 kB; an 11.6 Mbit/s upload (owner, 2026-12-12) otherwise queues them and adds delay."""
PC_ONLY = [("audio", "sync_to_video")]
"""Settings added after a worker image that the pod never needs (sent without them)."""
CLOUD_MAX_HEIGHT = 720
"""Pictures come back from the cloud at most this high (about 60 kB each, not 108 kB)."""
"""Camera frames go up at most this big: enough for tracking, light on the upload."""


def placeholder(width: int, height: int, text: str) -> Image:
    """Dark frame with a short message (shown until the first cloud frame arrives)."""
    import cv2

    img = np.full((height, width, 3), 24, np.uint8)
    scale = max(height / 900, 0.5)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, ((width - tw) // 2, (height + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (200, 200, 200), 2, cv2.LINE_AA)  # fmt: skip
    return img


class NullTracker:
    """Cloud mode tracks on the pod; locally there is nothing to do."""

    def __init__(self, *_: Any) -> None:
        pass

    def process(self, frame: Frame) -> TrackingResult:
        h, w = frame.image.shape[:2]
        return TrackingResult(t_ms=frame.t_capture_ms, frame_index=frame.index, width=w, height=h)

    def close(self) -> None:
        pass


class RemoteRenderer:
    """Sends each camera frame to the worker and shows the newest character frame back."""

    needs: frozenset[str] = frozenset()  # no local tracking

    def __init__(
        self,
        url: str,
        token: str,
        settings: dict[str, Any],
        out_size: tuple[int, int],
        *,
        jpeg_quality: int = 80,
        smooth: bool = True,
        link: CloudLink | None = None,
        files: dict[str, Path] | None = None,
        direct: str | None = None,
        cert: str | None = None,
    ) -> None:
        self.out_size = out_size
        self.quality = jpeg_quality
        self._lock = threading.Lock()
        self._latest: bytes | None = None
        self._pending: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=32)
        """Pictures back from the cloud, waiting for their moment (filmed time + steady delay)."""
        self.smooth = smooth
        self._recent: collections.deque[float] = collections.deque(maxlen=90)  # ~3 s of trips
        self._play_ms = 0.0
        self._latest_img: Image | None = None
        self._waiting = placeholder(*out_size, "Connecting to the cloud GPU...")
        self.rtt = LatencyStats(512)
        self.frames_back = 0
        self._logged_at = 0.0
        fps = float((settings.get("video") or {}).get("fps") or 30)
        self.link = link or CloudLink(url, token, "video", settings, on_media=self._on_media,
                                      files=files, target_fps=fps, direct=direct,
                                      cert=cert)  # fmt: skip
        if link is None:
            self.link.start()

    def _on_media(self, kind: int, seq: int, t_ms: float, payload: memoryview) -> None:
        if kind != p.VIDEO:
            return
        trip = now_ms() - t_ms
        self.rtt.add(trip)
        with self._lock:
            self._recent.append(trip)
            if self.smooth:
                self._pending.append((t_ms, bytes(payload)))
            else:
                self._latest = bytes(payload)  # decoded on the engine thread, only if used
            self.frames_back += 1

    def render(self, frame: Frame, track: TrackingResult, hud: list[str] | None = None) -> Image:
        if self.link.ready:
            small = p.fit_long_side(frame.image, SEND_LONG_SIDE)
            self.link.send_video(
                frame.index, frame.t_capture_ms, p.encode_jpeg(small, SEND_QUALITY)
            )
            now = now_ms()
            if now - self._logged_at > 10_000 and len(self.rtt):
                self._logged_at = now
                s = self.rtt.summary()
                log.info("cloud video: round trip p50 %.0f / p95 %.0f ms, %d in flight max, "
                         "%s", s.p50, s.p95, self.link.window(), self.link.route)  # fmt: skip
        with self._lock:
            if self.smooth:
                self._latest = self._due(now_ms()) or self._latest
            data, self._latest = self._latest, None
        if data is not None:
            try:
                img = p.decode_jpeg(data)
                w, h = self.out_size
                if img.shape[1] != w or img.shape[0] != h:  # the cloud sends it smaller
                    from engine.output.video import letterbox

                    img = letterbox(img, w, h)  # keep the shape: never stretch the character
                self._latest_img = img
            except ValueError:
                log.warning("bad frame from the cloud worker")
        if self._latest_img is not None:
            return self._latest_img
        state = self.link.state
        if state == "failed":
            text = f"Cloud GPU refused: {self.link.error}"
        elif state == "reconnecting":
            text = "Reconnecting to the cloud GPU..."
        elif state == "ready":
            text = "Waiting for the first picture..."
        else:
            text = "Starting the character on the cloud GPU..."
        if text != getattr(self, "_text", None):
            self._text = text
            self._waiting = placeholder(*self.out_size, text)
        return self._waiting

    def playout_ms(self) -> float:
        """The steady delay pictures are shown at (0 until there are enough trips to judge)."""
        return self._play_ms

    def _update_playout(self) -> None:
        # most recent trips fit in it (75th percentile): late pictures rarely cause a jump and
        # none waits much longer than needed; it glides, so a change never jerks the motion
        if len(self._recent) < 15:
            return
        want = min(float(np.percentile(self._recent, 75)), 1500.0)
        self._play_ms = (
            want if self._play_ms == 0.0 else self._play_ms + 0.05 * (want - self._play_ms)
        )

    def _due(self, now: float) -> bytes | None:
        """The newest picture whose moment has come (called with the lock held)."""
        self._update_playout()
        delay = self._play_ms
        due = None
        while self._pending and self._pending[0][0] + delay <= now:
            due = self._pending.popleft()[1]
        if due is None and self._pending and delay == 0.0:
            due = self._pending.pop()[1]
            self._pending.clear()
        return due

    def recalibrate(self) -> None:
        self.link.send_control(p.RECALIBRATE)

    def latency_ms(self) -> tuple[float, float]:
        """Camera-to-screen delay through the cloud (p50, p95): the steady playback delay when
        smoothing is on (the voice is held back to match it)."""
        s = self.rtt.summary()
        return max(s.p50, self.playout_ms()), s.p95

    def close(self) -> None:
        self.link.close()


class RemoteVoice:
    """Chain processor: sends each block up, plays the converted voice that comes back.

    A small jitter buffer evens out the network: it waits for ``prefill`` blocks before
    playing, plays silence (and refills) if it runs dry, and drops the oldest audio if it grows
    past ``max_blocks`` so the delay can't creep up.
    """

    def __init__(
        self,
        url: str,
        token: str,
        settings: dict[str, Any],
        *,
        prefill: int = 4,
        max_blocks: int = 15,
        link: CloudLink | None = None,
        files: dict[str, Path] | None = None,
        direct: str | None = None,
        cert: str | None = None,
    ) -> None:
        self.prefill, self.max_blocks = prefill, max_blocks
        self._lock = threading.Lock()
        self._buf: collections.deque[F32] = collections.deque()
        self._playing = False
        self._seq = 0
        self.rtt = LatencyStats(512)
        self.underruns = 0
        self.dropped = 0
        self.link = link or CloudLink(url, token, "audio", settings, on_media=self._on_media,
                                      files=files, direct=direct, cert=cert)  # fmt: skip
        if link is None:
            self.link.start()

    def _on_media(self, kind: int, seq: int, t_ms: float, payload: memoryview) -> None:
        if kind != p.AUDIO:
            return
        self.rtt.add(now_ms() - t_ms)
        block = p.pcm16_decode(payload)
        with self._lock:
            self._buf.append(block)
            while len(self._buf) > self.max_blocks:
                self._buf.popleft()
                self.dropped += 1

    def process(self, x: F32) -> F32:
        self._seq += 1
        self.link.send_audio(self._seq, now_ms(), p.pcm16_encode(x))
        with self._lock:
            if not self._playing and len(self._buf) >= self.prefill:
                self._playing = True
            if self._playing and self._buf:
                out = self._buf.popleft()
            else:
                if self._playing:
                    self.underruns += 1
                    self._playing = False
                out = None
        if out is None or len(out) != len(x):
            return np.zeros_like(x) if out is None else _fit(out, len(x))
        return out

    def update(self, **fields: Any) -> None:
        self.link.send_control(p.UPDATE, **fields)

    def close(self) -> None:
        self.link.close()


def _fit(x: F32, n: int) -> F32:
    if len(x) >= n:
        return x[:n]
    out = np.zeros(n, np.float32)
    out[: len(x)] = x
    return out


def cloud_files(s: Any, role: str) -> dict[str, Path]:
    """The user's files the pod needs for this engine (uploaded once, kept by checksum)."""
    from engine.voice.setup import resolve_voice_file, uses_voice_model, voice_index_for

    files: dict[str, Path] = {}
    if role == "video":
        if s.avatar.character_image is not None:
            files["character"] = Path(s.avatar.character_image)
        for i, extra in enumerate(s.avatar.extra_images):  # Pro: extra photos (multi_photo.py)
            files[f"extra_{i}"] = Path(extra)
        if s.output.background_path is not None:
            files["background"] = Path(s.output.background_path)
    elif uses_voice_model(s.audio):
        model = resolve_voice_file(s.audio.voice_model, s.paths.voices)
        files["voice"] = model
        index = voice_index_for(s.audio, model, s.paths.voices)
        if index is not None and index.exists():
            files["voice_index"] = index
        meta = model.with_suffix(".json")
        if meta.exists():
            files["voice_meta"] = meta
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"file not found: {missing[0]}")
    return files


def cloud_settings(s: Any) -> dict[str, Any]:
    """Settings sent to the worker (no local paths matter there; files are uploaded)."""
    data: dict[str, Any] = s.model_dump(mode="json")
    data.pop("data_dir", None)
    data.pop("paths", None)
    # PC-only settings: the pod doesn't use them, and older pods refuse fields they don't know
    for section, key in PC_ONLY:
        (data.get(section) or {}).pop(key, None)
    video = data.get("video") or {}
    w, h = int(video.get("output_width") or 0), int(video.get("output_height") or 0)
    if h > CLOUD_MAX_HEIGHT and w > 0:
        # The character is drawn ~768 high; a full-HD picture back over a long route (Uganda to
        # Romania, 2026-12-12) was ~27 Mbit/s and added lag. The PC enlarges it again.
        video["output_width"] = round(w * CLOUD_MAX_HEIGHT / h / 2) * 2
        video["output_height"] = CLOUD_MAX_HEIGHT
    return data
