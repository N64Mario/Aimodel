"""Video engine service: camera (or test video) -> tracking -> character -> outputs.

Runs inside the video engine process (``host.process_main``). Outputs: the preview (shared
memory, read by the GUI) and the virtual camera. Building the pipeline can take a while (models
load, the first start may download them), so it happens in a worker thread and the process keeps
answering commands; ``stop`` works at any point.
"""

from __future__ import annotations

import logging
import threading
import traceback
from typing import Any

from common.config import Settings
from common.timing import now_ms
from engine.io.frames import Image
from engine.service import protocol as p
from engine.service.host import Send, plain_error
from engine.service.shm import SharedFrame, SharedMouth

log = logging.getLogger(__name__)

SLOW_CHARACTER = (
    "No suitable NVIDIA graphics card found: the character runs on the processor and will be "
    "far too slow for live (seconds per picture). It needs an NVIDIA RTX card."
)
PREVIEW_MAX = 960
"""Longest side of the preview frames sent to the GUI (the shared buffer is this square)."""


def preview_size(out_w: int, out_h: int, longest: int = PREVIEW_MAX) -> tuple[int, int]:
    """Preview size with the output's aspect ratio, longest side ``longest`` (even numbers)."""
    scale = min(1.0, longest / max(out_w, out_h))
    return max(2, round(out_w * scale / 2) * 2), max(2, round(out_h * scale / 2) * 2)


class PreviewSink:
    """Pipeline sink that publishes frames to the GUI through shared memory."""

    def __init__(self, frame: SharedFrame, width: int, height: int) -> None:
        self.frame, self.width, self.height = frame, width, height

    def send(self, img: Image) -> None:
        self.frame.write(img)

    def close(self) -> None:
        pass


def friendly(e: BaseException, s: Settings) -> str:
    """Turn common start-up failures into words a user can act on."""
    text = plain_error(e)
    low = text.lower()
    if "cannot open camera" in low:
        name = s.video.camera_name or f"Camera {s.video.camera_index + 1}"
        return (f"{name} could not be opened. It may be in use by another app (Zoom, Teams, "
                "the Camera app), unplugged, or blocked: on a laptop check the camera switch or "
                "shutter, and Windows Settings → Privacy & security → Camera.")  # fmt: skip
    if "camera stopped delivering" in low:
        return "The camera stopped sending pictures (unplugged?)."
    if isinstance(e, FileNotFoundError):
        return f"File not found: {text}"
    if "no face" in low:
        return f"The character picture has a problem: {text}"
    return text


class VideoService:
    def __init__(self, send: Send, shm_names: dict[str, str], make_tracker: Any = None) -> None:
        self.send = send
        self.make_tracker = make_tracker
        """``(TrackingConfig, models_dir) -> tracker``; default MediaPipe (tests pass a fake)."""
        self.frame = SharedFrame.attach(shm_names["frame"], PREVIEW_MAX, PREVIEW_MAX)
        self.mouth = SharedMouth.attach(shm_names["mouth"]) if "mouth" in shm_names else None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._renderer: Any = None
        self._vcam: Any = None
        self.state: p.State = "stopped"

    # --- commands -------------------------------------------------------------------------

    def handle(self, msg: p.Msg) -> None:
        name = msg["cmd"]
        if name == p.START:
            self.stop()
            self.start(Settings(**msg["settings"]), msg.get("cloud"))
        elif name == p.STOP:
            self.stop()
        elif name == p.RECALIBRATE:
            if self._renderer is not None and hasattr(self._renderer, "recalibrate"):
                self._renderer.recalibrate()
        elif name == p.UPDATE:
            pass  # video changes restart the engine (the GUI sends start again)
        else:
            raise ValueError(f"unknown command {name!r}")

    def _set_state(self, st: p.State, detail: str = "") -> None:
        self.state = st
        self.send(p.state(st, detail))

    def start(self, s: Settings, cloud: dict[str, str] | None = None) -> None:
        self._stop = threading.Event()
        self._set_state("starting", "Loading…")
        self._thread = threading.Thread(target=self._run, args=(s, self._stop, cloud),
                                        name="video", daemon=True)  # fmt: skip
        self._thread.start()

    def stop(self) -> None:
        t = self._thread
        if t is None:
            return
        self._set_state("stopping")
        self._stop.set()
        t.join(timeout=15)
        if t.is_alive():
            log.warning("video thread did not stop within 15 s")
        self._thread = None

    def tick(self) -> None:
        pass  # stats come from the pipeline's on_stats callback

    def close(self) -> None:
        self.stop()
        self.frame.close()
        if self.mouth is not None:
            self.mouth.close()

    # --- worker thread --------------------------------------------------------------------

    def _run(self, s: Settings, stop: threading.Event, cloud: dict[str, str] | None = None) -> None:
        from engine.avatar.factory import make_renderer, renderer_device
        from engine.cloud.remote import NullTracker
        from engine.io.frames import open_source
        from engine.output.label import AiLabel
        from engine.output.video import open_virtual_camera
        from engine.pipeline import PipelineReport, VideoPipeline
        from engine.tracking.mediapipe_tracker import MediaPipeTracker

        closers: list[Any] = []
        failed = False
        try:
            out_w, out_h = s.video.output_width, s.video.output_height
            renderer: Any
            if cloud:
                from engine.cloud.remote import RemoteRenderer, cloud_files, cloud_settings

                self._set_state("starting", "Connecting to the cloud GPU…")
                files = cloud_files(s, "video")
                size = (out_w, out_h)
                renderer = RemoteRenderer(cloud["url"], cloud["token"], cloud_settings(s), size,
                                          files=files, direct=cloud.get("direct"),
                                          cert=cloud.get("cert"))  # fmt: skip
                closers.append(renderer)
            else:
                self._set_state("starting", "Loading the character…")
                renderer = make_renderer(s, mouth=self.mouth)
            if stop.is_set():
                return
            self._renderer = renderer
            needs = getattr(renderer, "needs", None)  # None = everything (debug overlay)
            if needs is not None:
                s.tracking.pose = s.tracking.pose and "pose" in needs
                s.tracking.hands = s.tracking.hands and "hands" in needs
            self._set_state("starting", "Starting tracking…")
            make_tracker = NullTracker if cloud else (self.make_tracker or MediaPipeTracker)
            tracker = make_tracker(s.tracking, s.paths.models)
            closers.append(tracker)
            if stop.is_set():
                return
            self._set_state("starting", "Opening the camera…")
            source = open_source(s.video)
            sinks: list[Any] = [PreviewSink(self.frame, *preview_size(out_w, out_h))]
            vcam_status = "off"
            if s.output.virtual_camera:
                cam, vcam_status = open_virtual_camera(
                    s.output.softcam_dll, s.data_dir, out_w, out_h, s.video.fps
                )
                if cam is not None:
                    sinks.append(cam)
                    closers.append(cam)
                    self._vcam = cam
                else:
                    self.send(p.evt(p.EVT_NOTICE, level="warning", message=vcam_status))
            device = "cloud" if cloud else renderer_device(renderer)
            if s.avatar.renderer == "liveportrait" and device == "cpu":
                self.send(p.evt(p.EVT_NOTICE, level="warning", message=SLOW_CHARACTER))
            pipeline = VideoPipeline(
                source, tracker, renderer, sinks, hud=False, overlap=s.video.overlap_stages,
                label=AiLabel().apply if s.output.ai_label else None,
            )  # fmt: skip

            def on_stats(r: PipelineReport) -> None:
                if self.state != "running":
                    self._set_state("running")
                render = r.stages_ms.get("render")
                cloud_ms = renderer.latency_ms()[0] if cloud else None
                self.send(
                    p.evt(
                        p.EVT_STATS,
                        fps=pipeline.fps.fps,
                        latency_p50=r.latency_ms.p50,
                        latency_p95=r.latency_ms.p95,
                        render_ms=render.p50 if render else 0.0,
                        face_pct=r.face_detected_pct,
                        frames=r.frames,
                        dropped=r.dropped_frames,
                        device=device,
                        vcam=vcam_status,
                        vcam_connected=bool(getattr(self._vcam, "connected", False)),
                        memory_mb=r.rss_peak_mb,
                        cloud_ms=cloud_ms,
                        cloud_link=renderer.link.state if cloud else None,
                        t=now_ms(),
                    )
                )

            self._set_state("running")
            pipeline.run(stop=stop, on_stats=on_stats, stats_every_s=1.0)
        except Exception as e:
            failed = True
            log.exception("video engine failed")
            self.send(p.evt(p.EVT_ERROR, message=friendly(e, s), detail=traceback.format_exc()))
            self._set_state("error", friendly(e, s))
        finally:
            self._renderer = None
            self._vcam = None
            for c in reversed(closers):
                try:
                    c.close()
                except Exception:
                    log.exception("closing %s failed", type(c).__name__)
            if not failed:
                self._set_state("stopped")
