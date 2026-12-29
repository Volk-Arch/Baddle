"""Live source runner base + stereo webcam runner (Baddle-Zero, no CARLA)."""
from __future__ import annotations

import io
import math
import threading
import time

from PIL import Image, ImageDraw

from house.swallow import swallowed


def _draw_pov(frame, fovea: tuple[float, float, float]) -> bytes:
    im = Image.fromarray(frame)
    cx, cy, r = fovea
    if r > 0.0:
        w, h = im.size
        px, py, pr = cx * w, cy * h, r * min(w, h)
        draw = ImageDraw.Draw(im)
        draw.ellipse((px - pr, py - pr, px + pr, py + pr), outline=(255, 220, 90), width=2)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=84)
    return buf.getvalue()


def fovea_on_frame(rt, shape) -> dict:
    from vision.eye import default_eye
    from vision.optics import eye_cams, gaze_frac, optics_of

    g = rt.vision.eye
    if g is None:
        return {}
    optics = optics_of(rt.law)
    left = eye_cams(optics["toe_deg"])[0]
    e = float(default_eye().thf)
    u, v = gaze_frac(([g[0], g[0] + e], [g[1], g[1]]), shape[:2], optics["fov_deg"], left)
    h, w = int(shape[0]), int(shape[1])
    rad = math.hypot((u[1] - u[0]) * w, (v[1] - v[0]) * h)
    return {"cx": round(float(u[0]), 3), "cy": round(float(v[0]), 3), "r": round(rad / min(h, w), 3)}


def _pov_jpeg(rt, frame) -> bytes | None:
    if frame is None:
        return None
    try:
        fov = fovea_on_frame(rt, frame.shape)
        f = (float(fov["cx"]), float(fov["cy"]), float(fov["r"])) if fov else (0.0, 0.0, 0.0)
        return _draw_pov(frame, f)
    except Exception:
        return None


class _RunBase:
    ring = None

    def _init_readout(self, rt) -> None:
        self.rt = rt
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.frames = 0
        self.sim_time = 0.0
        self.last_frame = None
        self._jpeg: tuple = (-1, None)
        self.paired: bool | None = None
        self.error: str | None = None
        self.error_tb: str | None = None
        self.rewind = None

    def is_alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def jpeg_frame(self) -> bytes | None:
        n = self.frames
        frame = self.last_frame
        if self._jpeg[0] != n:
            self._jpeg = (n, _pov_jpeg(self.rt, frame))
        return self._jpeg[1]

    def _tick_done(self, frame, sim_dt: float) -> None:
        self.last_frame = frame
        self.frames += 1
        self.sim_time += float(sim_dt)

    def _fail(self, e: BaseException, where: str = "") -> None:
        if self.error is not None:
            return
        import traceback

        self.error = f"{where}{type(e).__name__}: {e}"
        self.error_tb = traceback.format_exc()

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, name=f"baddle-{type(self).__name__.lower()}", daemon=True)
        self.rt.drive_run = self
        self.thread.start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=join_timeout)

    def state(self) -> dict:
        return {"running": self.is_alive(), "error": self.error, "error_tb": self.error_tb, "paired": self.paired}


class StereoCamRun(_RunBase):
    """Physical side-by-side stereo webcam -> Runtime.see."""

    def __init__(self, rt, index=None):
        from world.stereo_camera import StereoCamera

        self._init_readout(rt)
        self.cam = StereoCamera(index=index)
        self.law = {"fov_deg": 90.0, "toe": 0.0, "baseline": 0.068}

    def _loop(self):
        last = time.monotonic()
        try:
            with self.cam:
                while not self.stop_event.is_set():
                    left, right = self.cam.read()
                    now = time.monotonic()
                    dt = max(0.01, min(0.5, now - last))
                    last = now
                    res = self.rt.see(left, right, self.law, dt)
                    self.paired = bool(res["paired"])
                    self._tick_done(left, dt)
        except Exception as exc:
            swallowed()
            self._fail(exc, "StereoCamera: ")
