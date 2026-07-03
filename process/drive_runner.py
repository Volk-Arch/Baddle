"""In-process drive loop — the world (process/drive_world) and the substrate in ONE process:
step → render → feed_video_frame → motor command → step. The browser's stream loop is replaced by a
plain thread, so the transport/queueing wrapper (~390ms of every 503ms live frame, audit 2026-07-02)
disappears and the loop runs at the perception math's honest rate.

Two modes:
  realtime=True  — pace to the sim tick (sleep the remainder): the substrate drives at the DESIGN
                   cadence (~5.5Гц of wall time) and the browser can watch via /api/sim/drive/state.
  realtime=False — fast-forward: no sleep, sim time outruns wall time (~1.5-2×) — the прожитый-опыт
                   harness (long runs fill action_log with lived corners/crashes for the forward brake).

dt honesty: the world advances a FIXED frame_dt of sim time per frame and the same frame_dt is passed
to feed_video_frame — rel=1, all rate features at design calibration, runs deterministic (seedable).
"""
from __future__ import annotations

import threading
import time


class DriveRun:
    """One driving session: a daemon thread over (world, runtime). Start once; poll state(); stop()."""

    def __init__(self, rt, world, frame_dt: float = 0.18, realtime: bool = True,
                 duration_s: "float | None" = None,
                 thin_dt: "float | None" = 0.06, eyes: bool = False):
        # Depth source. Default: the world's own geometry rides every render for free (ground-truth
        # sandbox channel). eyes=True — «глубина с двух глаз»: render the RIGHT eye too and let
        # block-matching (_disparity) earn the depth from the textured pair, exactly the real
        # stereo-camera chain (thick-tick cadence, held between — the sensor-honest mode; Igor).
        self.eyes = bool(eyes)
        self.rt = rt
        self.world = world
        self.frame_dt = float(frame_dt)
        # FAST-THIN cadence (мозжечок): the loop ticks every thin_dt (gaze+looming+motor only, ~20-35ms)
        # and runs the FULL perception every k-th tick so the thick cadence stays exactly frame_dt.
        # None/0 → single-cadence (every tick thick), the pre-split behaviour.
        self.thin_dt = float(thin_dt) if thin_dt else None
        self.thick_every = max(1, round(self.frame_dt / self.thin_dt)) if self.thin_dt else 1
        self.realtime = bool(realtime)
        self.duration_s = float(duration_s) if duration_s else None
        self.stop_event = threading.Event()
        self.thread: "threading.Thread | None" = None
        # live readout for /api/sim/drive/state
        self.frames = 0
        self.sim_time = 0.0
        self.proc_ema: "float | None" = None       # smoothed per-tick processing cost (s), all ticks
        self.proc_thick_ema: "float | None" = None  # smoothed per-THICK-tick cost (s)
        self.last_frame = None                    # latest POV (np.uint8 HxWx3) — PNG-encoded on request
        self._last_jpeg: "bytes | None" = None     # POV pre-encoded in the loop (see _loop) for the frame.jpg route
        self._jpeg_wanted = 0.0                    # wall-ts the route last asked for a frame (gate the encode)
        self.motor = {"steer": 0.0, "throttle": 0.0}
        self.error: "str | None" = None

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-drive", daemon=True)
        self.thread.start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    # ── the loop ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        steer, throttle = 0.0, 0.0
        step_dt = self.thin_dt or self.frame_dt
        i = 0
        try:
            while not self.stop_event.is_set():
                if self.duration_s is not None and self.sim_time >= self.duration_s:
                    break
                thick = (i % self.thick_every == 0)
                t0 = time.perf_counter()
                self.world.step(step_dt, steer=steer, throttle=throttle, driven=True)
                # eyes mode: right eye first, so frame_hi/self.depth end up as the LEFT eye's after
                # the second render; depth is then EARNED by _disparity on the thick tick (held
                # between — the real camera's cadence). Default: ground-truth depth EVERY tick (thin
                # included) — it rides the render for free, and the collision reflex is a thin-tick
                # citizen: it must see CURRENT depth while an obstacle closes.
                right = self.world.render(eye_shift=9.0) if (self.eyes and thick) else None
                frame = self.world.render()
                crashed, crash_speed, crash_kinds = self.world.take_hits()
                trace = self.rt.feed_video_frame(
                    frame, frame_right=right, depth=(None if self.eyes else self.world.depth),
                    semantic=self.world.semantic,     # the sandbox teacher layer (real camera: None)
                    nav=self.world.nav_hint(),        # знаки/навигатор — дорога за пределами взгляда
                    crashed=crashed, crash_speed=crash_speed,
                    crash_kinds=crash_kinds, skip_recall=True, dt=step_dt, thin=not thick)
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0))
                throttle = float(m.get("throttle", 0.0))
                self.motor = {"steer": steer, "throttle": throttle}
                # the viewer streams the CRISP render (render_scale×) — the substrate's retina frame
                # stays the small one; fovea coords are normalised, so the ring lands right anyway
                self.last_frame = self.world.frame_hi if self.world.frame_hi is not None else frame
                # Pre-encode the POV JPEG in the loop (ready bytes for the frame.jpg route, no PIL in the
                # request path). THROTTLED to ~every 3rd tick on a THIN tick (i%3==1, avoiding the heavy
                # thick tick) — encoding EVERY tick (16/s) starved the drive itself down to ~3Hz (Igor spotted
                # the sag). ~5-6 encodes/s is smooth enough and leaves the drive at its full rate. Only while
                # watched (route stamps _jpeg_wanted).
                if (i % 3) == 1 and (time.time() - self._jpeg_wanted) < 2.0:
                    self._last_jpeg = self.jpeg_frame()
                self.frames += 1
                self.sim_time += step_dt
                proc = time.perf_counter() - t0
                self.proc_ema = proc if self.proc_ema is None else self.proc_ema * 0.9 + proc * 0.1
                if thick:
                    self.proc_thick_ema = (proc if self.proc_thick_ema is None
                                           else self.proc_thick_ema * 0.8 + proc * 0.2)
                if self.realtime:
                    time.sleep(max(0.0, step_dt - proc))
                i += 1
        except Exception as e:                     # surface in /state — a dead loop must be visible
            self.error = f"{type(e).__name__}: {e}"

    # ── readout ──────────────────────────────────────────────────────────────
    def state(self, with_pov: bool = True) -> dict:
        proc = self.proc_ema or 0.0
        step_dt = self.thin_dt or self.frame_dt
        wall_hz = (1.0 / max(proc, step_dt) if self.realtime else (1.0 / proc if proc else 0.0))
        out = {
            "running": self.running, "error": self.error,
            "frames": self.frames, "sim_time": round(self.sim_time, 1),
            "proc_ms": round(proc * 1000, 1), "wall_hz": round(wall_hz, 2),
            "thin_dt": self.thin_dt, "thick_every": self.thick_every,
            "proc_thick_ms": round((self.proc_thick_ema or 0.0) * 1000, 1),
            "realtime": self.realtime, "eyes": self.eyes,
            "motor": {"steer": round(self.motor["steer"], 3), "throttle": round(self.motor["throttle"], 3)},
            "telemetry": self.world.telemetry(),
        }
        vs = getattr(self.rt, "_video_stream", None)
        fov = getattr(vs, "_last_fovea", None) if vs is not None else None
        if fov:
            out["fovea"] = fov
        if with_pov and self.last_frame is not None:
            try:
                import base64 as _b64
                import io as _io
                from PIL import Image as _PImg
                buf = _io.BytesIO()
                _PImg.fromarray(self.last_frame).save(buf, "PNG")
                out["pov"] = "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode()
            except Exception:
                pass
        return out

    def jpeg_frame(self, scale: int = 1, quality: int = 72) -> "bytes | None":
        """The latest POV as JPEG (fovea + the affordance-field WAVES drawn on a display copy —
        «нарисовать волны на том, что видит»: isochrone fronts of the held field, the down-gradient
        trajectory NOW, and each mover's raced FUTURE ghost). NATIVE size by default; display-side
        only — the substrate never sees the overlay."""
        frame = self.last_frame
        if frame is None:
            return None
        try:
            import io as _io
            import numpy as _np
            from PIL import Image as _PImg, ImageDraw as _ImageDraw
            vs = getattr(self.rt, "_video_stream", None)
            fld = getattr(vs, "_last_field", None) if vs is not None else None
            arr = frame
            S = max(1, arr.shape[0] // self.world.h)       # display px per retina px
            if fld is not None and getattr(fld, "phi", None) is not None:
                arr = arr.astype(_np.int16).copy()
                phi = fld.phi
                p = _np.where(phi >= 1e6, _np.nan, phi)
                mx = _np.nanmax(p)
                if mx and mx > 0:
                    # isochrones — the wavefronts, spaced by an eighth of the field's own span
                    step = mx / 8.0
                    lines = (_np.mod(p, step) < step * 0.12) & ~_np.isnan(p)
                    ly, lx = _np.where(lines)
                    ry = (ly + fld.y0)                     # retina rows
                    for sy in range(S):
                        for sx in range(S):
                            arr[ry * S + sy, lx * S + sx, 1] = _np.minimum(
                                255, arr[ry * S + sy, lx * S + sx, 1] + 46)
                    # blocked medium (unreached cells) — a faint red veil: «волна сюда не доходит»
                    dy2, dx2 = _np.where(_np.isnan(p))
                    ry2 = (dy2 + fld.y0)
                    for sy in range(S):
                        for sx in range(S):
                            arr[ry2 * S + sy, dx2 * S + sx, 0] = _np.minimum(
                                255, arr[ry2 * S + sy, dx2 * S + sx, 0] + 40)
                arr = _np.clip(arr, 0, 255).astype(_np.uint8)
            img = _PImg.fromarray(arr)
            if scale > 1:
                img = img.resize((img.width * scale, img.height * scale), _PImg.BILINEAR)
            d = _ImageDraw.Draw(img)
            if fld is not None and getattr(fld, "phi", None) is not None:
                # trajectory NOW — the wave's own down-gradient path from the car
                tr = fld.trajectory()
                if len(tr) > 2:
                    pts = [(x * S * scale, y * S * scale) for (y, x) in tr[::4]]
                    d.line(pts, fill=(120, 235, 160), width=max(2, S * scale // 2))
                # each mover's raced FUTURE — ghost ring at «где он будет, когда я туда доеду»
                for (cy, cx, rad, vy, vx) in getattr(fld, "movers", []):
                    tloc = float(_np.clip(fld.phi[int(min(max(cy, 0), fld.phi.shape[0] - 1)),
                                                  int(min(max(cx, 0), fld.phi.shape[1] - 1))], 0, 6.0))
                    gy = (cy + vy * tloc + fld.y0) * S * scale
                    gx = (cx + vx * tloc) * S * scale
                    rr = (rad + 8.0 * tloc) * S * scale
                    d.ellipse([gx - rr, gy - rr, gx + rr, gy + rr], outline=(255, 180, 80), width=2)
            fov = getattr(vs, "_last_fovea", None) if vs is not None else None
            if fov:                                        # the round high-acuity focus, baked into the frame
                cx, cy = float(fov["cx"]) * img.width, float(fov["cy"]) * img.height
                r = float(fov["r"]) * min(img.width, img.height)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 224, 138), width=2)
            buf = _io.BytesIO()
            img.save(buf, "JPEG", quality=quality)
            return buf.getvalue()
        except Exception:
            return None
