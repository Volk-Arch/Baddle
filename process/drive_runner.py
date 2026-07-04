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
        self._last_jpeg: "bytes | None" = None     # POV pre-encoded by the SIDECAR for the frame.jpg route
        self._jpeg_wanted = 0.0                    # wall-ts the route last asked for a frame (gate the encode)
        self._frame_seq = 0                        # loop bumps it; the sidecar encodes only fresh frames
        self.motor = {"steer": 0.0, "throttle": 0.0}
        self.error: "str | None" = None

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-drive", daemon=True)
        self.thread.start()
        # POV encoder SIDECAR: the overlay+JPEG cost 10ms typ/44ms p95 — inline in the drive
        # loop it skipped beats whenever someone watched. It paces itself to ~5fps while the
        # route shows interest; the frame.jpg route still serves ready bytes.
        threading.Thread(target=self._encode_loop, name="baddle-drive-pov", daemon=True).start()

    def _encode_loop(self) -> None:
        last_seq = -1
        while not self.stop_event.is_set():
            if (time.time() - self._jpeg_wanted) < 2.0 and self._frame_seq != last_seq:
                last_seq = self._frame_seq
                try:
                    j = self.jpeg_frame()
                    if j:
                        self._last_jpeg = j
                except Exception:
                    pass
            time.sleep(0.18)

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
                # (An alternating render_scale «hi only for the sidecar's ticks» was probed OUT
                # here: the retina's DIET must be constant — flipping S=1/S=2 texture per tick
                # broke object continuity, every thick tick hatched a NEW belief and the settle
                # matrix grew until the loop froze seconds. The 17.5ms/tick hi paint stays: it is
                # the camera's honest area-mean optics, not a waste.)
                right = self.world.render(eye_shift=9.0) if (self.eyes and thick) else None
                frame = self.world.render()
                crashed, crash_speed, crash_kinds = self.world.take_hits()
                trace = self.rt.feed_video_frame(
                    frame, frame_right=right, depth=(None if self.eyes else self.world.depth),
                    semantic=self.world.semantic,     # the sandbox teacher layer (real camera: None)
                    nav=self.world.nav_hint(),        # знаки/навигатор — дорога за пределами взгляда
                    depth_law=self.world.depth_law(),  # sensor contract (nearness law + design pace)
                    crashed=crashed, crash_speed=crash_speed,
                    crash_kinds=crash_kinds, skip_recall=True, dt=step_dt, thin=not thick)
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0))
                throttle = float(m.get("throttle", 0.0))
                self.motor = {"steer": steer, "throttle": throttle}
                # the viewer streams the CRISP render (render_scale×) — the substrate's retina frame
                # stays the small one; fovea coords are normalised, so the ring lands right anyway
                self.last_frame = self.world.frame_hi if self.world.frame_hi is not None else frame
                # The POV JPEG is encoded by a SIDECAR thread (see _encode_loop), not here: the
                # inline pre-encode cost the DRIVE thread 10ms typ‑/44ms p95 per frame — regular
                # skipped beats on a 60ms tick budget whenever someone watched. The loop only
                # marks that a fresh frame exists; the sidecar paces itself to ~5fps while watched
                # (the frame.jpg route still serves ready bytes — no PIL in the request path).
                self._frame_seq += 1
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
                # the BEV field painted back onto the pixels that fed it (inverse projection)
                phi_px, okm = fld.phi_image()
                if phi_px is not None:
                    p = _np.where(okm & (phi_px < 1e6), phi_px, _np.nan)
                    mx = _np.nanmax(p)
                    if mx and mx > 0:
                        # isochrones — the wavefronts, spaced by an eighth of the field's own span
                        step = mx / 8.0
                        lines = (_np.mod(p, step) < step * 0.12) & ~_np.isnan(p)
                        ly, lx = _np.where(lines)
                        ry = (ly + fld.y0)                 # retina rows
                        for sy in range(S):
                            for sx in range(S):
                                arr[ry * S + sy, lx * S + sx, 1] = _np.minimum(
                                    255, arr[ry * S + sy, lx * S + sx, 1] + 46)
                        # blocked medium (unreached cells) — a faint red veil: «волна сюда не доходит»
                        dy2, dx2 = _np.where(okm & (phi_px >= 1e6))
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
                # trajectory NOW — the wave's own down-gradient path, reprojected onto the POV
                tr = fld.to_image(fld.trajectory())
                if len(tr) > 2:
                    pts = [(x * S * scale, y * S * scale) for (y, x) in tr[::2]]
                    d.line(pts, fill=(120, 235, 160), width=max(2, S * scale // 2))
                # each mover's raced FUTURE — ghost ring at «где он будет, когда я туда доеду»
                for (gy, gx, rr) in fld.mover_ghosts():
                    gy *= S * scale; gx *= S * scale; rr *= S * scale
                    d.ellipse([gx - rr, gy - rr, gx + rr, gy + rr], outline=(255, 180, 80), width=2)
                # ── BEV inset — the space×time×decisions model itself, top-right, z up: cells
                # (free road / verge / occupied / fog-unknown), the descent NOW, each mover's raced
                # future, and the counterfactual lane ghosts («если перестроюсь — модель такая»).
                try:
                    from process.affordance_field import NZ as _NZ, NX as _NX, Z_MAX as _ZM, X_MAX as _XM
                    st_g, road_g = fld.state, getattr(fld, "road", None)
                    if st_g is not None:
                        cs = 2 * max(1, scale)
                        bx0, by0 = img.width - _NX * cs - 10, 10
                        cell = _np.zeros((_NZ, _NX, 3), _np.uint8); cell[:] = (44, 44, 56)
                        cell[st_g == 1] = (38, 52, 42)
                        if road_g is not None:
                            cell[(st_g == 1) & road_g] = (32, 74, 46)
                        cell[st_g == 2] = (186, 58, 48)
                        inset = _PImg.fromarray(cell[::-1], "RGB").resize((_NX * cs, _NZ * cs),
                                                                          _PImg.NEAREST)
                        d.rectangle([bx0 - 2, by0 - 2, bx0 + _NX * cs + 1, by0 + _NZ * cs + 1],
                                    outline=(90, 100, 112))
                        img.paste(inset, (bx0, by0))

                        def _bp(zb, xb):
                            return (bx0 + (xb + 0.5) * cs, by0 + (_NZ - 1 - zb + 0.5) * cs)
                        for off, pth in fld.lane_paths():          # decision ghosts, dim
                            if len(pth) > 2:
                                d.line([_bp(z, x) for z, x in pth], fill=(140, 144, 156), width=1)
                        trb = fld.trajectory()
                        if len(trb) > 2:                           # the descent NOW, bright
                            d.line([_bp(z, x) for z, x in trb], fill=(120, 235, 160), width=2)
                        czu, cxu = _ZM / _NZ, 2 * _XM / _NX
                        for (z0, x0, rad_hw, vz, vx) in fld.movers:
                            zb = z0 / czu; xb = (x0 + _XM) / cxu
                            if not (0 <= zb < _NZ and 0 <= xb < _NX):
                                continue
                            tl = float(_np.clip(fld.phi[int(zb), int(xb)], 0.0, 6.0))
                            p0 = _bp(zb, xb)                       # the mover NOW — dot
                            d.ellipse([p0[0] - 2, p0[1] - 2, p0[0] + 2, p0[1] + 2],
                                      fill=(255, 180, 80))
                            gzb = (z0 + vz * tl) / czu; gxb = (x0 + vx * tl + _XM) / cxu
                            if 0 <= gzb < _NZ and 0 <= gxb < _NX:  # its raced future — ring
                                pg = _bp(gzb, gxb)
                                rr2 = max(3.0, (rad_hw / cxu) * cs * (1.0 + 0.3 * tl))
                                d.ellipse([pg[0] - rr2, pg[1] - rr2, pg[0] + rr2, pg[1] + rr2],
                                          outline=(255, 180, 80), width=1)
                        e0 = _bp(1, _NX // 2)                      # ego
                        d.ellipse([e0[0] - 2, e0[1] - 2, e0[0] + 2, e0[1] + 2], fill=(240, 244, 248))
                except Exception:
                    pass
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
