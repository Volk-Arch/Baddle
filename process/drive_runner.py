"""Drive loops — two shapes, one substrate:

FreeRun (the LIVE shape) — the world runs in its OWN process (process/drive_host): physics steps by
wall time, the render lands in a shared-memory ring at ~30fps, the last motor command is held between
decisions (zero-order hold). TWO substrate threads sample it — magno/parvo parallel, like a brain:
the thin sampler steers every ~60ms and NEVER waits for recognition; the parvo worker runs the full
perception at its own ~180ms pace and publishes the held state (field, tracker, windows) the wheel
steers by. Viewer FPS, the steering rate and the recognition rate are all DECOUPLED (Igor's
principle: «FPS зрителя ≠ частота решений») — frames wait for nobody, motor latency is real.

DriveRun (the PROBE shape) — world and substrate in ONE thread, lockstep: step → render → feed →
motor → step, a FIXED frame_dt of sim time per frame. No sleep: sim time outruns wall time (~1.5-2×).
This is the seeded/deterministic harness — fast-forward прожитый-опыт runs (action_log food for the
forward brake) and A/B probes. Its dt honesty: rel=1, all rate features at design calibration.
"""
from __future__ import annotations

import threading
import time


# ── the POV JPEG path, shared by both runners ────────────────────────────────

def _pov_jpeg(rt, frame, retina_h: int, scale: int = 1, quality: int = 72) -> "bytes | None":
    """A POV frame as JPEG with the affordance-field WAVES drawn on a display copy — «нарисовать
    волны на том, что видит»: isochrone fronts of the held field, the down-gradient trajectory NOW,
    each mover's raced FUTURE ghost, and the BEV inset. Display-side only — the substrate never
    sees the overlay."""
    if frame is None:
        return None
    try:
        import io as _io
        import numpy as _np
        from PIL import Image as _PImg, ImageDraw as _ImageDraw
        vs = getattr(rt, "_video_stream", None)
        fld = getattr(vs, "_last_field", None) if vs is not None else None
        arr = frame
        S = max(1, arr.shape[0] // int(retina_h))      # display px per retina px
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
                import numpy as _np2
                from process.affordance_field import NZ as _NZ, NX as _NX, Z_MAX as _ZM, X_MAX as _XM
                st_g, road_g = fld.state, getattr(fld, "road", None)
                if st_g is not None:
                    cs = 2 * max(1, scale)
                    bx0, by0 = img.width - _NX * cs - 10, 10
                    cell = _np2.zeros((_NZ, _NX, 3), _np2.uint8); cell[:] = (44, 44, 56)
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
                        tl = float(_np2.clip(fld.phi[int(zb), int(xb)], 0.0, 6.0))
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


def _serialize_overlay(rt, ring, sim_time: float = 0.0) -> None:
    """Publish the held field's viewer trace into the ring's overlay block (server → host), all in
    BEV coords + the projection table — the host projects, EGO-WARPS between parvo ticks and
    paints. The descent carries the INTENTION HORIZON (~3s of path time): the full run to the goal
    ended in the perspective-flattened horizon rows (a fake 90° shelf) and its length flickered
    with goal distance. The lane fan ships whole — «сначала все траектории возможны, остаются
    несколько» drawn dim under the chosen line."""
    import numpy as np
    vs = getattr(rt, "_video_stream", None)
    fld = getattr(vs, "_last_field", None) if vs is not None else None
    if fld is None or getattr(fld, "phi", None) is None:
        return
    try:
        from process.affordance_field import NX, NZ, X_MAX, Z_MAX
        h, w = ring.h, ring.w
        phi_full = np.full((h, w), -1.0, np.float32)
        phi_px, okm = fld.phi_image()
        if phi_px is not None:
            y0 = int(fld.y0)
            band = np.where(okm, phi_px, -1.0).astype(np.float32)
            phi_full[y0:y0 + band.shape[0]] = band
        st_g, road_g = fld.state, getattr(fld, "road", None)
        bev = None
        if st_g is not None:
            cell = np.zeros((NZ, NX, 3), np.uint8); cell[:] = (44, 44, 56)
            cell[st_g == 1] = (38, 52, 42)
            if road_g is not None:
                cell[(st_g == 1) & road_g] = (32, 74, 46)
            cell[st_g == 2] = (186, 58, 48)
            bev = cell
        lanes = [[(float(z), float(x)) for z, x in pth]
                 for _off, pth in fld.lane_paths(max_time_s=3.0)][:4]
        btraj = [(float(z), float(x)) for z, x in fld.trajectory(max_time_s=3.0)]
        czu, cxu = Z_MAX / NZ, 2 * X_MAX / NX
        movs = []
        for (z0, x0, rad_hw, vz, vx) in fld.movers:
            zb = z0 / czu; xb = (x0 + X_MAX) / cxu
            if not (0 <= zb < NZ and 0 <= xb < NX):
                continue
            tl = float(np.clip(fld.phi[int(zb), int(xb)], 0.0, 6.0))
            gzb = (z0 + vz * tl) / czu; gxb = (x0 + vx * tl + X_MAX) / cxu
            rr2 = max(3.0, (rad_hw / cxu) * 2 * (1.0 + 0.3 * tl))   # inset px at the host's cs=2
            movs.append((zb, xb, gzb, gxb, rr2))
        t_row = getattr(fld, "_t_row", None)
        ring.write_overlay(bev_traj=btraj, lanes=lanes, movers=movs, bev_cells=bev,
                           phi_full=phi_full,
                           t_row=(t_row if t_row is not None else []),
                           y0=int(fld.y0), fw=int(getattr(fld, "_fw", 0)),
                           sim_time=float(sim_time), z_max=Z_MAX, x_max=X_MAX)
    except Exception:
        pass


def _pov_sidecar(run) -> None:
    """POV encoder SIDECAR thread: the overlay+JPEG cost 10ms typ/44ms p95 — inline in a drive loop
    it skipped beats whenever someone watched. Paces itself while the frame.jpg route shows interest;
    the route serves ready bytes (no PIL in the request path)."""
    last_seq = -1
    while not run.stop_event.is_set():
        if (time.time() - run._jpeg_wanted) < 2.0 and run._frame_seq != last_seq:
            last_seq = run._frame_seq
            try:
                j = run.jpeg_frame()
                if j:
                    run._last_jpeg = j
            except Exception:
                pass
        time.sleep(run._sidecar_dt)


class _RunBase:
    """The readout surface both runners share — /state, frame.jpg, the sidecar contract."""
    _sidecar_dt = 0.10          # ~10fps encode while watched — the loop lives elsewhere (free-run)

    def _init_readout(self, rt) -> None:
        self.rt = rt
        self.stop_event = threading.Event()
        self.thread: "threading.Thread | None" = None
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

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    def _retina_h(self) -> int:
        raise NotImplementedError

    def jpeg_frame(self, scale: int = 1, quality: int = 72) -> "bytes | None":
        return _pov_jpeg(self.rt, self.last_frame, self._retina_h(), scale, quality)

    def _state_common(self, with_pov: bool) -> dict:
        out = {
            "running": self.running, "error": self.error,
            "frames": self.frames, "sim_time": round(self.sim_time, 1),
            "proc_ms": round((self.proc_ema or 0.0) * 1000, 1),
            "proc_thick_ms": round((self.proc_thick_ema or 0.0) * 1000, 1),
            "motor": {"steer": round(self.motor["steer"], 3), "throttle": round(self.motor["throttle"], 3)},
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


class DriveRun(_RunBase):
    """Lockstep probe harness: one thread over (world, runtime), a FIXED frame_dt of sim time per
    frame, no pacing — sim outruns wall (~1.5-2×). Seeded runs are deterministic: the прожитый-опыт
    fast-forward (long runs fill action_log with lived corners/crashes) and every A/B probe."""

    def __init__(self, rt, world, frame_dt: float = 0.18,
                 duration_s: "float | None" = None,
                 thin_dt: "float | None" = 0.06, eyes: bool = False):
        # Depth source. Default: the world's own geometry rides every render for free (ground-truth
        # sandbox channel). eyes=True — «глубина с двух глаз»: render the RIGHT eye too and let
        # block-matching (_disparity) earn the depth from the textured pair, exactly the real
        # stereo-camera chain (thick-tick cadence, held between — the sensor-honest mode; Igor).
        self._init_readout(rt)
        self.eyes = bool(eyes)
        self.world = world
        self.frame_dt = float(frame_dt)
        # FAST-THIN cadence (мозжечок): the loop ticks every thin_dt (gaze+looming+motor only, ~20-35ms)
        # and runs the FULL perception every k-th tick so the thick cadence stays exactly frame_dt.
        # None/0 → single-cadence (every tick thick), the pre-split behaviour.
        self.thin_dt = float(thin_dt) if thin_dt else None
        self.thick_every = max(1, round(self.frame_dt / self.thin_dt)) if self.thin_dt else 1
        self.duration_s = float(duration_s) if duration_s else None

    def _retina_h(self) -> int:
        return self.world.h

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-drive", daemon=True)
        self.thread.start()
        threading.Thread(target=_pov_sidecar, args=(self,), name="baddle-drive-pov", daemon=True).start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)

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
                self._frame_seq += 1
                self.frames += 1
                self.sim_time += step_dt
                proc = time.perf_counter() - t0
                self.proc_ema = proc if self.proc_ema is None else self.proc_ema * 0.9 + proc * 0.1
                if thick:
                    self.proc_thick_ema = (proc if self.proc_thick_ema is None
                                           else self.proc_thick_ema * 0.8 + proc * 0.2)
                i += 1
        except Exception as e:                     # surface in /state — a dead loop must be visible
            self.error = f"{type(e).__name__}: {e}"

    # ── readout ──────────────────────────────────────────────────────────────
    def state(self, with_pov: bool = True) -> dict:
        out = self._state_common(with_pov)
        proc = self.proc_ema or 0.0
        out.update({
            "mode": "lockstep",
            "wall_hz": round(1.0 / proc, 2) if proc else 0.0,
            "thin_dt": self.thin_dt, "thick_every": self.thick_every,
            "eyes": self.eyes,
            "telemetry": self.world.telemetry(),
        })
        return out


class FreeRun(_RunBase):
    """The live drive session: the world free-runs in process/drive_host (30fps into a shared ring,
    ZOH motor). TWO substrate threads sample it — magno/parvo as parallel paths, like a brain:
    the SAMPLER ticks thin every thin_dt (gaze + looming + wheel; it never waits for recognition),
    the PARVO WORKER runs the full perception at ~frame_dt and publishes held state (field, tracker,
    windows) the thin ticks steer by. stop() lowers the ctrl flag; the host also dies on its own if
    our heartbeat goes stale (orphan protection)."""

    def __init__(self, rt, frame_dt: float = 0.18, thin_dt: float = 0.06,
                 duration_s: "float | None" = None, eyes: bool = False,
                 world_kw: "dict | None" = None, fps: float = 30.0,
                 w: int = 256, h: int = 144, render_scale: int = 2):
        self._init_readout(rt)
        self.eyes = bool(eyes)
        self.frame_dt = float(frame_dt)     # the parvo worker's pace (a long tick just shifts phase)
        self.thin_dt = float(thin_dt) if thin_dt else 0.06
        self.duration_s = float(duration_s) if duration_s else None
        self.world_fps = 0.0
        self.parvo_hz = 0.0
        self._thin_gap_max = 0.0            # decaying max of thin-to-thin gaps — the decoupling proof
        self._parvo_thread: "threading.Thread | None" = None
        self._h = int(h)
        # ── shared ring + the world process ──
        import json
        import secrets
        import subprocess
        import sys
        from multiprocessing import shared_memory
        from pathlib import Path
        from process.drive_host import DriveRing
        layout = DriveRing(None, w=w, h=h, S=render_scale, K=4, eyes=self.eyes)
        name = f"baddle_drive_{secrets.token_hex(4)}"
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=layout.total_bytes)
        self.ring = DriveRing(self.shm, w=w, h=h, S=render_scale, K=4, eyes=self.eyes)
        cfg = {"w": w, "h": h, "render_scale": render_scale, "eyes": self.eyes, "fps": float(fps)}
        for k in ("track", "lights", "seed", "city", "spawn", "carla_port"):
            if world_kw and world_kw.get(k) is not None:
                cfg[k] = world_kw[k]
        # subprocess, NOT multiprocessing: a spawn child re-imports the parent's __main__ (the whole
        # Flask server); `-m process.drive_host` is born clean — numpy + drive_world only.
        # engine="carla" — the SAME ring contract served by CARLA's UE4 (process/carla_host) on its
        # OWN interpreter (.venv-carla, py3.12 — the carla wheel's ABI). The decoupling bought this:
        # the substrate cannot tell the sandbox from a AAA world.
        root = Path(__file__).resolve().parent.parent
        self.engine = str((world_kw or {}).get("engine") or "numpy")
        if self.engine == "carla":
            pyexe = root / ".venv-carla" / "Scripts" / "python.exe"
            if not pyexe.exists():
                raise RuntimeError("engine=carla needs .venv-carla (py3.12 + the carla wheel)")
            module = "process.carla_host"
            self.eyes = False                      # no stereo lane from CARLA yet
            cfg["eyes"] = False
        else:
            pyexe = Path(sys.executable)
            module = "process.drive_host"
        self.proc = subprocess.Popen([str(pyexe), "-m", module, name, json.dumps(cfg)],
                                     cwd=str(root))

    def _retina_h(self) -> int:
        return self._h

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-freerun", daemon=True)
        self.thread.start()
        self._parvo_thread = threading.Thread(target=self._parvo_loop, name="baddle-parvo", daemon=True)
        self._parvo_thread.start()
        # no POV sidecar here: the HOST paints the waves and encodes at the world's fps — the
        # frame.jpg route serves ready bytes straight from the ring (viewer at ~30fps, zero server PIL)

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)
        else:
            self._shutdown_world()

    def _await_world(self) -> bool:
        """Both loops park here until the host publishes (numpy import ~1s). False → don't run."""
        t0 = time.time()
        while not self.ring.ready():
            if self.stop_event.is_set():
                return False
            if self.proc.poll() is not None:
                self.error = "world process died on start"
                return False
            if time.time() - t0 > 20.0:
                self.error = "world process not ready in 20s"
                return False
            time.sleep(0.05)
        return True

    # ── the MAGNO sampler — thin ticks only, never waits for recognition ────
    def _loop(self) -> None:
        from process.drive_host import H_FPS_EMA, S_NAV, S_SIM_TIME
        try:
            if not self._await_world():
                return
            hits_head = 0
            prev_seq = -1
            prev_sim = None
            prev_start = None
            self._last_meta = None
            next_t = time.perf_counter()
            while not self.stop_event.is_set():
                self.ring.heartbeat()
                if self.duration_s is not None and self.sim_time >= self.duration_s:
                    break
                if self.proc.poll() is not None:
                    self.error = "world process died"
                    break
                slot = self.ring.latest()
                if slot is None or slot["seq"] == prev_seq:
                    time.sleep(0.004)              # the world hasn't published a fresh frame yet
                    continue
                t_tick = time.perf_counter()
                if prev_start is not None:         # thin-to-thin gap — the decoupling proof: it must
                    gap = t_tick - prev_start      # stay ~thin_dt even while a parvo tick runs long
                    self._thin_gap_max = max(gap, self._thin_gap_max * 0.98)
                prev_start = t_tick
                sim_t = float(slot["meta"][S_SIM_TIME])
                # dt = SIM time between the frames actually consumed — rate features ride the
                # world's own clock, jitter included (that is the honesty)
                dt = (sim_t - prev_sim) if prev_sim is not None else self.thin_dt
                dt = min(max(dt, 0.25 * self.thin_dt), 4.0 * self.frame_dt)
                prev_sim = sim_t; prev_seq = slot["seq"]
                hits_head, crashed, crash_speed, crash_kinds = self.ring.hits_since(hits_head)
                trace = self.rt.feed_video_frame(
                    slot["retina"],
                    depth=(None if self.eyes else slot["depth"]),
                    nav=float(slot["meta"][S_NAV]),
                    depth_law=self.ring.depth_law(),
                    crashed=crashed, crash_speed=crash_speed, crash_kinds=crash_kinds,
                    skip_recall=True, dt=dt, thin=True)
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
                self.ring.write_motor(steer, throttle)   # ZOH — the world holds it until the next one
                self.motor = {"steer": steer, "throttle": throttle}
                fov = getattr(getattr(self.rt, "_video_stream", None), "_last_fovea", None)
                if fov:                                  # the thin-owned gaze rides to the host painter
                    self.ring.write_fovea(fov["cx"], fov["cy"], fov["r"])
                self.last_frame = slot["frame_hi"]
                self._last_meta = slot["meta"]
                self._frame_seq += 1
                self.frames += 1
                self.sim_time = sim_t
                proc = time.perf_counter() - t_tick
                self.proc_ema = proc if self.proc_ema is None else self.proc_ema * 0.9 + proc * 0.1
                self.world_fps = float(self.ring.header[H_FPS_EMA])
                # pace to the NEXT thin decision; a slow tick just shifts the phase (no burst)
                next_t = max(next_t + self.thin_dt, time.perf_counter())
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self.stop_event.wait(delay)
        except Exception as e:                     # surface in /state — a dead loop must be visible
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.stop_event.set()                  # the parvo worker exits before the ring unmaps
            pt = self._parvo_thread
            if pt is not None and pt.is_alive():
                pt.join(timeout=3.0)
            self._shutdown_world()

    # ── the PARVO worker — full perception beside the wheel, publishes held state ──
    def _parvo_loop(self) -> None:
        from process.drive_host import S_NAV, S_SIM_TIME
        try:
            if not self._await_world():
                return
            prev_seq = -1
            prev_sim = None
            next_t = time.perf_counter()
            while not self.stop_event.is_set():
                slot = self.ring.latest()
                if slot is None or slot["seq"] == prev_seq:
                    time.sleep(0.004)
                    continue
                t_tick = time.perf_counter()
                sim_t = float(slot["meta"][S_SIM_TIME])
                dt = (sim_t - prev_sim) if prev_sim is not None else self.frame_dt
                dt = min(max(dt, 0.25 * self.thin_dt), 4.0 * self.frame_dt)
                prev_sim = sim_t; prev_seq = slot["seq"]
                frame, sem = slot["retina"], slot["semantic"]
                frame_right = None
                if self.eyes:
                    pair = self.ring.latest_right()   # a self-consistent stereo pair (same pose)
                    if pair is not None:
                        frame, frame_right, sem = pair["left"], pair["right"], pair["sem"]
                # depth=None on purpose: mono-parvo rides the thin ticks' live GT depth (feed_frame
                # never blanks it on a parvo tick); the eyes pair EARNS depth via disparity here.
                self.rt.feed_video_frame(
                    frame, frame_right=frame_right, depth=None,
                    semantic=sem, nav=float(slot["meta"][S_NAV]),
                    depth_law=self.ring.depth_law(),
                    skip_recall=True, dt=dt, thin=False, parvo=True)
                if self.ring.view_wanted():              # someone watches → ship the fresh field trace
                    _serialize_overlay(self.rt, self.ring, sim_time=sim_t)
                proc = time.perf_counter() - t_tick
                self.proc_thick_ema = (proc if self.proc_thick_ema is None
                                       else self.proc_thick_ema * 0.8 + proc * 0.2)
                self.parvo_hz = 1.0 / max(proc, self.frame_dt)
                # pace to frame_dt; a long recognition pass just shifts its own phase — the wheel
                # upstairs never waits (this is chunk B's whole point)
                next_t = max(next_t + self.frame_dt, time.perf_counter())
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self.stop_event.wait(delay)
        except Exception as e:
            self.error = f"parvo: {type(e).__name__}: {e}"   # the wheel keeps steering on held state

    def _shutdown_world(self) -> None:
        try:
            self.ring.request_stop()
        except Exception:
            pass
        try:
            # CARLA needs the longer grace: its host must restore async settings over RPC before
            # dying — a kill mid-cleanup leaves the whole simulator frozen in sync mode
            self.proc.wait(timeout=(8.0 if getattr(self, "engine", "numpy") == "carla" else 2.0))
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            self.ring.close()
            import gc
            gc.collect()                           # drop numpy views before unmapping
            self.shm.close()
            try:
                self.shm.unlink()
            except Exception:
                pass
        except BufferError:
            pass                                   # a straggler view — the block dies with the process

    # ── readout ──────────────────────────────────────────────────────────────
    def state(self, with_pov: bool = True) -> dict:
        out = self._state_common(with_pov)
        proc = self.proc_ema or 0.0
        vs = getattr(self.rt, "_video_stream", None)
        tk = getattr(vs, "_tracker", None) if vs is not None else None
        from process.drive_host import H_JPEG_FPS
        out.update({
            "mode": "free_run",
            "engine": getattr(self, "engine", "numpy"),
            "wall_hz": round(1.0 / max(proc, self.thin_dt), 2) if proc else 0.0,
            "thin_dt": self.thin_dt, "frame_dt": self.frame_dt,
            "parvo_hz": round(self.parvo_hz, 2),
            "thin_gap_max_ms": round(self._thin_gap_max * 1000, 1),
            "eyes": self.eyes,
            "world_fps": round(self.world_fps, 1),
            "viewer_fps": round(float(self.ring.header[H_JPEG_FPS]), 1) if self.ring.header is not None else 0.0,
            "n_objects": (tk.n_objects if tk is not None else 0),   # recognition health at a glance
        })
        meta = getattr(self, "_last_meta", None)
        if meta is not None:
            out["telemetry"] = self.ring.telemetry(meta)
        return out
