"""Drive loops — one substrate, one input (two eyes): FreeRun (CARLA in `world/carla_host` behind `world/drive_ring`;
magno sampler ∥ parvo worker), ReplayRun (a record), StereoCamRun (the physical pair).
"""
from __future__ import annotations

from vision.optics import CAM
from world.drive_ring import PLANES
import numpy as np
import threading
import time
from house.swallow import swallowed

#: кадр камеры тела — 16:9, как у записей; ширина — `CAM`
_FRAME_ASPECT = (16, 9)
#: качество JPEG показа — не тракт
_POV_JPEG_Q = 72


# ── the POV JPEG path, shared by the record and the camera runners ──────────

def fovea_on_frame(rt, shape) -> dict:
    """Где фовея лежит на кадре левого глаза — показу, не тракту: взгляд дома (`rt.gaze.eye`, рад в системе головы) законом
    камеры источника (`gaze_frac`: объектив ⊕ поворот левого глаза) → центр долями кадра, радиус долей меньшей стороны;
    {} — глаз ещё не смотрел."""
    import math
    from vision.eye import default_eye
    from vision.optics import eye_cams, gaze_frac, optics_of
    g = rt.gaze.eye
    if g is None:
        return {}
    optics = optics_of(rt.law or {})
    left = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])[0]
    e = float(default_eye().thf)
    u, v = gaze_frac(([g[0], g[0] + e], [g[1], g[1]]), shape[:2], optics["fov_deg"], left, optics["lens"])
    h, w = int(shape[0]), int(shape[1])
    rad = math.hypot((u[1] - u[0]) * w, (v[1] - v[0]) * h)
    return {"cx": round(float(u[0]), 3), "cy": round(float(v[0]), 3), "r": round(rad / min(h, w), 3)}


def _pov_jpeg(rt, frame, planes: str = "RGB") -> "bytes | None":
    """POV frame → JPEG with the fovea ring; None on failure."""
    if frame is None:
        return None
    try:
        from world.drive_ring import _draw_pov
        fov = fovea_on_frame(rt, frame.shape)
        f = (float(fov["cx"]), float(fov["cy"]), float(fov["r"])) if fov else (0.0, 0.0, 0.0)
        return _draw_pov(frame, f, quality=_POV_JPEG_Q, planes=planes)
    except Exception:
        return None


def _pov_sidecar(run) -> None:
    """Encodes fresh frames while frame.jpg asked within 2 s."""
    last_seq = -1
    while not run.stop_event.is_set():
        if (time.time() - run.jpeg_wanted) < 2.0 and run._frame_seq != last_seq:
            last_seq = run._frame_seq
            try:
                j = run.jpeg_frame()
                if j:
                    run.last_jpeg = j
            except Exception:
                swallowed()
        time.sleep(run._sidecar_dt)


class _RunBase:
    """Readout the runners share — /state, frame.jpg, the sidecar."""
    _sidecar_dt = 0.10
    ring = None
    planes = "RGB"

    def _init_readout(self, rt) -> None:
        self.rt = rt
        self._torch_threads_prev = None
        self.stop_event = threading.Event()
        self.thread: "threading.Thread | None" = None
        self.frames = 0                            # ⊙окно: читает `lived_judge_probe`
        self.sim_time = 0.0
        self.last_frame = None                     # POV, uint8 H×W×`planes`
        self.last_jpeg: "bytes | None" = None
        self.jpeg_wanted = 0.0                    # wall-ts the route last asked for a frame
        self._frame_seq = 0
        self.paired: "bool | None" = None          # None — глаз ещё не смотрел
        self.error: "str | None" = None
        self.error_tb: "str | None" = None         # ⊙окно: читает `lived_judge_probe`

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    def jpeg_frame(self) -> "bytes | None":
        return _pov_jpeg(self.rt, self.last_frame, self.planes)

    # ── one law for the three loops ──
    def _tick_done(self, frame, sim_dt: "float | None") -> None:
        """Publish the frame, count it, advance world time (`sim_dt` None — the caller sets it)."""
        self.last_frame = frame
        self._frame_seq += 1
        self.frames += 1
        if sim_dt is not None:
            self.sim_time += float(sim_dt)

    def _fail(self, e: BaseException, where: str = "") -> None:
        """First cause stays: what died after it died of it."""
        if self.error is not None:
            return
        import traceback as _tb
        self.error = f"{where}{type(e).__name__}: {e}"
        self.error_tb = _tb.format_exc()   # ⊙окно: читает `lived_judge_probe`

    def _start_with_sidecar(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.rt.clock_owner = self.thread                 # часы мира держит прогон, что ведёт кадры
        self.thread.start()
        threading.Thread(target=_pov_sidecar, args=(self,), daemon=True).start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=join_timeout)

    def state(self) -> dict:
        return {"running": self.running, "error": self.error, "paired": self.paired}


class FreeRun(_RunBase):
    """Live drive. Magno (`_loop`): every frame's meta → body, wheel, `Runtime.live` — one clock for thought, body, eye.
    Parvo (`_parvo_loop`): whole perception on the next fresh pair. `waits` — the judge's world waits for the eye.
    stop() ends the loops, the ring's stop flag ends the host; it also dies on a stale heartbeat."""
    planes = PLANES

    def __init__(self, rt, duration_s: "float | None" = None,
                 world_kw: "dict | None" = None, fps: float = 20.0,
                 w: int = CAM[0], h: int = CAM[0] * _FRAME_ASPECT[1] // _FRAME_ASPECT[0]):
        self._init_readout(rt)
        self.duration_s = float(duration_s) if duration_s else None
        self._parvo_thread: "threading.Thread | None" = None
        self.waits = bool((world_kw or {}).get("waits"))
        self._thin_seq = -1                        # последний прочувствованный телом кадр
        # ── shared ring + the world process ──
        import json
        import secrets
        import subprocess
        from multiprocessing import shared_memory
        from pathlib import Path
        from world.drive_ring import DriveRing
        layout = DriveRing(None, w=w, h=h)
        name = f"baddle_drive_{secrets.token_hex(4)}"
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=layout.total_bytes)
        self.ring = DriveRing(self.shm, w=w, h=h)
        cfg = {"w": w, "h": h, "fps": float(fps), "waits": self.waits}
        for k in ("spawn", "carla_port"):
            if world_kw and world_kw.get(k) is not None:
                cfg[k] = world_kw[k]
        # subprocess, not multiprocessing: a spawn child re-imports the Flask __main__
        root = Path(__file__).resolve().parent.parent
        pyexe = root / ".venv-carla10" / "Scripts" / "python.exe"
        if not pyexe.exists():
            raise RuntimeError("the live world needs .venv-carla10 (py3.12 + the carla wheel)")
        # torch on every core starves the engine tick
        try:
            import torch
            self._torch_threads_prev = torch.get_num_threads()
            torch.set_num_threads(2)
        except Exception:
            self._torch_threads_prev = None
        self.proc = subprocess.Popen([str(pyexe), "-m", "world.carla_host", name, json.dumps(cfg)],
                                     cwd=str(root))

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-freerun", daemon=True)
        self.rt.clock_owner = self.thread                 # часы мира держит прогон, что ведёт кадры (магно живит `live`)
        self.thread.start()
        self._parvo_thread = threading.Thread(target=self._parvo_loop, name="baddle-parvo", daemon=True)
        self._parvo_thread.start()
        # без sidecar: кадр кодирует хост, frame.jpg берёт готовые байты из кольца

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)
        else:
            self._shutdown_world()

    def _fresh(self, prev_seq: int, prev_sim: "float | None") -> "tuple | None":
        """→ (slot, sim_t, dt) or None; dt — sim time between consumed ticks, 0 before the first."""
        from world.drive_ring import S_SIM_TIME
        slot = self.ring.latest(prev_seq)
        if slot is None:
            time.sleep(0.004)
            return None
        sim_t = float(slot["meta"][S_SIM_TIME])
        return slot, sim_t, (sim_t - prev_sim) if prev_sim is not None else 0.0

    def _await_world(self) -> bool:
        t0 = time.time()
        while not self.ring.ready():
            if self.stop_event.is_set():
                return False
            if self.proc.poll() is not None:
                self.error = "world process died on start"
                return False
            if time.time() - t0 > 60.0:
                self.error = "world process not ready in 60s"
                return False
            time.sleep(0.05)
        return True

    # ── the MAGNO sampler — thin ticks only, never waits for recognition ────
    def _loop(self) -> None:
        try:
            if not self._await_world():
                return
            hits_head = 0
            prev_seq = -1
            prev_sim = None
            while not self.stop_event.is_set():
                self.ring.heartbeat()
                if self.duration_s is not None and self.sim_time >= self.duration_s:
                    break
                if self.proc.poll() is not None:
                    self.error = "world process died"
                    break
                if self.waits and self._parvo_thread is not None and not self._parvo_thread.is_alive():
                    self.error = self.error or "parvo gone — the waiting world has no eye to wait for"
                    break
                fresh = self._fresh(prev_seq, prev_sim)               # тонкий ход кадра не смотрит — мета
                if fresh is None:
                    continue
                slot, sim_t, dt = fresh
                prev_sim = sim_t; prev_seq = slot["seq"]
                hits_head, touch, _speed, _kinds = self.ring.hits_since(hits_head)   # скорость и виды — судье
                trace = self.rt.feed_video_frame(
                    None,
                    depth_law=self.ring.depth_law(slot["meta"]),
                    touch=touch,
                    dt=dt)
                self._thin_seq = int(slot["seq"])
                m = trace["motor"]
                steer, throttle = float(m["steer"]), float(m["throttle"])
                self.ring.write_motor(steer, throttle, float(m["neck"]))   # ZOH
                fov = fovea_on_frame(self.rt, (self.ring.h, self.ring.w))
                if fov:
                    self.ring.write_fovea(fov["cx"], fov["cy"], fov["r"])
                self._tick_done(self.last_frame, None)
                self.sim_time = sim_t
                self.rt.live(dt)                           # часы субстрата — время мира
        except Exception as e:
            self._fail(e)
        finally:
            self.stop_event.set()                  # the parvo worker exits before the ring unmaps
            pt = self._parvo_thread
            if pt is not None and pt.is_alive():
                pt.join(timeout=3.0)
            self._shutdown_world()

    # ── the PARVO worker — full perception beside the wheel, publishes held state ──
    def _parvo_loop(self) -> None:
        try:
            if not self._await_world():
                return
            prev_seq = -1
            prev_sim = None
            while not self.stop_event.is_set():
                fresh = self._fresh(prev_seq, prev_sim)
                if fresh is None:
                    continue
                slot, sim_t, dt = fresh
                prev_sim = sim_t; prev_seq = slot["seq"]
                frame = None
                frame_right = None
                law = self.ring.depth_law(slot["meta"])
                # пара этого тика; в мире, что ждёт глаз, — без копии
                pair = self.ring.latest_right(slot["seq"] - 1, not self.waits)
                while pair is None and not self.stop_event.is_set():
                    time.sleep(0.001)
                    pair = self.ring.latest_right(slot["seq"] - 1, not self.waits)
                if pair is None:
                    break
                frame, frame_right = pair["left"], pair["right"]
                law["t"] = float(pair["sim_time"])
                self.last_frame = frame
                if self.waits:
                    # глаз берёт кадр, когда тело его прочувствовало
                    while not self.stop_event.is_set() and self._thin_seq < slot["seq"]:
                        time.sleep(0.001)
                    self.ring.mark_taken(slot["seq"])
                _ptr = self.rt.feed_video_frame(
                    frame, frame_right=frame_right,
                    depth_law=law,
                    dt=dt, parvo=True)
                if isinstance(_ptr, dict) and _ptr.get("paired") is not None:
                    self.paired = bool(_ptr["paired"])
                # темпа у парво нет: следующая свежая пара берётся сразу
        except Exception as e:
            self._fail(e, "parvo: ")               # the wheel keeps steering on held state

    def _shutdown_world(self) -> None:
        try:
            self.ring.request_stop()
        except Exception:
            swallowed()
        if self._torch_threads_prev:
            try:
                import torch
                torch.set_num_threads(self._torch_threads_prev)
            except Exception:
                swallowed()
        try:
            # grace: the host restores async settings, else the simulator freezes in sync mode
            self.proc.wait(timeout=8.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                swallowed()
        try:
            # виды общей памяти отпустить до закрытия блока
            self.last_frame = None
            self.ring.close()
            import gc
            gc.collect()
            self.shm.close()
            try:
                self.shm.unlink()
            except Exception:
                swallowed()
        except BufferError:
            swallowed()                                   # a straggler view — the block dies with the process


def replay(rt, rec, i: int) -> dict:
    """Кадр записи `i` входит в дом, как живой тик: тонкий такт дверью (закон кадра, шаг мира записи), потом кадр глаза на том
    же законе и шаге, потом часы мира. Касаний запись не несёт; руль говорит, мир ему не подчинён. → след кадра ⊕ мотор."""
    fk, dt = rec.feed_kwargs(i), rec.step(i)
    motor = rt.feed_video_frame(None, depth_law=fk["law"], dt=dt)["motor"]
    tr = rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=dt, parvo=True)
    rt.live(dt)
    return {**tr, "motor": motor}


class ReplayRun(_RunBase):
    """Запись как источник: кадр за кадром через дверь, как живой мир (`replay`: тонкий такт, глаз, часы на шаге мира
    записи); руль говорит, мир не подчинён; тело просыпается стоя — запись, начатая на ходу, есть мир, в котором тело
    проснуться верно не может (постоянного хода отолит не чувствует): источник — записи с покоя. Запись без правого кадра —
    громкий отказ: без пары умирают дальность и сведение, а моно не выглядит сломанным."""

    def __init__(self, rt, name: "str | None" = None, loop: bool = True, n: "int | None" = None):
        self._init_readout(rt)
        from world.record import open_set
        self.name = name or "carla_full"
        self.rec = open_set(self.name, n)
        if self.rec is None:
            raise FileNotFoundError(f"записи «{self.name}» нет в media/")
        if not self.rec.has_right:
            raise ValueError(f"запись «{self.name}» БЕЗ ПАРЫ — источником не является: "
                             "вход глаза есть два кадра, без правого нет ни дальности, ни сведения")
        self.loop = bool(loop)
        self.i = 0

    def start(self) -> None:
        self._start_with_sidecar()

    def _loop(self) -> None:
        rec = self.rec
        try:
            while not self.stop_event.is_set():
                if self.i >= rec.n:
                    if not self.loop:
                        break
                    self.i = 0
                t0 = time.perf_counter()
                i = self.i
                tr = replay(self.rt, rec, i)
                self.paired = bool(tr["paired"])
                self.i += 1
                self._tick_done(rec.frame(i), rec.step(i))
                self.stop_event.wait(max(0.0, rec.step(i) - (time.perf_counter() - t0)))   # темп — шаг записи
        except Exception as e:
            self._fail(e)


class StereoCamRun(_RunBase):
    """Живая стереопара; пару открывает сервер, не браузер — одна правда о том, какая половина кадра левый глаз.
    Закон — калибровка (`cam.law`): от поля — перевод пикселя в угол, вся дальность; нет камеры, пары или калибровки —
    громкий отказ, не умолчание."""

    def __init__(self, rt, index: "int | None" = None, width: int = 2560, height: int = 720):
        self._init_readout(rt)
        try:
            from world.stereo_camera import StereoCamera
        except ImportError as e:
            raise RuntimeError(f"стереокамера недоступна: нет opencv ({e})") from None
        try:
            self.cam = StereoCamera(index=index, width=width, height=height)
        except Exception as e:
            raise RuntimeError(f"стереокамеру не открыть ({type(e).__name__}: {e}) — "
                               "проверь, что камера подключена и не занята") from None
        left, right = self.cam.read()
        if left is None or right is None:
            self.cam.release()
            raise RuntimeError("камера открыта, но ПАРЫ не даёт — источником не является: "
                               "вход глаза есть два кадра")
        self.law = self.cam.law
        if self.law is None:
            self.cam.release()
            raise RuntimeError("пара есть, а КАЛИБРОВКИ нет — поле зрения вывести не из чего, "
                               "а назначить его значило бы соврать про всю дальность "
                               "(прогнать scripts/stereo_calib)")

    def start(self) -> None:
        self._start_with_sidecar()

    def stop(self, join_timeout: float = 3.0) -> None:
        _RunBase.stop(self, join_timeout)
        try:
            self.cam.release()
        except Exception:
            swallowed()

    def _loop(self) -> None:
        """Темп — кадры камеры; время мира — время их прихода."""
        try:
            t_prev = None
            while not self.stop_event.is_set():
                left, right = self.cam.read()
                t_now = time.time()
                if left is None or right is None:
                    continue                          # одноглазым тик не идёт
                dt = (t_now - t_prev) if t_prev is not None else 0.0
                t_prev = t_now
                tr = self.rt.feed_video_frame(left, frame_right=right, depth_law=self.law, dt=dt)
                self.rt.live(dt)
                if tr.get("paired") is not None:
                    self.paired = bool(tr["paired"])
                self._tick_done(np.asarray(left, dtype=np.uint8), dt)
        except Exception as e:
            self._fail(e)
