"""Drive loops — the live world, a record, a stereo camera; one substrate, one input (two eyes).

FreeRun — CARLA in its own process (`process/carla_host`) behind the shared ring (`process/drive_host`); the
body's sampler, the parvo worker and recognition run in parallel threads, so the viewer's FPS, the steering rate
and the recognition rate are decoupled; the judge's world waits for the eye (`world_kw["waits"]`).
ReplayRun — a record as the source. StereoCamRun — the physical pair.
"""
from __future__ import annotations

from adapters.eye import CAM
from process.drive_host import HIT_KERB, PLANES
import numpy as np
import threading
import time
from utils.swallow import swallowed

#: кадр камеры тела — 16:9, как у записи (`media/carla_live2048`: 2048×1152)
_FRAME_ASPECT = (16, 9)
#: качество JPEG картинки «что видит» — показ, не тракт
_POV_JPEG_Q = 72


# ── the POV JPEG path, shared by the record and the camera runners ──────────

def _pov_jpeg(rt, frame, planes: str = "RGB") -> "bytes | None":
    """A POV frame as JPEG with the fovea ring (`drive_host._draw_pov`); display only, None on failure. `planes` — the
    frame's plane order."""
    if frame is None:
        return None
    try:
        from process.drive_host import _draw_pov          # один художник на оба процесса
        vs = rt._video_stream
        fov = vs._last_fovea if vs is not None else None
        f = (float(fov["cx"]), float(fov["cy"]), float(fov["r"])) if fov else (0.0, 0.0, 0.0)
        return _draw_pov(frame, f, quality=_POV_JPEG_Q, planes=planes)
    except Exception:
        return None


def _pov_sidecar(run) -> None:
    """POV encoder sidecar thread: encodes fresh frames off the drive loop while the frame.jpg route has asked
    within 2 s; the route serves ready bytes, no PIL in the request path."""
    last_seq = -1
    while not run.stop_event.is_set():
        if (time.time() - run._jpeg_wanted) < 2.0 and run._frame_seq != last_seq:
            last_seq = run._frame_seq
            try:
                j = run.jpeg_frame()
                if j:
                    run._last_jpeg = j
            except Exception:
                swallowed()
        time.sleep(run._sidecar_dt)


class _RunBase:
    """The readout surface the runners share — /state, frame.jpg, the sidecar contract."""
    _sidecar_dt = 0.10          # ~10 fps encode while watched
    ring = None                 # кольцо кадров хоста — есть только у живого прогона (FreeRun)
    planes = "RGB"              # порядок плоскостей кадров, которые прогон показывает (у кольца — как отдаёт движок)

    def _init_readout(self, rt) -> None:
        self.rt = rt
        self._torch_threads_prev = None                  # снимок потоков torch на время сессии CARLA
        self.stop_event = threading.Event()
        self.thread: "threading.Thread | None" = None
        self.frames = 0                            # ⊙окно: прожитые тики; читает `lived_judge_probe` (мир поднялся)
        self.sim_time = 0.0
        self.last_frame = None                    # latest POV (np.uint8 H×W×плоскости, `planes`)
        self._last_jpeg: "bytes | None" = None     # POV pre-encoded by the sidecar for the frame.jpg route
        self._jpeg_wanted = 0.0                    # wall-ts the route last asked for a frame (gate the encode)
        self._frame_seq = 0                        # loop bumps it; the sidecar encodes only fresh frames
        # пара — свойство входа, одно для всех источников; None — глаз ещё не смотрел (не «нет пары»)
        self.paired: "bool | None" = None
        self.error: "str | None" = None
        self.error_tb: "str | None" = None         # ⊙окно: трейсбек причины; читает `source_pair_probe`

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    def jpeg_frame(self) -> "bytes | None":
        return _pov_jpeg(self.rt, self.last_frame, self.planes)

    # ── one law for the three loops ──
    def _tick_done(self, frame, sim_dt: "float | None") -> None:
        """A decision tick is over: publish the frame, count it, advance world time (`sim_dt`; None — set by the
        caller)."""
        self.last_frame = frame
        self._frame_seq += 1
        self.frames += 1
        if sim_dt is not None:
            self.sim_time += float(sim_dt)

    def _fail(self, e: BaseException, where: str = "") -> None:
        """The loop died: the cause goes to `/state` (`error`), its traceback to `error_tb` for the probes. The first cause
        stays: what died after it died of it."""
        if self.error is not None:
            return
        import traceback as _tb
        self.error = f"{where}{type(e).__name__}: {e}"
        self.error_tb = _tb.format_exc()   # ⊙окно: читает `source_pair_probe`

    def _start_with_sidecar(self, parvo_owns_scan: bool = False) -> None:
        """The record and the camera: one loop thread ⊕ the POV encoder sidecar."""
        self.stop_event.clear()
        if parvo_owns_scan:
            self.rt._parvo_owns_scan = True        # перцепция у парво-пути — как у судьи записи; снимает `_loop`
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        threading.Thread(target=_pov_sidecar, args=(self,), daemon=True).start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=join_timeout)

    def state(self) -> dict:
        """Что читает зритель (`/api/sim/drive/state`): идёт ли прогон, причина смерти, живы ли дальность и сведение."""
        return {"running": self.running, "error": self.error, "paired": self.paired}


class FreeRun(_RunBase):
    """The live drive session: CARLA free-runs in `process/carla_host` (sync mode, two eyes into the shared ring,
    zero-order-hold motor). Two substrate threads, magno/parvo like a brain:
    - the sampler (`_loop`) feels every fresh world frame, steers, and passes the world's time to the belief
      field (`Runtime.live`) — one clock for thought, body and eye;
    - the parvo worker (`_parvo_loop`) runs the whole perception on one paired frame — the look, the world's step, the
      fixation and the moment's RECOGNITION in line (the place, what it is, the core, the episode: ~0.4 ms a moment,
      measured 09-27 on the ring record) — takes the next fresh pair as soon as it
      is done, and publishes the held state the wheel steers by.
    stop() ends the loops and the ring's stop flag stops the host, which also dies on a stale heartbeat. With
    `world_kw["waits"]` the judge's world renders the next tick only after the eye took the last frame."""
    planes = PLANES                               # кольцо везёт кадр движка как есть

    def __init__(self, rt, duration_s: "float | None" = None,
                 world_kw: "dict | None" = None, fps: float = 20.0,
                 w: int = CAM[0], h: int = CAM[0] * _FRAME_ASPECT[1] // _FRAME_ASPECT[0]):
        self._init_readout(rt)
        self.duration_s = float(duration_s) if duration_s else None
        self._parvo_thread: "threading.Thread | None" = None
        # мир судьи ждёт: кадр рендерится, когда глаз взял прошлый; тело прочувствует кадр прежде, чем глаз на нём
        #   шагнёт, — номер последнего прочувствованного кадра держит тонкий путь (`_thin_seq`)
        self.waits = bool((world_kw or {}).get("waits"))
        self._thin_seq = -1
        # ── shared ring + the world process ──
        import json
        import secrets
        import subprocess
        from multiprocessing import shared_memory
        from pathlib import Path
        from process.drive_host import DriveRing
        layout = DriveRing(None, w=w, h=h)
        name = f"baddle_drive_{secrets.token_hex(4)}"
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=layout.total_bytes)
        self.ring = DriveRing(self.shm, w=w, h=h)
        # кадр живого мира — глаз тела `CAM` (3584 при 120°) в кадре 16:9, пара развёрнута наружу (`carla_host.CARLA_TOE_DEG`);
        #   на малом кадре фовея занимает считанные пиксели, пара теряет дальность, а тонкая фиксация — личность вещи
        cfg = {"w": w, "h": h, "fps": float(fps), "waits": self.waits}
        for k in ("spawn", "carla_port"):
            if world_kw and world_kw.get(k) is not None:
                cfg[k] = world_kw[k]
        # subprocess, not multiprocessing: a spawn child re-imports the parent's __main__ (the whole Flask
        # server); CARLA UE5 0.10 needs its own interpreter (.venv-carla10, py3.12 — the carla wheel's ABI)
        root = Path(__file__).resolve().parent.parent
        pyexe = root / ".venv-carla10" / "Scripts" / "python.exe"
        if not pyexe.exists():
            raise RuntimeError("the live world needs .venv-carla10 (py3.12 + the carla wheel)")
        # UE at Low quality is CPU-bound (sync tick + sensor encode); torch on every core starves the engine's
        # tick loop (client timeouts), so torch keeps two threads while a CARLA session lives
        try:
            import torch
            self._torch_threads_prev = torch.get_num_threads()
            torch.set_num_threads(2)
        except Exception:
            self._torch_threads_prev = None
        self.proc = subprocess.Popen([str(pyexe), "-m", "process.carla_host", name, json.dumps(cfg)],
                                     cwd=str(root))

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="baddle-freerun", daemon=True)
        self.thread.start()
        # перцепция принадлежит парво-потоку, пока он жив: тонкий тик — взгляд и руль, скан с парой — у парво,
        #   иначе два потока ходят по одним органам разом. Флаг — состояние прогона, а не ручка органа.
        self.rt._parvo_owns_scan = True
        self._parvo_thread = threading.Thread(target=self._parvo_loop, name="baddle-parvo", daemon=True)
        self._parvo_thread.start()
        # no POV sidecar here: the host encodes the frame, and the frame.jpg route serves ready bytes from the ring

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)
        else:
            self._shutdown_world()

    def _fresh(self, prev_seq: int, prev_sim: "float | None") -> "tuple | None":
        """A fresh tick from the ring → (slot: seq ⊕ meta, sim_t, dt), or None when the world has not published one yet.
        dt is sim time between the ticks actually consumed, jitter included and unclamped (in sync mode it moves
        only by the world's ticks); 0 before the first frame. Кадры тика — у пары (`latest_right`)."""
        from process.drive_host import S_SIM_TIME
        slot = self.ring.latest(prev_seq)
        if slot is None:
            time.sleep(0.004)                  # the world hasn't published a fresh frame yet
            return None
        sim_t = float(slot["meta"][S_SIM_TIME])
        return slot, sim_t, (sim_t - prev_sim) if prev_sim is not None else 0.0

    def _await_world(self) -> bool:
        """Both loops park here until the host publishes; False → don't run."""
        t0 = time.time()
        while not self.ring.ready():
            if self.stop_event.is_set():
                return False
            if self.proc.poll() is not None:
                self.error = "world process died on start"
                return False
            # 60 с: на старте хост поднимает мир, машину и камеры, под нагрузкой это долго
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
                fresh = self._fresh(prev_seq, prev_sim)               # тело кадра не смотрит: тонкий ход — мета
                if fresh is None:
                    continue
                slot, sim_t, dt = fresh
                prev_sim = sim_t; prev_seq = slot["seq"]
                hits_head, crashed, crash_speed, kinds = self.ring.hits_since(hits_head)
                trace = self.rt.feed_video_frame(
                    None,
                    depth_law=self.ring.depth_law(slot["meta"]),   # тело и поза глаза — из меты кадра
                    crashed=crashed, crash_speed=crash_speed,
                    below=bool(kinds & HIT_KERB),                  # боль снизу — толчок колёс о край земли
                    dt=dt)
                self._thin_seq = int(slot["seq"])          # тело прочувствовало этот кадр
                m = trace["motor"]                          # тонкий ход всегда несёт команду (`_motor_emit`)
                steer, throttle = float(m["steer"]), float(m["throttle"])
                self.ring.write_motor(steer, throttle, float(m["neck"]))   # ZOH — world holds it until the next
                _vs = self.rt._video_stream
                fov = _vs._last_fovea if _vs is not None else None
                if fov:                                  # the thin-owned gaze rides to the host painter
                    self.ring.write_fovea(fov["cx"], fov["cy"], fov["r"])
                self._tick_done(self.last_frame, None)    # показ — кадр, который смотрел глаз (парво)
                self.sim_time = sim_t
                # часы субстрата — время мира: поле веры проходит прожитое миром время, у мысли, тела и глаза одни часы
                self.rt.live(dt)
        except Exception as e:                     # surface in /state — a dead loop must be visible
            self._fail(e)
        finally:
            self.stop_event.set()                  # the parvo worker exits before the ring unmaps
            pt = self._parvo_thread
            if pt is not None and pt.is_alive():
                pt.join(timeout=3.0)
            self.rt._parvo_owns_scan = False       # perception goes back to the thin path with the run, not with the worker
            self._shutdown_world()

    # ── the PARVO worker — full perception beside the wheel, publishes held state ──
    def _parvo_loop(self) -> None:
        try:
            if not self._await_world():
                return
            prev_seq = -1
            prev_sim = None
            while not self.stop_event.is_set():
                fresh = self._fresh(prev_seq, prev_sim)               # кадры — у пары ниже
                if fresh is None:
                    continue
                slot, sim_t, dt = fresh
                prev_sim = sim_t; prev_seq = slot["seq"]
                frame = None
                frame_right = None
                law = self.ring.depth_law(slot["meta"])       # тело и поза глаза — из меты кадра
                # пара этого тика (self-consistent stereo pair, same pose): хост пишет её сразу за метой, глаз её
                #   дожидается; в мире, что ждёт глаз, — без копии (слот пары перепишется лишь через тик после следующего)
                pair = self.ring.latest_right(slot["seq"] - 1, not self.waits)
                while pair is None and not self.stop_event.is_set():
                    time.sleep(0.001)
                    pair = self.ring.latest_right(slot["seq"] - 1, not self.waits)
                if pair is None:
                    break
                frame, frame_right = pair["left"], pair["right"]
                law["t"] = float(pair["sim_time"])       # время мира — у пары, которую сравнит глаз
                self.last_frame = frame                  # показ — кадр, который смотрит глаз
                if self.waits:
                    # мир судьи ждёт: глаз берёт кадр, когда тело его прочувствовало (ни один не пропущен); мир рендерит
                    #   следующий, пока глаз смотрит этот
                    while not self.stop_event.is_set() and self._thin_seq < slot["seq"]:
                        time.sleep(0.001)
                    self.ring.mark_taken(slot["seq"])
                _ptr = self.rt.feed_video_frame(
                    frame, frame_right=frame_right,
                    depth_law=law,
                    dt=dt, parvo=True)
                if isinstance(_ptr, dict) and _ptr.get("paired") is not None:
                    self.paired = bool(_ptr["paired"])       # пара — свойство входа, читается здесь
                # темпа у парво нет: миг стоит столько, сколько стоит, следующая свежая пара берётся сразу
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
            # CARLA needs the longer grace: its host must restore async settings over RPC before
            # dying — a kill mid-cleanup leaves the whole simulator frozen in sync mode
            self.proc.wait(timeout=8.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                swallowed()
        try:
            # глаз читал пару на месте (мир, что ждёт глаз): кадры показа и память глаза — виды общей памяти, их отпускают
            #   прежде, чем блок закроется
            self.last_frame = None
            self.rt.vision._memo = None
            self.ring.close()
            import gc
            gc.collect()                           # drop numpy views before unmapping
            self.shm.close()
            try:
                self.shm.unlink()
            except Exception:
                swallowed()
        except BufferError:
            swallowed()                                   # a straggler view — the block dies with the process


class ReplayRun(_RunBase):
    """Запись как источник — та же пара, что у симулятора, снятая заранее.

    Чем кормить глаз, решает запись (`Recording.feed_kwargs`: пара, закон источника). Запись без
    правого кадра отказывается громко при старте: без пары умирают только дальность и сведение, и моно не
    выглядит сломанным. Кадр идёт так же, как у судьи записи (`scripts/lived_record_probe`): каналы записи — в
    тело (`Recording.drive`), кадр — шагом мира парво (`parvo=True`), шаг — `Recording.dt`. Руля у записи нет:
    парво возвращается до `_motor_emit`, и `motor` стоит на нуле.
    """

    def __init__(self, rt, name: "str | None" = None, loop: bool = True, n: "int | None" = None):
        self._init_readout(rt)
        from utils.recording import open_set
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
        self._start_with_sidecar(parvo_owns_scan=True)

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
                fk = rec.feed_kwargs(i)              # чем кормить, решает запись
                vs = self.rt._video_stream            # тело рождается первым кадром — каналы записи со второго
                if vs is not None:
                    rec.drive(vs.body, i)
                frame = rec.frame(i)
                tr = self.rt.feed_video_frame(frame, frame_right=fk["frame_right"], depth_law=fk["law"],
                                              dt=rec.dt, parvo=True)
                self.rt.live(rec.dt)                  # часы — время записи
                self.paired = bool(tr["paired"])
                self.i += 1
                self._tick_done(frame, rec.dt)       # uint8 как снят — показ кодирует его сбоку
                self.stop_event.wait(max(0.0, rec.dt - (time.perf_counter() - t0)))   # темп — шаг записи, стенкой
        except Exception as e:                              # причина уходит в /state, а не в лог
            self._fail(e)
        finally:
            self.rt._parvo_owns_scan = False


class StereoCamRun(_RunBase):
    """Живая стереопара — третий источник того же входа. Пару открывает сервер, не браузер: одна сборка
    и одна правда о том, какая половина кадра — левый глаз.

    Геометрия — из калибровки камеры (`cam.law`: поле зрения `2·atan(w / 2f)`, база `|T|`); от поля зависит
    перевод пикселя в угол, то есть вся дальность. Нет камеры, пары или калибровки — громкий отказ, не умолчание.
    """

    def __init__(self, rt, index: "int | None" = None, width: int = 2560, height: int = 720):
        self._init_readout(rt)
        try:
            from process.stereo_camera import StereoCamera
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
        self.law = self.cam.law                    # закон источника — из калибровки самой камеры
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
        """Темп — кадры самой камеры (`cam.read` ждёт следующую пару); время мира — время их прихода."""
        try:
            t_prev = None
            while not self.stop_event.is_set():
                left, right = self.cam.read()
                t_now = time.time()
                if left is None or right is None:
                    # потерянный кадр: одноглазым тик не идёт, но и падать из-за пропуска незачем
                    continue
                dt = (t_now - t_prev) if t_prev is not None else 0.0
                t_prev = t_now
                tr = self.rt.feed_video_frame(left, frame_right=right, depth_law=self.law, dt=dt)
                self.rt.live(dt)                  # часы — время кадров камеры
                if tr.get("paired") is not None:
                    self.paired = bool(tr["paired"])
                self._tick_done(np.asarray(left, dtype=np.uint8), dt)
        except Exception as e:
            self._fail(e)
