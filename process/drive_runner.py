"""Drive loops — the live world, a record, a stereo camera; one substrate, one input (two eyes).

FreeRun (the LIVE shape) — CARLA runs in its OWN process (process/carla_host): physics steps in sync mode,
the body's two eyes land in a shared-memory ring, the last motor command is held between decisions
(zero-order hold). TWO substrate threads sample it — magno/parvo parallel, like a brain: the thin sampler
is the body and the wheel (its senses every ~60 ms, never waits for recognition); the parvo worker runs the
whole perception — the world step, the gaze, one fixation — on ONE paired frame, takes the next fresh pair as
soon as it is done (no pace of its own, 09-11) and publishes the held state the wheel steers by. Viewer FPS, the steering rate and the recognition rate are all DECOUPLED
(Igor's principle: «FPS зрителя ≠ частота решений») — frames wait for nobody, motor latency is real. The JUDGE'S
world waits (`world_kw["waits"]`, 09-11, Igor: «иначе получается меряют разное»): the next tick is rendered after the
eye took the last frame, the body felt it and recognition took the last moment — every frame is seen, a world step
is one frame, and what the substrate lives does not depend on how fast the computer is.
ReplayRun — a record as the source (the same pair, captured earlier). StereoCamRun — the physical pair.
⊗ DriveRun (lockstep over an in-process MetaDrive world) is gone with MetaDrive (09-10, Igor).
"""
from __future__ import annotations

from adapters.eye import SHARP_CAM
from process.carla_host import CARLA_BASELINE_M as _CARLA_BASELINE_M
import numpy as np
import threading
import time
from utils.swallow import swallowed

#: кадр камеры тела — 16:9, как у записи (`media/carla_full`: 1024×576)
_FRAME_ASPECT = (16, 9)
#: ⊙ ШАГ ДЛИННЕЕ ЭТОГО — ЗАМИНКА ХОСТА, А НЕ ШАГ МИРА: столько тело и получает (прежде — 4 × темп парво
#:   0.18 с; темпа у парво больше нет, 09-11)
_STALL_S = 0.72


# ── the POV JPEG path, shared by both runners ────────────────────────────────

def _pov_jpeg(rt, frame, scale: int = 1, quality: int = 72) -> "bytes | None":
    """A POV frame as JPEG with ONLY the fovea focus ring — the field's waves (isochrones,
    trajectory, mover ghosts, blocked veil) moved to the «как понимает» isometric panel (Igor
    2026-07-05), so the picture shows just what the eye SEES plus WHERE it looks. Display-side only."""
    if frame is None:
        return None
    try:
        import io as _io
        from PIL import Image as _PImg, ImageDraw as _ImageDraw
        vs = rt._video_stream
        img = _PImg.fromarray(frame)
        if scale > 1:
            img = img.resize((img.width * scale, img.height * scale), _PImg.BILINEAR)
        d = _ImageDraw.Draw(img)
        fov = vs._last_fovea if vs is not None else None
        if fov:                                        # the round high-acuity focus, baked into the frame
            cx, cy = float(fov["cx"]) * img.width, float(fov["cy"]) * img.height
            r = float(fov["r"]) * min(img.width, img.height)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 224, 138), width=2)
        buf = _io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        return buf.getvalue()
    except Exception:
        return None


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
                swallowed()
        time.sleep(run._sidecar_dt)


class _RunBase:
    """The readout surface both runners share — /state, frame.jpg, the sidecar contract."""
    _sidecar_dt = 0.10          # ~10fps encode while watched — the loop lives elsewhere (free-run)
    ring = None                 # кольцо кадров хоста — есть только у живого прогона (FreeRun)

    def _init_readout(self, rt) -> None:
        self.rt = rt
        self._torch_threads_prev = None                  # снимок потоков torch на время сессии CARLA
        self._last_meta = None                           # последняя телеметрия шага мира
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
        # ⊙ ПАРА — СВОЙСТВО ВХОДА, А НЕ ИСТОЧНИКА, поэтому лежит на общей поверхности чтения:
        #   спрашивать «есть ли пара» надо одинаково у камеры, симулятора и записи. None — глаз
        #   ещё не смотрел (толстого тика не было), и это НЕ «нет пары».
        self.paired: "bool | None" = None
        self.error: "str | None" = None

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    def jpeg_frame(self, scale: int = 1, quality: int = 72) -> "bytes | None":
        return _pov_jpeg(self.rt, self.last_frame, scale, quality)

    def _state_common(self, with_pov: bool) -> dict:
        out = {
            "running": self.running, "error": self.error,
            "frames": self.frames, "sim_time": round(self.sim_time, 1),
            "proc_ms": round((self.proc_ema or 0.0) * 1000, 1),
            "proc_thick_ms": round((self.proc_thick_ema or 0.0) * 1000, 1),
            "motor": {"steer": round(self.motor["steer"], 3), "throttle": round(self.motor["throttle"], 3)},
            "paired": self.paired,
            # ⊙ ТЕМП ЕСТЬ СВОЙСТВО ПРОГОНА, а не симулятора: у записи и камеры он такой же вопрос
            #   («сколько решений в секунду»), и считается из того же сглаженного времени тика.
            "wall_hz": round(1.0 / self.proc_ema, 2) if self.proc_ema else 0.0,
        }
        vs = self.rt._video_stream
        fov = vs._last_fovea if vs is not None else None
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
                swallowed()
        return out


class FreeRun(_RunBase):
    """The live drive session: CARLA free-runs in process/carla_host (sync mode, the body's two eyes into a
    shared ring, ZOH motor). TWO substrate threads sample it — magno/parvo as parallel paths, like a brain:
    the SAMPLER ticks thin every thin_dt (the body's senses + the wheel; it never waits for recognition),
    the PARVO WORKER runs the whole perception — the world step, the gaze, one fixation, on ONE paired
    frame — takes the next fresh pair as soon as it is done, and publishes held state (field, tracker,
    windows) the thin ticks steer by. stop() lowers
    the ctrl flag; the host also dies on its own if our heartbeat goes stale (orphan protection). The judge's
    world waits for the eye instead of free-running (`world_kw["waits"]`, 09-11)."""

    def __init__(self, rt, thin_dt: float = 0.06,
                 duration_s: "float | None" = None, eyes: bool = True,
                 world_kw: "dict | None" = None, fps: float = 20.0,
                 w: int = SHARP_CAM[0], h: int = SHARP_CAM[0] * _FRAME_ASPECT[1] // _FRAME_ASPECT[0]):
        self._init_readout(rt)
        self.eyes = bool(eyes)
        self.thin_dt = float(thin_dt) if thin_dt else 0.06
        self.duration_s = float(duration_s) if duration_s else None
        self.world_fps = 0.0
        self.parvo_hz = 0.0
        self._thin_gap_max = 0.0            # decaying max of thin-to-thin gaps — the decoupling proof
        self._parvo_thread: "threading.Thread | None" = None
        # ⊙ КОНВЕЙЕР (09-11): быстрый путь кладёт миг в ящик, поток узнавания берёт самый свежий
        self._slow_thread: "threading.Thread | None" = None
        self._mailbox = threading.Lock()                 # ящик на один миг — не замок органа
        self._moment = None
        self._moment_ev = threading.Event()
        self.slow_hz = 0.0
        self.skipped = 0                                 # мигов, которые узнавание не застало
        self.recognised = 0                              # мигов, которые узнавание прошло
        # ⊙ МИР СУДЬИ ЖДЁТ (09-11): кадр рендерится, когда глаз взял прошлый; тело прочувствует кадр прежде, чем
        #   глаз на нём шагнёт, — номер последнего прочувствованного кадра держит тонкий путь
        self.waits = bool((world_kw or {}).get("waits"))
        self._thin_seq = -1
        # ── shared ring + the world process ──
        import json
        import secrets
        import subprocess
        from multiprocessing import shared_memory
        from pathlib import Path
        from process.drive_host import DriveRing
        layout = DriveRing(None, w=w, h=h, K=4, eyes=self.eyes)
        name = f"baddle_drive_{secrets.token_hex(4)}"
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=layout.total_bytes)
        self.ring = DriveRing(self.shm, w=w, h=h, K=4, eyes=self.eyes)
        # ⊙ КАДР ЖИВОГО МИРА — КАМЕРА ТЕЛА (09-10): `SHARP_CAM` (1024 при 90°) в кадре записи 16:9. ⊗ Прежде
        #   живой мир отдавал глазу 256×144 («разрешение безразлично» — довод тракта Ψ): фовея 1.44° была в
        #   4 пикселя, пара различала глубину лишь до ~30 м, и ход тела читался 0.42…0.62 истины (на камере
        #   тела — 0.81…0.96, `lived_judge_probe` Ⓓ).
        cfg = {"w": w, "h": h, "eyes": self.eyes, "fps": float(fps), "waits": self.waits}
        for k in ("spawn", "carla_port"):
            if world_kw and world_kw.get(k) is not None:
                cfg[k] = world_kw[k]
        # subprocess, NOT multiprocessing: a spawn child re-imports the parent's __main__ (the whole Flask
        # server). CARLA UE5 0.10 lives on its OWN interpreter (.venv-carla10, py3.12 — the carla wheel's
        # ABI); the host module speaks the same ring contract (process/drive_host). ⊗ The numpy/MetaDrive
        # host is gone (09-10).
        root = Path(__file__).resolve().parent.parent
        self.engine = "carla10"
        pyexe = root / ".venv-carla10" / "Scripts" / "python.exe"
        if not pyexe.exists():
            raise RuntimeError("the live world needs .venv-carla10 (py3.12 + the carla wheel)")
        # UE at Low quality is CPU-BOUND (sync tick + sensor encode); our torch conv defaults to EVERY core
        # and the parvo tick starved the engine's tick loop — client timeouts, the world died (Igor watched
        # it in Task Manager, 2026-07-09). While a CARLA session lives, the math yields cores.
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
        # ⊙ ПЕРЦЕПЦИЯ ПРИНАДЛЕЖИТ ПАРВО-ПОТОКУ, ПОКА ОН ЖИВ. Тонкий тик — взгляд и руль; скан с
        #   ПАРОЙ идёт здесь. Мерено 09-02 на живой CARLA: тонкий тик сканировал МОНО-кадр (23 скана
        #   без правого против 12 с парой), и два потока ходили по одним органам разом —
        #   `dictionary changed size during iteration`, парво умирал, а руль ехал дальше на
        #   удержанном. Флаг есть состояние ПРОГОНА (есть ли второй поток), а не ручка органа.
        self.rt._parvo_owns_scan = True
        # ⊙⊙ КОНВЕЙЕР (09-11, Игорь: «быстрое зрение берёт следующее, как только обработает, медленное берёт самое
        #   свежее быстрое, когда тоже отработает своё; медленным должно быть только узнавание»). Парво — глаз, шаг
        #   мира, взгляд, вещь по непрерывности; поток узнавания — место, что это, ядро, эпизоды. Мерено до стройки
        #   (живой Ⓓ 09-11, миг целиком в парво): узнавание дорожало с памятью, и шаг мира вырос 0.10 → 0.20 с за
        #   семь минут, путь тела 0.89 → 0.66.
        self.rt._stream().recognise = self._offer
        self._slow_thread = threading.Thread(target=self._slow_loop, name="baddle-recognise", daemon=True)
        self._slow_thread.start()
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
        try:
            self.rt.release_self_motion()      # engine hum off — hand the ear back at full gain
        except Exception:
            swallowed()

    def _await_world(self) -> bool:
        """Both loops park here until the host publishes (numpy import ~1s). False → don't run."""
        t0 = time.time()
        while not self.ring.ready():
            if self.stop_event.is_set():
                return False
            if self.proc.poll() is not None:
                self.error = "world process died on start"
                return False
            # ⊙ 60 с, а не 20: хост платит на старте мир, машину и камеры, и под нагрузкой (второй
            #   прогон рядом) 20 с не хватало — «мир не поднялся» читалось как вердикт об органе (09-02).
            if time.time() - t0 > 60.0:
                self.error = "world process not ready in 60s"
                return False
            time.sleep(0.05)
        return True

    # ── the MAGNO sampler — thin ticks only, never waits for recognition ────
    def _loop(self) -> None:
        from process.drive_host import H_FPS_EMA, S_SIM_TIME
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
                if self.waits and self._parvo_thread is not None and not self._parvo_thread.is_alive():
                    self.error = self.error or "parvo gone — the waiting world has no eye to wait for"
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
                dt = min(max(dt, 0.25 * self.thin_dt), _STALL_S)
                prev_sim = sim_t; prev_seq = slot["seq"]
                hits_head, crashed, crash_speed, crash_kinds = self.ring.hits_since(hits_head)
                trace = self.rt.feed_video_frame(
                    slot["retina"],
                    depth_law=self.ring.depth_law(slot["meta"]),   # ⊙ поза глаза — из меты КАДРА
                    crashed=crashed, crash_speed=crash_speed, crash_kinds=crash_kinds,
                    dt=dt)
                self._thin_seq = int(slot["seq"])          # тело прочувствовало этот кадр
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
                look = float(m.get("look", 0.0))
                # ⊗⊗⊗⊗ ЗАДНИЙ ХОД КОЛЬЦЕВОГО ПУТИ СНЕСЁН ТЕМ ЖЕ ЗАМЕРОМ, ЧТО И ВНУТРИПРОЦЕССНЫЙ:
                # вход по `_last_field.block == "geometry"`, а поля нет с 08-25 — ветвь не
                # исполнялась ни разу, и внутри неё жил второй дефект (импорт несуществующего
                # `R_MIN_U`, то есть `ImportError` ровно в тот миг, когда задний ход понадобится).
                # Мёртвый код не просто лежит — он ПРЯЧЕТ в себе следующий дефект.
                self.ring.write_motor(steer, throttle, look=look)   # ZOH — world holds it until the next
                self.motor = {"steer": steer, "throttle": throttle}
                _vs = self.rt._video_stream
                fov = _vs._last_fovea if _vs is not None else None
                if fov:                                  # the thin-owned gaze rides to the host painter
                    self.ring.write_fovea(fov["cx"], fov["cy"], fov["r"])
                self.last_frame = slot["retina"]
                self._last_meta = slot["meta"]
                self._frame_seq += 1
                self.frames += 1
                self.sim_time = sim_t
                proc = time.perf_counter() - t_tick
                self.proc_ema = proc if self.proc_ema is None else self.proc_ema * 0.9 + proc * 0.1
                self.world_fps = float(self.ring.header[H_FPS_EMA])
                # pace to the NEXT thin decision; a slow tick just shifts the phase (no burst). ⊙ Мир судьи ждёт
                #   глаз, а глаз ждёт тело (09-11): там темпа у тонкого нет — кадр чувствуется, как только пришёл
                if not self.waits:
                    next_t = max(next_t + self.thin_dt, time.perf_counter())
                    delay = next_t - time.perf_counter()
                    if delay > 0:
                        self.stop_event.wait(delay)
        except Exception as e:                     # surface in /state — a dead loop must be visible
            import traceback as _tb
            self.error = f"{type(e).__name__}: {e}"
            self.error_tb = _tb.format_exc()       # ⊙окно: …and WHERE — frames, not a message; читает `source_pair_probe`
        finally:
            self.stop_event.set()                  # the parvo worker exits before the ring unmaps
            pt = self._parvo_thread
            if pt is not None and pt.is_alive():
                pt.join(timeout=3.0)
            st = self._slow_thread
            if st is not None and st.is_alive():
                st.join(timeout=3.0)
            # без конвейера узнавание снова идёт подряд, и быстрый путь читает ядро сам
            self.rt._stream().recognise = self.rt.recognise_moment
            self.rt._expect_snap = None
            self._shutdown_world()

    # ── the PARVO worker — full perception beside the wheel, publishes held state ──
    def _parvo_loop(self) -> None:
        from process.drive_host import S_SIM_TIME
        try:
            if not self._await_world():
                return
            prev_seq = -1
            prev_sim = None
            prev_t = None
            while not self.stop_event.is_set():
                slot = self.ring.latest()
                if slot is None or slot["seq"] == prev_seq:
                    time.sleep(0.004)
                    continue
                t_tick = time.perf_counter()
                sim_t = float(slot["meta"][S_SIM_TIME])
                dt = (sim_t - prev_sim) if prev_sim is not None else self.thin_dt
                dt = min(max(dt, 0.25 * self.thin_dt), _STALL_S)
                prev_sim = sim_t; prev_seq = slot["seq"]
                frame = slot["retina"]
                frame_right = None
                law = self.ring.depth_law(slot["meta"])       # ⊙ поза глаза — из меты КАДРА
                if self.eyes:
                    pair = self.ring.latest_right()   # a self-consistent stereo pair (same pose)
                    # ⊙ в мире судьи пара — ЭТОГО тика: хост пишет её сразу за кадром, и глаз её дожидается
                    while (self.waits and not self.stop_event.is_set()
                           and (pair is None or pair["seq"] < slot["seq"])):
                        time.sleep(0.001)
                        pair = self.ring.latest_right()
                    if pair is not None:
                        frame, frame_right = pair["left"], pair["right"]
                        law["t"] = float(pair["sim_time"])   # ⊙ время мира — у пары, которую сравнит глаз
                if self.waits:
                    # ⊙ МИР СУДЬИ ЖДЁТ (09-11): глаз берёт кадр, когда тело его прочувствовало (одни часы) и узнавание
                    #   взяло прошлый миг (ни один не пропущен), — тогда мир рендерит следующий, пока глаз смотрит этот
                    while not self.stop_event.is_set() and (self._thin_seq < slot["seq"] or self._moment is not None):
                        time.sleep(0.001)
                    self.ring.mark_taken(slot["seq"])
                # ⊗⊗⊗⊗ ЗДЕСЬ ТОЛСТЫЙ ТИК ПАДАЛ НА ПЕРВОМ ЖЕ КАДРЕ, И ПАДАЛ МОЛЧА С 08-25.
                # `depth` снят из сигнатуры 08-18 («дарёной дальности в тракте нет»), `nav` — 08-25
                # (`674be854`, тем же коммитом, который переписал ЭТУ строку и оставил в ней оба).
                # Связывание не проходило ⇒ `TypeError` на первой итерации ⇒ поток восприятия умирал,
                # исключение уходило в `self.error`, а руль продолжал ехать на УСТАРЕВШЕМ held-состоянии.
                # ⊙ Мерено связыванием с живым классом, а не чтением: `inspect.signature(...).bind`.
                # ⚠ Это НЕ мёртвый провод (провод был на месте) и не пойман ни одним гейтом: у
                # `wiring` нет вопроса «свяжется ли вызов с сигнатурой», а `except Exception` съедал
                # ответ. Прибор заведён: `scripts/bind_probe.py`.
                _ptr = self.rt.feed_video_frame(
                    frame, frame_right=frame_right,
                    depth_law=law,
                    dt=dt, parvo=True)
                if isinstance(_ptr, dict) and _ptr.get("paired") is not None:
                    self.paired = bool(_ptr["paired"])       # ⊙ пара — свойство ВХОДА, читается здесь
                # ⊗⊗ ЗДЕСЬ СТОЯЛ `skip_recall=True`, И ОН БЫЛ МЁРТВЫМ АРГУМЕНТОМ НА ВСЕХ ТРЁХ
                # ЕЗДОВЫХ ВЫЗОВАХ. Читался он как «во время езды отзыв выключен», то есть как
                # утверждение о ВОСПРИЯТИИ; на деле его гейты стоя́т НИЖЕ двух ранних возвратов
                # (`if parvo: return` ⊕ `if not ui: return`) и достижимы только при `ui=True`,
                # чего ни один ездовой путь не передаёт. А гейтят они два ВИДА — `memory_thumbs`
                # (PNG ⊕ реконструкция на кадр) и `scene_recall` (мозаика скана), — у которых в
                # самом коде написано «a UI view, not perception».
                # ⇒ ИМЯ ОПЕРЕЖАЛО МЕХАНИЗМ: выключателя восприятия здесь не было никогда, был
                # флажок ЗРИТЕЛЯ, и живёт он там, где зритель есть — в браузерном маршруте.
                proc = time.perf_counter() - t_tick
                self.proc_thick_ema = (proc if self.proc_thick_ema is None
                                       else self.proc_thick_ema * 0.8 + proc * 0.2)
                # ⊙ ТЕМПА У ПАРВО НЕТ (09-11, Игорь: «быстрое берёт следующее, как только обработает»): миг стоит
                #   столько, сколько стоит, и следующая свежая пара берётся сразу; руль наверху не ждёт никогда.
                #   ⊗ Прежде парво ждал 0.18 с между мигами — при миге ~0.1 с это держало бы его на 5.5 Гц.
                if prev_t is not None:
                    self.parvo_hz = 1.0 / max(t_tick - prev_t, 1e-6)
                prev_t = t_tick
        except Exception as e:
            import traceback as _tb
            self.error = f"parvo: {type(e).__name__}: {e}"   # the wheel keeps steering on held state
            self.error_tb = _tb.format_exc()       # ⊙окно: читает `source_pair_probe`
        finally:
            self.rt._parvo_owns_scan = False

    # ── the RECOGNITION worker — the slow half of the conveyor ──
    def _offer(self, m: dict) -> None:
        """МИГ БЫСТРОГО ПУТИ → УЗНАВАНИЮ: берётся самый свежий, пропущенные не ждут. Событие мира и разрыв
        пропущенного мига переходят в следующий (защёлка): место кончается событием, даже если узнавание его не
        застало. Памятность — нет: миг памятен своим содержимым, а виды пропущенного мига узнавание не увидит."""
        with self._mailbox:
            old = self._moment
            if old is not None:
                m["event_since"] = bool(m["event_since"] or old["event_since"])
                m["cut_since"] = bool(m["cut_since"] or old["cut_since"])
                self.skipped += 1
            self._moment = m
        self._moment_ev.set()

    def _slow_loop(self) -> None:
        """УЗНАВАНИЕ — второй поток конвейера: берёт самый свежий миг, как только кончил прошлый, узнаёт его
        (`Runtime.recognise_moment`) и выкладывает быстрому пути снимок ожидания (`_expect_snap`): по ядру, которое
        пишет узнавание, быстрый путь не ходит."""
        prev_t = None
        while not self.stop_event.is_set():
            if not self._moment_ev.wait(0.1):
                continue
            with self._mailbox:
                m, self._moment = self._moment, None
                self._moment_ev.clear()
            if m is None:
                continue
            t_tick = time.perf_counter()
            try:
                self.rt.recognise_moment(m)
                self.rt._expect_snap = self.rt._expect_now()
                self.recognised += 1
            except Exception as e:                 # узнавание упало — глаз и руль живут дальше, причина наружу
                import traceback as _tb
                self.error = f"recognise: {type(e).__name__}: {e}"
                self.error_tb = _tb.format_exc()   # ⊙окно: читает `source_pair_probe`
            if prev_t is not None:
                self.slow_hz = 1.0 / max(t_tick - prev_t, 1e-6)
            prev_t = t_tick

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

    # ── readout ──────────────────────────────────────────────────────────────
    def state(self, with_pov: bool = True) -> dict:
        out = self._state_common(with_pov)
        proc = self.proc_ema or 0.0
        vs = self.rt._video_stream
        from process.drive_host import H_JPEG_FPS
        out.update({
            "mode": "free_run",
            "engine": "carla10",
            "autonomous": bool(getattr(self, "autonomous", False)),   # substrate's own ride — viewer won't auto-attach
            "wall_hz": round(1.0 / max(proc, self.thin_dt), 2) if proc else 0.0,
            "thin_dt": self.thin_dt,
            "parvo_hz": round(self.parvo_hz, 2),
            "slow_hz": round(self.slow_hz, 2), "skipped": self.skipped, "recognised": self.recognised,
            "waits": self.waits,
            "thin_gap_max_ms": round(self._thin_gap_max * 1000, 1),
            "eyes": self.eyes,
            "world_fps": round(self.world_fps, 1),
            "viewer_fps": round(float(self.ring.header[H_JPEG_FPS]), 1) if self.ring.header is not None else 0.0,
        })
        meta = self._last_meta
        if meta is not None:
            out["telemetry"] = self.ring.telemetry(meta)
        return out


class ReplayRun(_RunBase):
    """ЗАПИСЬ КАК ИСТОЧНИК — та же пара, что у симулятора, только снятая заранее.

    ⊙⊙ ИСТОЧНИК ЕСТЬ РЕАЛИЗАЦИЯ ОДНОГО КОНТРАКТА, А НЕ ОТДЕЛЬНЫЙ ВИД ВХОДА. Вход глаза — ДВА
    кадра; откуда они пришли (симулятор, стереокамера, запись), органу знать не нужно и не дано.
    Поэтому здесь нет ни одного своего решения о том, ЧЕМ кормить: всё берётся у самой записи
    (`Recording.feed_kwargs`), которая уже выбирает пару, широкий кадр и закон источника.

    ⊗⊗ И ОТКАЗ ГРОМКИЙ, А НЕ ТИХИЙ. Запись без правого кадра источником НЕ ЯВЛЯЕТСЯ: у глаза без
    пары умирают ровно два чтения — дальность (`nan`) и сведение (ноль), — а личность, слот,
    заметность и цвет продолжают работать, то есть моно НЕ ВЫГЛЯДИТ сломанным. Молча принять такую
    запись значило бы отдать наружу тихо покалеченный тракт. Поэтому — исключение при старте.
    """

    def __init__(self, rt, name: "str | None" = None, frame_dt: float = 0.18,
                 loop: bool = True, n: "int | None" = None):
        self._init_readout(rt)
        from utils.recording import open_set
        self.name = name or "carla_full"
        self.rec = open_set(self.name, n)
        if self.rec is None:
            raise FileNotFoundError(f"записи «{self.name}» нет в media/")
        if not self.rec.has_right:
            raise ValueError(f"запись «{self.name}» БЕЗ ПАРЫ — источником не является: "
                             "вход глаза есть два кадра, без правого нет ни дальности, ни сведения")
        self.frame_dt = float(frame_dt)
        self.loop = bool(loop)
        self.i = 0

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        threading.Thread(target=_pov_sidecar, args=(self,), daemon=True).start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=join_timeout)

    def _loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                if self.i >= self.rec.n:
                    if not self.loop:
                        break
                    self.i = 0
                t0 = time.time()
                # ⊙ ВЫБОР «ЧЕМ КОРМИТЬ» ПРИНАДЛЕЖИТ ЗАПИСИ. `gift_depth` — её собственное
                #   свидетельство о том, что даровой глубины она НЕ даёт; в тракт он не идёт.
                fk = {k: v for k, v in self.rec.feed_kwargs(self.i).items() if k != "gift_depth"}
                frame = self.rec.frame(self.i)
                tr = self.rt.feed_video_frame(
                    frame, frame_right=fk.get("frame_right"), depth_law=fk.get("law"),
                    frame_wide=fk.get("frame_wide"),
                    dt=self.frame_dt)
                m = tr.get("motor") or {}
                if m:
                    self.motor = {"steer": float(m.get("steer", 0.0)),
                                  "throttle": float(m.get("throttle", 0.0))}
                # ⊗⊗ ПОКАЗУ НУЖНЫ БАЙТЫ, А СУБСТРАТУ — ТО, ЧТО ДАЁТ ЗАПИСЬ. `Recording.frame`
                #    отдаёт float64 в диапазоне 0…255 (загрубление и передискретизация считаются
                #    в вещественных), а `Image.fromarray` такого не берёт — падал `TypeError`,
                #    `_pov_jpeg` глотал его и возвращал None, маршрут отвечал 404, и картинки
                #    «что видит» не было НИ ОДНОЙ при исправно идущем прогоне. Тракт кормится
                #    кадром КАК ЕСТЬ; в байты переводится только копия для показа.
                if tr.get("paired") is not None:
                    self.paired = bool(tr["paired"])
                self.last_frame = np.clip(frame, 0, 255).astype(np.uint8)
                self._frame_seq += 1
                self.frames += 1
                self.sim_time += self.frame_dt
                self.i += 1
                dt = time.time() - t0
                self.proc_ema = dt if self.proc_ema is None else 0.9 * self.proc_ema + 0.1 * dt
                if not tr.get("thin"):
                    self.proc_thick_ema = (dt if self.proc_thick_ema is None
                                           else 0.9 * self.proc_thick_ema + 0.1 * dt)
                time.sleep(max(0.0, self.frame_dt - dt))
        except Exception as e:                              # ⊙ причина уходит НАРУЖУ, а не в лог
            self.error = f"{type(e).__name__}: {e}"

    def state(self, with_pov: bool = True) -> dict:
        out = self._state_common(with_pov)
        out.update({"mode": "replay", "engine": "recording", "record": self.name,
                    "frame_dt": self.frame_dt, "i": self.i, "n": self.rec.n,
                    "loop": self.loop, "eyes": True})
        return out


class StereoCamRun(_RunBase):
    """ЖИВАЯ СТЕРЕОПАРА — третий источник того же одного входа.

    ⊙⊙ ПАРУ ОТКРЫВАЕТ СЕРВЕР, А НЕ БРАУЗЕР, и это не вкусовое: симулятор и запись УЖЕ отдают её
    отсюда, а глаз сводит её сам. Браузерный путь (два `getUserMedia`) завёл бы вторую сборку
    одного и того же — и вторую правду о том, какая половина кадра есть левый глаз.

    ⊙ ГЕОМЕТРИЯ ВЫВЕДЕНА ИЗ КАЛИБРОВКИ, А НЕ НАЗНАЧЕНА. Поле зрения считается из фокуса:
    `2·atan(w / 2f)` по родному размеру половины пары; база берётся как `|T|`. Врать константой
    здесь нельзя — от поля зависит перевод пикселя в угол, то есть ВСЯ дальность.
    ⚠ Без калибровки геометрии НЕТ, и придумывать её нечем: тогда отказ, а не умолчание.

    ⊗ ОТКАЗ ГРОМКИЙ ПО ТОЙ ЖЕ ПРИЧИНЕ, ЧТО У ЗАПИСИ: нет камеры, нет пары, нет калибровки —
    источником это не является, и молча отдать наружу одноглазый тракт нельзя.
    """

    def __init__(self, rt, index: "int | None" = None, frame_dt: float = 0.18,
                 width: int = 2560, height: int = 720):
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
        self.law = self._law_from_calibration()
        if self.law is None:
            self.cam.release()
            raise RuntimeError("пара есть, а КАЛИБРОВКИ нет — поле зрения вывести не из чего, "
                               "а назначить его значило бы соврать про всю дальность "
                               "(прогнать scripts/stereo_calib)")
        self.frame_dt = float(frame_dt)
        self.dropped = 0

    @staticmethod
    def _law_from_calibration() -> "dict | None":
        """Закон источника ИЗ КАЛИБРОВКИ: поле по фокусу, база по |T|. None — калибровки нет."""
        import math
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_calib.npz")
        if not os.path.exists(path):
            return None
        try:
            d = np.load(path)
            w = int(d["imsize"][0])
            fx = float(d["KL"][0, 0])
            fov = 2.0 * math.degrees(math.atan(w / (2.0 * max(fx, 1e-9))))
            return {"fov_deg": round(fov, 2),
                    "baseline_m": round(float(np.linalg.norm(d["T"])) / 1000.0, 4)}
        except Exception:
            return None

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        threading.Thread(target=_pov_sidecar, args=(self,), daemon=True).start()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=join_timeout)
        try:
            self.cam.release()
        except Exception:
            swallowed()

    def _loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                t0 = time.time()
                left, right = self.cam.read()
                if left is None or right is None:
                    # ⊙ ПОТЕРЯННЫЙ КАДР СЧИТАЕТСЯ, А НЕ ЗАМАЛЧИВАЕТСЯ: одноглазым тик не идёт,
                    #   потому что вход есть ПАРА, — но и падать из-за одного пропуска незачем.
                    self.dropped += 1
                    time.sleep(self.frame_dt)
                    continue
                tr = self.rt.feed_video_frame(left, frame_right=right,
                                              depth_law=self.law, dt=self.frame_dt)
                m = tr.get("motor") or {}
                if m:
                    self.motor = {"steer": float(m.get("steer", 0.0)),
                                  "throttle": float(m.get("throttle", 0.0))}
                if tr.get("paired") is not None:
                    self.paired = bool(tr["paired"])
                self.last_frame = np.asarray(left, dtype=np.uint8)
                self._frame_seq += 1
                self.frames += 1
                self.sim_time += self.frame_dt
                dt = time.time() - t0
                self.proc_ema = dt if self.proc_ema is None else 0.9 * self.proc_ema + 0.1 * dt
                if not tr.get("thin"):
                    self.proc_thick_ema = (dt if self.proc_thick_ema is None
                                           else 0.9 * self.proc_thick_ema + 0.1 * dt)
                time.sleep(max(0.0, self.frame_dt - dt))
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def state(self, with_pov: bool = True) -> dict:
        out = self._state_common(with_pov)
        out.update({"mode": "stereo_cam", "engine": "camera", "eyes": True,
                    "frame_dt": self.frame_dt, "dropped": self.dropped,
                    "fov_deg": self.law.get("fov_deg"), "baseline_m": self.law.get("baseline_m")})
        return out
