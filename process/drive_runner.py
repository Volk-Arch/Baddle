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

from process.carla_host import CARLA_BASELINE_M as _CARLA_BASELINE_M
import numpy as np
import threading
import time
from utils.swallow import swallowed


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
        vs = getattr(rt, "_video_stream", None)
        img = _PImg.fromarray(frame)
        if scale > 1:
            img = img.resize((img.width * scale, img.height * scale), _PImg.BILINEAR)
        d = _ImageDraw.Draw(img)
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
        vs = getattr(self.rt, "_video_stream", None)
        fov = getattr(vs, "_last_fovea", None) if vs is not None else None
        if fov:
            out["fovea"] = fov
        # the held VOLUME's words (voxel on the car): sectors × nearest mass × occlusion shadow.
        # to_m: CARLA declares 1u = VIEW_M/8 metres; the sandbox's units are its own.
        vd = getattr(vs, "_voxel_drive", None) if vs is not None else None
        if vd is not None:
            try:
                eng = getattr(self, "engine", None)          # FreeRun; DriveRun = sandbox
                if eng in ("carla", "carla10"):
                    from process.carla_host import VIEW_M as _VM
                    _to_m = _VM / 8.0
                else:
                    _to_m = 1.0
                out["voxel"] = vd.describe(to_m=_to_m)
            except Exception:
                swallowed()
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


class DriveRun(_RunBase):
    """Lockstep probe harness: one thread over (world, runtime), a FIXED frame_dt of sim time per
    frame, no pacing — sim outruns wall (~1.5-2×). Seeded runs are deterministic: the прожитый-опыт
    fast-forward (long runs fill action_log with lived corners/crashes) and every A/B probe."""

    def __init__(self, rt, world, frame_dt: float = 0.18,
                 duration_s: "float | None" = None,
                 thin_dt: "float | None" = 0.06, eyes: bool = True):
        # ⊗⊗⊗⊗ УМОЛЧАНИЕ ПЕРЕВЁРНУТО 08-12: раньше по умолчанию ехали на ДАРОВОЙ глубине —
        # «геометрия мира едет с каждым рендером даром». Приборы за день перевели на заработанную
        # (ездовых на даровой 0 из 26), а сам продакшен остался на подсказке мира: мы почистили
        # инструменты и оставили на ней ТО, ЧТО ИМИ МЕРЯЕТСЯ.
        # ⊙ Весь закон темпа читает глубину (`v_sight` → `v_plan` → `v_open` → педаль), а мир
        # подсказывает 384 м зрения там, где честная стереопара даёт ~19 ⇒ на даровой субстрат
        # живёт в мире, которого не заслужил.
        # ⚠ ЦЕНА НАЗВАНА И ПРИНЯТА: второй рендер на ТОЛСТЫЙ тик, ~189 мс (мерено `video_bus_probe`,
        # `panda3d.renderFrame`). Тонкий тик не платит — пара нужна только толстому.
        # eyes=False остаётся ручкой для того, кому нужен даровой канал (и для заднего вида, где
        # заработать не из чего вовсе: заднего стерео нет).
        self._init_readout(rt)
        self.eyes = bool(eyes)
        self.world = world
        self.frame_dt = float(frame_dt)
        # ⊙ ШАГ ЦИКЛА, А НЕ РИТМ ВОСПРИЯТИЯ. `thin_dt` задаёт, как часто крутится петля; ЧТО
        # тракт успевает на этом шаге, решает он сам достаточностью (08-26) и говорит в следе.
        # ⊗ `thick_every` снят вместе с последним расписанием у зовущего.
        self.thin_dt = float(thin_dt) if thin_dt else None
        self.duration_s = float(duration_s) if duration_s else None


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
        try:
            self.rt.release_self_motion()      # engine hum off — hand the ear back at full gain
        except Exception:
            swallowed()

    # ── the loop ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        steer, throttle, look = 0.0, 0.0, 0.0
        step_dt = self.thin_dt or self.frame_dt
        i = 0
        try:
            while not self.stop_event.is_set():
                if self.duration_s is not None and self.sim_time >= self.duration_s:
                    break
                t0 = time.perf_counter()
                # ⊗⊗⊗⊗ ЗАДНИЙ ХОД СНЕСЁН ЦЕЛИКОМ, И СНЕСЁН ПО СВОЕЙ ЖЕ ЗАПИСИ. Он входил по
                # `_last_field.block == "geometry"`, а `_last_field` не производит НИКТО с 08-25:
                # `block` был «none» во всех кадрах, `_reverse_left` не становился больше нуля
                # никогда, и вся ветвь — рендер назад, задняя тяга, рулёж задним полем — не
                # исполнялась ни разу. Здесь же лежали `block` и `stalled`, которые НИКТО не читал
                # даже внутри мертвеца. ⊘ Вопрос «свободно ли позади» вернётся этажом ВОЖДЕНИЯ,
                # вместе с полем проходимости из мод глаза; пустой сосуд с видом ответа дом не держит.
                # eyes mode: right eye first, so frame_hi/self.depth end up as the LEFT eye's after
                # the second render; depth is then EARNED by the organ on the thick tick (held
                # between — the real camera's cadence). Default: ground-truth depth EVERY tick (thin
                # included) — it rides the render for free, and the collision reflex is a thin-tick
                # citizen: it must see CURRENT depth while an obstacle closes.
                # ⊙ ВЗГЛЯД — ТРЕТИЙ АКТ, наравне с рулём и педалью, и исполняется ДО шага мира:
                # поза применяется сразу, а картинка приходит со следующим рендером.
                # ⊙ Стойка головы — ЧЕТВЁРТЫЙ, тем же порядком: она даёт БАЗУ следующей паре мигов.
                self.world.look(look, 0.0)
                self.world.step(step_dt, steer=steer, throttle=throttle)
                # ⊗ РАСПИСАНИЕ У ЗОВУЩЕГО СНЯТО. Второй глаз шёл `if (self.eyes and thick)` —
                # то же удержание, что держали пробы: осмысленное, пока тракту ГОВОРИЛИ `thin`,
                # и вредное с 08-26, когда он решает достаточностью и просит мерить почти
                # всегда. Пара глаз — анатомия, а не бюджет: она подаётся КАЖДЫЙ тик.
                right = self.world.render_right() if self.eyes else None
                frame = self.world.render()
                # ⊙ ПЕРИФЕРИЯ ДОХОДИТ ДО ТРАКТА. Была построена, включалась одной пробой и в
                # прод не подавалась вовсе — механизм есть, путь до него не доходит.
                _wide = (self.world.render_wide()[0]
                         if float(getattr(self.world, "wide_deg", 0.0)) > 0.0 else None)
                crashed, crash_speed, crash_kinds = self.world.take_hits()
                trace = self.rt.feed_video_frame(
                    frame, frame_right=right,     # the sandbox teacher layer (real camera: None)        # знаки/навигатор — дорога за пределами взгляда
                    depth_law=self.world.depth_law(),  # sensor contract (nearness law + design pace)
                    frame_wide=_wide,
                    wide_law=(self.world.wide_law() if _wide is not None else None),
                    crashed=crashed, crash_speed=crash_speed,
                    crash_kinds=crash_kinds,
                    offroad=bool(getattr(self.world, "offroad", False)),  # УРОВЕНЬ, не удар
                    dt=step_dt)
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0))
                throttle = float(m.get("throttle", 0.0))
                look = float(m.get("look", 0.0))
                self.motor = {"steer": steer, "throttle": throttle}
                # the viewer streams the CRISP render (render_scale×) — the substrate's retina frame
                # stays the small one; fovea coords are normalised, so the ring lands right anyway
                self.last_frame = self.world.frame_hi if self.world.frame_hi is not None else frame
                self._frame_seq += 1
                self.frames += 1
                self.sim_time += step_dt
                proc = time.perf_counter() - t0
                self.proc_ema = proc if self.proc_ema is None else self.proc_ema * 0.9 + proc * 0.1
                if not (isinstance(trace, dict) and trace.get("thin")):   # толщину говорит СЛЕД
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
            "thin_dt": self.thin_dt,
            "eyes": self.eyes,
            "telemetry": self.world.telemetry(),
        })
        return out


class FreeRun(_RunBase):
    """The live drive session: the world free-runs in process/drive_host (30fps into a shared ring,
    ZOH motor). TWO substrate threads sample it — magno/parvo as parallel paths, like a brain:
    the SAMPLER ticks thin every thin_dt (gaze + wheel; it never waits for recognition),
    the PARVO WORKER runs the full perception at ~frame_dt and publishes held state (field, tracker,
    windows) the thin ticks steer by. stop() lowers the ctrl flag; the host also dies on its own if
    our heartbeat goes stale (orphan protection)."""

    def __init__(self, rt, frame_dt: float = 0.18, thin_dt: float = 0.06,
                 duration_s: "float | None" = None, eyes: bool = True,   # ⊙ см. выше: даровая снята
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
        # ⊗ «track» больше не пробрасывается: нарисованная трасса была вещью песочницы
        for k in ("lights", "seed", "city", "spawn", "carla_port", "wall_at"):
            if world_kw and world_kw.get(k) is not None:
                cfg[k] = world_kw[k]
        # subprocess, NOT multiprocessing: a spawn child re-imports the parent's __main__ (the whole
        # Flask server); `-m process.drive_host` is born clean of the server. ⚠ NOT of torch: the world
        # is MetaDrive now, so the child pays panda3d + torch and ~10 s of engine start.
        # engine="carla10" — the SAME ring contract served by CARLA's UE5 (process/carla_host) on its
        # OWN interpreter (.venv-carla10, py3.12 — the carla wheel's ABI). The decoupling bought this:
        # the substrate cannot tell the sandbox from a AAA world.
        root = Path(__file__).resolve().parent.parent
        self.engine = str((world_kw or {}).get("engine") or "numpy")
        if self.engine in ("carla", "carla10"):
            # CARLA UE5 0.10 (.venv-carla10, CarlaUnreal.exe). UE4 0.9.16 (.venv-carla) was retired
            # 2026-07-16 — only the wheel's ABI home differed; the host module + API surface are one.
            venv = ".venv-carla10"
            pyexe = root / venv / "Scripts" / "python.exe"
            if not pyexe.exists():
                raise RuntimeError(f"engine={self.engine} needs {venv} (py3.12 + the carla wheel)")
            module = "process.carla_host"
            # ⊙⊙⊙ СТЕРЕО-ПОЛОСА ИЗ CARLA ЕСТЬ (07-30). Прежде здесь стояло жёсткое `eyes = False`
            # с пометкой «no stereo lane from CARLA yet» — теперь хост спавнит второй rgb со
            # смещением на базу и публикует пару, а потребитель ниже её уже читал и без правок.
            # ⇒ живой заезд перестаёт ехать на ДАРОВОЙ глубине, то есть на геометрии мира, которой
            # у настоящей машины нет. Умолчание оставляю прежним: включается конфигом, чтобы
            # переход был решением, а не побочным эффектом апдейта.
            self.eyes = bool((world_kw or {}).get("eyes", True))
            cfg["eyes"] = self.eyes
            # ⊗ ЗДЕСЬ ОБЪЯВЛЯЛАСЬ ГЕОМЕТРИЯ CARLA (`set_optics`). Снято 08-27: у этого объявления
            # не было НИ ОДНОГО читателя — фокус выводится из угла в `adapters.eye`, а высоту глаза,
            # разнос и горизонт живой мир кладёт в `depth_law` и оттуда же их и читают.
            # UE4 at Low quality is CPU-BOUND (sync tick + sensor encode, GPU ~3%); our torch
            # conv defaults to EVERY core and the parvo tick starved the engine's tick loop —
            # client timeouts, the world died (Igor watched it in Task Manager, 2026-07-09).
            # While a CARLA session lives, the math yields cores; restored on shutdown.
            try:
                import torch
                self._torch_threads_prev = torch.get_num_threads()
                torch.set_num_threads(2)
            except Exception:
                self._torch_threads_prev = None
        else:
            pyexe = Path(sys.executable)
            module = "process.drive_host"
        self.proc = subprocess.Popen([str(pyexe), "-m", module, name, json.dumps(cfg)],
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
            # ⊙ 60 с, а не 20: хост MetaDrive платит panda3d ⊕ torch на старте, и под нагрузкой (второй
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
                    depth_law=self.ring.depth_law(slot["meta"]),   # ⊙ поза глаза — из меты КАДРА
                    crashed=crashed, crash_speed=crash_speed, crash_kinds=crash_kinds,
                    dt=dt)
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
            import traceback as _tb
            self.error = f"{type(e).__name__}: {e}"
            self.error_tb = _tb.format_exc()       # …and WHERE: a message without its frames hides the wire
        finally:
            self.stop_event.set()                  # the parvo worker exits before the ring unmaps
            pt = self._parvo_thread
            if pt is not None and pt.is_alive():
                pt.join(timeout=3.0)
            self._shutdown_world()

    # ── the PARVO worker — full perception beside the wheel, publishes held state ──
    def _parvo_loop(self) -> None:
        from process.drive_host import S_SIM_TIME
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
                    depth_law=self.ring.depth_law(slot["meta"]),   # ⊙ поза глаза — из меты КАДРА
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
                self.parvo_hz = 1.0 / max(proc, self.frame_dt)
                # pace to frame_dt; a long recognition pass just shifts its own phase — the wheel
                # upstairs never waits (this is chunk B's whole point)
                next_t = max(next_t + self.frame_dt, time.perf_counter())
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self.stop_event.wait(delay)
        except Exception as e:
            import traceback as _tb
            self.error = f"parvo: {type(e).__name__}: {e}"   # the wheel keeps steering on held state
            self.error_tb = _tb.format_exc()
        finally:
            self.rt._parvo_owns_scan = False

    def _shutdown_world(self) -> None:
        try:
            self.ring.request_stop()
        except Exception:
            swallowed()
        if getattr(self, "_torch_threads_prev", None):
            try:
                import torch
                torch.set_num_threads(self._torch_threads_prev)
            except Exception:
                swallowed()
        try:
            # CARLA needs the longer grace: its host must restore async settings over RPC before
            # dying — a kill mid-cleanup leaves the whole simulator frozen in sync mode
            self.proc.wait(timeout=(8.0 if getattr(self, "engine", "numpy") in ("carla", "carla10")
                                    else 2.0))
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
        vs = getattr(self.rt, "_video_stream", None)
        tk = getattr(vs, "_tracker", None) if vs is not None else None
        from process.drive_host import H_JPEG_FPS
        out.update({
            "mode": "free_run",
            "engine": getattr(self, "engine", "numpy"),
            "autonomous": bool(getattr(self, "autonomous", False)),   # substrate's own ride — viewer won't auto-attach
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
                    frame_wide=fk.get("frame_wide"), wide_law=fk.get("wide_law"),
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
