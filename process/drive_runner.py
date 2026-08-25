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
import threading
import time
from utils.swallow import swallowed


# ── the POV JPEG path, shared by both runners ────────────────────────────────

# ⊗ `retina_h` СНЯТ 08-10: передавался (`self._retina_h()`) и не читался — картинка рисуется по
# размеру самого кадра, а не по объявленной сетчатке. Класс «передают и роняют», только в
# параметрах, а не в публикациях.
def _pov_jpeg(rt, frame, scale: int = 1, quality: int = 72) -> "bytes | None":
    """A POV frame as JPEG with ONLY the fovea focus ring — the affordance-field waves (isochrones,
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
        self.error: "str | None" = None

    @property
    def running(self) -> bool:
        return bool(self.thread is not None and self.thread.is_alive())

    def _retina_h(self) -> int:
        raise NotImplementedError

    def jpeg_frame(self, scale: int = 1, quality: int = 72) -> "bytes | None":
        return _pov_jpeg(self.rt, self.last_frame, scale, quality)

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
        self._reverse_left = 0.0     # world-u still to back out of a dead-end (0 = driving forward)

    def _plan_reverse(self, cap: float = 3.0) -> float:
        """Look behind ONCE and set the exit target — how far to back. Igor: you can't look both ways
        at once, so the manoeuvre builds a point to reach, then backs to it (no forward/rear flip each
        tick). Rear open → back a bounded distance, then re-check forward; rear also blocked → 0 (truly
        stuck, don't reverse into a wall). The world already painted depth_back on the look behind."""
        # ⊗⊗⊗⊗ СЗАДИ СУДИТ ТО ЖЕ ПОЛЕ, ЧТО И СПЕРЕДИ. Здесь стоял СТАРЫЙ орган
        # (`AffordanceField`), переживший переезд поля в координаты глаза 08-04: вперёд решал
        # `EyeField` с мерянным горизонтом, назад — прежняя геометрия со своей сеткой. Два закона
        # на ОДИН вопрос «свободно ли», и расходились бы они молча — оба отвечают строкой `block`.
        # ⊙ Правило проекта: запасных путей не держим; орган, который нельзя звать, однажды позовут.
        from process.eye_field import EyeField
        db, sb = self.world.depth_back, self.world.semantic_back
        if db is None:
            return 0.0
        f = EyeField()
        # ⊗ `semantic=` снята: поле больше не спрашивает семантику (дорога есть градиент).
        # ⚠ И `floor=` заднему полю НЕ ПОДАЁТСЯ — значит вопрос «пол или фигура» ему задать
        # нечем, и оно честно вернёт пустое поле. Это ЛУЧШЕ прежнего: задний ход судился
        # масс-гейтом на медиане строки, то есть опорой из того же шума.
        f.build(db, speed_frac=0.1, law=self.world.depth_law())
        return cap if f.block == "none" else 0.0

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
        try:
            self.rt.release_self_motion()      # engine hum off — hand the ear back at full gain
        except Exception:
            swallowed()

    # ── the loop ─────────────────────────────────────────────────────────────
    def _loop(self) -> None:
        steer, throttle, look, sway = 0.0, 0.0, 0.0, 0.0
        step_dt = self.thin_dt or self.frame_dt
        i = 0
        try:
            while not self.stop_event.is_set():
                if self.duration_s is not None and self.sim_time >= self.duration_s:
                    break
                t0 = time.perf_counter()
                # REVERSE RÉGIME — forward is a geometric dead-end (block=geometry: a wall, not a red).
                # Igor: you can't look both ways at once, so build the exit target from ONE look behind,
                # back to it, THEN face forward again. No forward/rear oscillation: while backing we read
                # the REAR field (where I'm going) and only re-check forward once the target is reached.
                vs = getattr(self.rt, "_video_stream", None)
                fld = getattr(vs, "_last_field", None) if vs is not None else None
                block = getattr(fld, "block", "none") if fld is not None else "none"
                # enter only on a real dead-end: geometry ahead AND actually pinned (speed died). A
                # transient geometry read mid-corner (the road swinging away) isn't a wall — the car is
                # still MOVING through it; a wall stops you. So «blocked AND stopped» = time to reverse.
                stalled = abs(self.world.speed) < 0.12
                if self._reverse_left <= 0.0 and block == "geometry" and stalled:
                    self.world.render(back=True)                     # the one look behind
                    self._reverse_left = self._plan_reverse()        # → exit target (0 if rear blocked too)
                if self._reverse_left > 0.0:
                    frame = self.world.render(back=True)             # eye turned around while backing
                    self.world.step(step_dt, steer=steer, throttle=0.0, reverse=True)
                    self._reverse_left -= abs(self.world.speed) * step_dt * 2.6
                    self.world.take_hits()                           # drain the latch (no forward crash while backing)
                    trace = self.rt.feed_video_frame(
                        frame, semantic=self.world.semantic_back,
                        nav=0.0, depth_law=self.world.depth_law(),
                        skip_recall=True, dt=step_dt)
                    m = trace.get("motor") or {}
                    steer = float(m.get("steer", 0.0)); throttle = 0.0   # the rear field steers the retreat
                else:
                    # eyes mode: right eye first, so frame_hi/self.depth end up as the LEFT eye's after
                    # the second render; depth is then EARNED by the organ on the thick tick (held
                    # between — the real camera's cadence). Default: ground-truth depth EVERY tick (thin
                    # included) — it rides the render for free, and the collision reflex is a thin-tick
                    # citizen: it must see CURRENT depth while an obstacle closes.
                    # ⊙ ВЗГЛЯД — ТРЕТИЙ АКТ, наравне с рулём и педалью, и исполняется ДО шага мира:
                    # поза применяется сразу, а картинка приходит со следующим рендером.
                    # ⊙ Стойка головы — ЧЕТВЁРТЫЙ, тем же порядком: она даёт БАЗУ следующей паре мигов.
                    self.world.look(look, 0.0)
                    self.world.sway(sway)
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
                        frame, frame_right=right,
                        semantic=self.world.semantic,     # the sandbox teacher layer (real camera: None)
                        nav=self.world.nav_hint(),        # знаки/навигатор — дорога за пределами взгляда
                        depth_law=self.world.depth_law(),  # sensor contract (nearness law + design pace)
                        frame_wide=_wide,
                        wide_law=(self.world.wide_law() if _wide is not None else None),
                        crashed=crashed, crash_speed=crash_speed,
                        crash_kinds=crash_kinds,
                        offroad=bool(getattr(self.world, "offroad", False)),  # УРОВЕНЬ, не удар
                        skip_recall=True, dt=step_dt)
                    m = trace.get("motor") or {}
                    steer = float(m.get("steer", 0.0))
                    throttle = float(m.get("throttle", 0.0))
                    look = float(m.get("look", 0.0))
                    sway = float(m.get("sway", 0.0))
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
    the SAMPLER ticks thin every thin_dt (gaze + looming + wheel; it never waits for recognition),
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
        self._reverse_left = 0.0            # world-u still to back out of a dead-end (ring path)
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
            # ⊙ ГЕОМЕТРИЮ ОБЪЯВЛЯЕТ СУБСТРАТ, а не мир: хост живёт на интерпретаторе без torch и
            # зрительный адаптер импортировать не может. Здесь же он и знает, чем смотрит.
            try:
                from adapters.phase_visual import set_optics
                # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО ТРЕТЬЕ ОБЪЯВЛЕНИЕ ВЫСОТЫ ГЛАЗА CARLA (`1.6`), и оно
                # расходилось с `EYE_H_M = 1.5`, по которой считается близость ⇒ канал
                # масштабировался одним числом, геометрия объявлялась другим. Угол и разнос
                # объявлены источником, высоту он теперь МЕРИТ и присылает кадром (`S_EYE_H`);
                # здесь остаётся его же первое объявление, а не своё четвёртое.
                from process.carla_host import CARLA_FOV_DEG, EYE_H_M as _CARLA_EYE_H
                set_optics(fov_deg=CARLA_FOV_DEG, eye_h=_CARLA_EYE_H,
                           baseline=_CARLA_BASELINE_M)
            except Exception:
                swallowed()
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
            if time.time() - t0 > 20.0:
                self.error = "world process not ready in 20s"
                return False
            time.sleep(0.05)
        return True

    # ── the MAGNO sampler — thin ticks only, never waits for recognition ────
    def _loop(self) -> None:
        from process.drive_host import H_FPS_EMA, S_NAV, S_SIM_TIME, S_SPEED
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
                    nav=float(slot["meta"][S_NAV]),
                    depth_law=self.ring.depth_law(slot["meta"]),   # ⊙ поза глаза — из меты КАДРА
                    crashed=crashed, crash_speed=crash_speed, crash_kinds=crash_kinds,
                    skip_recall=True, dt=dt)
                m = trace.get("motor") or {}
                steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
                look = float(m.get("look", 0.0)); sway = float(m.get("sway", 0.0))
                # REVERSE RÉGIME (ring path) — the same phased manoeuvre as in-process: enter when the
                # field says geometry AND the car is pinned (speed died); back a bounded target reading
                # the REAR frames the host now publishes; forward is only re-checked once done. speed
                # rides the meta; while backing the rear field steers and the reverse law sets the pace.
                speed = float(slot["meta"][S_SPEED])
                block = getattr(getattr(getattr(self.rt, "_video_stream", None), "_last_field", None), "block", "none")
                if self._reverse_left > 0.0:
                    self._reverse_left -= abs(speed) * dt * 2.6      # world-u actually retreated
                    # the target drains by DISTANCE — a body pinned front AND rear (the
                    # courtyard clinch) can never walk it off and backed forever, throttle
                    # nailed to 0 (CARLA probe 2026-07-09: 200s parked in reverse, field
                    # flowing, pace ratchet at 1.0 behind the latch). Stalled time has its
                    # own budget: abandon, cool off, let forward re-decide — re-arming is
                    # cheap if the dead-end is real. The in-manoeuvre bar is LOWER than the
                    # entry's pinned bar (0.12): the Chaos body takes ~2s to reach 2 m/s in
                    # reverse and the budget was aborting honest launches — stalled means
                    # NOT MOVING, not «slower than a third of cruise».
                    if abs(speed) < 0.06:
                        self._rev_stall = getattr(self, "_rev_stall", 0.0) + dt
                        if self._rev_stall > 2.5:
                            self._reverse_left = 0.0
                            self._rev_cool_until = sim_t + 3.0
                    else:
                        self._rev_stall = 0.0
                elif (block == "geometry" and abs(speed) < 0.12
                      and sim_t >= getattr(self, "_rev_cool_until", 0.0)):
                    # the retreat target is the GEOMETRY's own requirement, not a stopwatch or a
                    # fixed length (Igor: «мерять длину разблокированного пути»): the body's arc
                    # frees everything past a quarter turn (R_MIN_U), so back exactly the runway
                    # the nose is missing — R_MIN_U minus the blocker's own distance, read from
                    # the forward field at entry. A fixed 3.0 was ~2s of sandbox backing but ~9s
                    # of the Chaos body's — half a block after the path had cleared.
                    # ⊗⊗ ИМЯ БЫЛО НЕСУЩЕСТВУЮЩИМ: в модуле `R_MIN`, а здесь импортировался
                    # `R_MIN_U` ⇒ задний ход упал бы `ImportError` в тот самый миг, когда он нужен.
                    # ⊙⊙ Молчало потому, что второй дефект прячет первый: `block == "geometry"` требует
                    # `tau ≥ BIG/2 = 5e8` при цене клетки сквозь массу 1e6 ⇒ нужно ~500 подряд,
                    # и ветка не исполнялась НИ РАЗУ (мерено покадрово: `блок=none` во всех кадрах).
                    # ⇒ мёртвый код не просто лежит — он ПРЯЧЕТ в себе следующий дефект.
                    from process.affordance_field import R_MIN as _RMIN, _CZ as _CZu
                    _fldr = getattr(getattr(self.rt, "_video_stream", None), "_last_field", None)
                    _zblk = getattr(_fldr, "block_z", None)
                    self._reverse_left = (max(2.0 * _CZu, _RMIN + 2.0 * _CZu - _zblk)
                                          if _zblk is not None else _RMIN)
                    self._rev_stall = 0.0
                backing = self._reverse_left > 0.0
                if backing:
                    throttle = 0.0
                self.ring.write_motor(steer, throttle, reverse=backing, look=look, sway=sway)   # ZOH — world holds it until the next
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
                    depth_law=self.ring.depth_law(slot["meta"]),   # ⊙ поза глаза — из меты КАДРА
                    skip_recall=True, dt=dt, parvo=True)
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
