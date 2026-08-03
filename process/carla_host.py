"""CARLA world HOST — the SAME shared-ring contract as process/drive_host, the world is CARLA's
UE5 engine. The decoupling bought exactly this: the world is a process behind a seqlock ring; the
substrate samples frames and writes motor and cannot tell the numpy sandbox from a AAA simulator.

Runs on its OWN interpreter (.venv-carla10, Python 3.12 — the carla wheel's ABI), spawned by FreeRun:
    <.venv-carla10 python> -m process.carla_host <shm_name> <cfg-json>
process.drive_host imports cleanly there (numpy-only) and provides the ring protocol AND the
viewer painter — the waves overlay works over Town10 exactly as over the sandbox.

Contract mapping (the CarlaWorld adapter the roadmap sketched):
  RGB 512x288        → frame_hi; retina = area-mean half (a camera's optics, as the sandbox)
  depth camera       → our nearness: t = 1 − clip(d_m / VIEW_M); linear law, VIEW_M ↔ Z_MAX
  semantic camera    → teacher layer: Road/RoadLine → 1 · Pedestrian → 3 (red-light wall: later)
  collision sensor   → crash_kinds: vehicle 4 · walker 16 · static 1  (+ lane invasion → 1)
  apply_control      → ZOH from the ctrl block: throttle ≥ 0 → gas, < 0 → brake
  sync_mode 30fps    → world.tick() paces the ring exactly like the sandbox host's wall clock
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import time

import numpy as np

VIEW_M = 60.0                 # visible range in metres ↔ the field's Z_MAX span (1 u = 7.5 m)
U_PER_M = 8.0 / VIEW_M
V_DESIGN_U = 8.3 * U_PER_M    # design pace ≈ 30 km/h city cruise, in field units/s
_HW_PROFILE = (0.012, 0.36)   # road half-width ruler vs nearness — city lane geometry, fov 90°
_DEPTH_SCALE = 16.0           # ⊗ ВЕСТИГИЙ прежней линейной семьи; канал теперь диспаратность
FOV_DEG = 90.0                # угол камеры — тот же, что объявляет сетчатка субстрата
BASELINE_M = 0.12             # база стереопары, метры (человеческая — 0.065; здесь дорожная)
RETINA_REF_W = 1024           # ширина по умолчанию, когда пришёл не кадр, а одно число


def nearness(d_m):
    """Camera METRES → the substrate's depth channel: NEARNESS (bumper 16 … out of range 0).

    The substrate has no metres in any organ — every depth reader here is written against nearness
    (`ground_domain`: «sky rows sit at ~0»; `_select_gaze` reads a fovea NEARER than the scene).
    This is the one law that turns a world's ruler into that channel; the recorded captures under
    `media/*/depths.npy` keep raw metres, so anything replaying them must pass through here. Handed
    to probes rather than re-derived per file — four copies of the same clip lived in scripts/.

    ⊗⊗⊗⊗ ЗАКОН БЫЛ ЛИНЕЙНЫМ С ОБРЕЗКОЙ И ЭТО ОКАЗАЛОСЬ ДЕФЕКТОМ ВХОДА (08-03, вечер, по картинке).
    `1 − d/60` обращает В РОВНЫЙ НОЛЬ всё, что дальше шестидесяти метров — 11% кадра, — и оттуда
    росло сразу четыре наблюдаемых беды: земля обрывалась, не дойдя до горизонта; поперёк кадра шла
    ГОРИЗОНТАЛЬНАЯ ЛИНИЯ ровно на этой дальности; всё за нею читалось как «небо», хотя там фасады;
    здания за деревьями не находились вовсе. ⊙ И глубже: метровый порог в канале, у организма,
    который метров не знает НИГДЕ и живёт только «ближе-дальше» (рамка Игоря).
    ⊙⊙⊙ Физика даёт закон без порога: глаз меряет не остаток до предела, а ДИСПАРАТНОСТЬ, и она
    `f·b/Z` — плавно убывает к нулю и никогда не обрывается. Здесь ровно она, в пикселях сетчатки:
    даровая глубина приходит В ТЕХ ЖЕ ЕДИНИЦАХ, что и заработанная органом (`_earned_disparity`),
    и это снимает второй молчаливый стык — прежде два канала одной величины жили в разных шкалах.
    ⊙ `VIEW_M` остаётся, но уже не как обрезка, а как то, чем задан масштаб канала: диспаратность на
    пределе видимости и есть единица, относительно которой прочее «ближе».
    ⊙⊙ И НИКАКОЙ ПОДГОНКИ ПОД ПРЕЖНЮЮ ШКАЛУ (Игорь: «никаких компромиссов — лучше поменять везде
    правильно и сломать, чем бояться и оставить»). Первая редакция сохраняла семью «бампер ≈ 16»
    множителем, то есть держала старую условность внутри нового закона. Здесь канал есть ровно
    `f·b/Z` в пикселях сетчатки: фокус выводится из ШИРИНЫ пришедшего кадра и поля зрения
    (`f = W/2` при 90°), база — человеческая. Что откалибровано под прежнюю семью, сломается
    видимо, и это честнее, чем работать на числе, которого физика не давала.
    """
    z = np.maximum(np.asarray(d_m, dtype=float), 1e-3)
    w = float(z.shape[1]) if z.ndim >= 2 else float(RETINA_REF_W)
    f_px = 0.5 * w / math.tan(math.radians(FOV_DEG) / 2.0)
    return f_px * BASELINE_M / z


def _m_per_px(depth_m: float, width_px: int, fov_deg: float = 90.0) -> float:
    """Метров на пиксель на дальности `depth_m`: кадр покрывает `2·d·tan(FOV/2)` метров по ширине.
    ⚠ Ширина берётся У ТОГО МАССИВА, который меряется, а не из глобального объявления сетчатки —
    этот хост её не объявляет, и опора на неё стала бы новым молчаливым стыком вместо убранного.
    ⚠⚠ И угол приходит АРГУМЕНТОМ, а не из `phase_visual`: тот импортирует torch, которого на
    интерпретаторе этого хоста нет. Объявление живёт у субстрата; сюда оно приезжает числом."""
    return 2.0 * float(depth_m) * math.tan(math.radians(fov_deg) / 2.0) / float(width_px)


def _to_retina(hi: np.ndarray, s: int) -> np.ndarray:
    """Area-mean downsample ×s — the camera's optics; the retina STAYS 256×144 (the field and the
    depth statistics are resolution-free — row medians and mass gates don't sharpen with pixels),
    only the viewer's frame_hi grows with render_scale (free on the UE4 GPU)."""
    h2, w2 = hi.shape[0] // s, hi.shape[1] // s
    return hi.reshape(h2, s, w2, s, 3).mean(axis=(1, 3)).astype(np.uint8)


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    from multiprocessing import shared_memory

    import carla

    from process.drive_host import (C_HEARTBEAT, C_STOP, H_FPS_EMA, DriveRing,
                                    _meta_from, _viewer_loop)

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"], S=cfg.get("render_scale", 2),
                     K=cfg.get("ring_slots", 4), eyes=bool(cfg.get("eyes", False)))
    client = carla.Client(cfg.get("carla_host", "127.0.0.1"), int(cfg.get("carla_port", 2000)))
    client.set_timeout(15.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    stop_evt = None
    # optional GT-pose log for own-pose validation — env-gated, OFF in production (no file → no-op)
    _pose_log = (open(os.environ["BADDLE_POSE_LOG"], "w", buffering=1)
                 if os.environ.get("BADDLE_POSE_LOG") else None)
    try:
        fps = float(cfg.get("fps", 30.0))
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / fps
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        # sweep orphans of a previous session (a killed server leaves its ego parked ON the spawn
        # point — the next spawn collides and the host dies before the first frame)
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name") == "baddle_ego":
                try:
                    a.destroy()
                except Exception:
                    pass
        # the charger is the body the longitudinal hold-map was MEASURED on (step probe
        # 2026-07-09: ff ≈ 0.28+0.045·v_t); an arbitrary garage pick handed us a Sprinter van
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*model3*")
               or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_ego")
        cmap = world.get_map()
        spawns = cmap.get_spawn_points()
        # CURRICULUM SPAWN: born on a RUNWAY, not in a clinch. spawn=-1 (auto) ranks the
        # points by how far their lane runs before the next junction (the map's own knowledge,
        # waypoint walk) — the cold substrate gets road to learn on before its first corner.
        # An explicit index still wins (probes pin their scenes).
        first = int(cfg.get("spawn", -1) if cfg.get("spawn") is not None else -1)
        if first < 0:
            def runway(sp):
                try:
                    wp = cmap.get_waypoint(sp.location, project_to_road=True,
                                           lane_type=carla.LaneType.Driving)
                    d = 0.0
                    for _ in range(12):                      # walk up to 120m ahead
                        nxt = wp.next(10.0)
                        if not nxt or nxt[0].is_junction:
                            break
                        wp = nxt[0]
                        d += 10.0
                    return d
                except Exception:
                    return 0.0
            first = max(range(len(spawns)), key=lambda i: runway(spawns[i]))
        ego = None
        for k in range(len(spawns)):           # the wanted point first, then walk the list
            ego = world.try_spawn_actor(vbp, spawns[(first + k) % len(spawns)])
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError("no free spawn point")
        actors.append(ego)
        try:
            # SNAP to the nearest driving lane's centre, aligned ALONG it — a spawn that faces a
            # kerb sends the cold substrate onto the pavement in its first blind second
            wp = cmap.get_waypoint(ego.get_location(), project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if wp is not None:
                tf = wp.transform
                tf.location.z += 0.3
                ego.set_transform(tf)
        except Exception:
            pass
        # AUTOPILOT — env-gated: the CARLA Traffic Manager drives (reliable road-following that CLOSES
        # loops through the block) while the substrate still SEES every frame (held field) and the IMU
        # logs the real turns. For CAPTURING a loop-closing drive when the newborn policy won't gas —
        # a data-capture aid, never the product path (the substrate drives itself in the real run).
        _autopilot = bool(os.environ.get("BADDLE_AUTOPILOT"))
        if _autopilot:
            try:
                ego.set_autopilot(True)
                print("[carla_host] AUTOPILOT on — TM drives, substrate observes + IMU logs", flush=True)
            except Exception as _e:
                print(f"[carla_host] autopilot failed: {_e}", flush=True)
        S = max(1, int(cfg.get("render_scale", 2)))
        W, H = int(cfg["w"]) * S, int(cfg["h"]) * S
        spectator = world.get_spectator()          # the UE4 window follows the ego — «в открытом
        #                                            движке общий вид, субстрата не видно» (Igor)

        # ⊙⊙ ГЕОМЕТРИЯ ОБЪЯВЛЯЕТСЯ ТЕМ, КТО КАМЕРУ СТАВИТ. Угол и высота глаза из кадра не выводятся
        # (см. `phase_visual`), а входят в дальность из плоскости пола `Z = h·f/(y − y₀)` — поэтому
        # ставятся и объявляются ОДНОЙ строкой, чтобы не разъехались. Прежде «fov 90°» лежало здесь
        # литералом и ещё дважды комментарием, а высота глаза 1.6 молча спорила с 1.5 у захвата.
        # ⚠⚠ ЗДЕСЬ НЕЛЬЗЯ ЗВАТЬ ЗРИТЕЛЬНЫЙ АДАПТЕР. Этот хост живёт на `.venv-carla10` (py3.12, ABI
        # колеса carla), где TORCH НЕТ ВОВСЕ, а `phase_visual` его импортирует — импорт убивает хост
        # на старте. Я внёс это утром вместе с объявлением геометрии и не заметил: CARLA с тех пор не
        # запускалась, и ни одна проба такого не видит. Мир публикует КАДРЫ; геометрию объявляет
        # СУБСТРАТ на своей стороне (`drive_runner`, где он и знает, чем смотрит).
        _CAM_FOV, _CAM_Z = 90.0, 1.6
        _EYES = bool(cfg.get("eyes", False))
        _BASE = float(cfg.get("baseline", 0.12))       # разнос глаз, м — геометрия источника

        def cam(kind, w, h, x=1.3, z=_CAM_Z, yaw=0.0, y=0.0):
            cb = bp.find(kind)
            cb.set_attribute("image_size_x", str(w))
            cb.set_attribute("image_size_y", str(h))
            cb.set_attribute("fov", str(_CAM_FOV))
            # RIGID explicitly: a springy attachment lets the camera nod against the body on
            # every manoeuvre — the own hood then WANDERS across the depth frame (rows 95..143)
            # and no standing-start body mask can pin it
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=x, y=y, z=z),
                                                      carla.Rotation(yaw=yaw)), attach_to=ego,
                                  attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return q

        q_rgb = cam("sensor.camera.rgb", W, H)
        # ⊙⊙⊙ ВТОРОЙ ГЛАЗ (`eyes: true` в конфиге). Пока его не было, живой заезд ехал на ДАРОВОЙ
        # глубине — геометрии мира, которой у настоящей машины нет. С парой глубина ЗАРАБАТЫВАЕТСЯ
        # органом (`_earned_disparity`): фаза габоров ⊕ плоскость пола, сложенные точностью.
        # ⚠ Прежнее условие «законно только вместе с подъёмом до 1024» относилось к БЛОК-МАТЧИНГУ:
        # у него предел `f·b` = 15 м при 256, а рулю нужно 60. У органа половина — ПЛОСКОСТЬ, а она
        # геометрическая (`d = b·(y−y₀)/h`), ей нужен номер строки, а не разрешимый диспаритет, и
        # предела у неё нет. При 256 дорога придёт до 60 м плоскостью, предметы до 15 м фазой —
        # против полной слепоты за 15 м у блока. Поэтому пара законна и на нынешней плотности.
        q_rgb_r = cam("sensor.camera.rgb", cfg["w"], cfg["h"], y=_BASE) if _EYES else None
        q_dep = cam("sensor.camera.depth", cfg["w"], cfg["h"])
        q_sem = cam("sensor.camera.semantic_segmentation", cfg["w"], cfg["h"])
        # REAR eye — the reverse manoeuvre's «глаз повернулся» (the numpy leg renders back=True;
        # here a real rear rig at the BUMPER, backup-camera style — mounted mid-car it framed
        # the trunk). Published INSTEAD of the forward triple while the substrate's OWN
        # manoeuvre runs (ring bit — the blind 0.9s spinal bursts keep the forward eye: a
        # reflex needs no view and the alternation whiplashed the tracker). Retina-sized rgb:
        # three extra full render targets dragged the UE5 world to 7fps with the window up.
        q_rgb_b = cam("sensor.camera.rgb", cfg["w"], cfg["h"], x=-2.3, z=1.3, yaw=180.0)
        q_dep_b = cam("sensor.camera.depth", cfg["w"], cfg["h"], x=-2.3, z=1.3, yaw=180.0)
        q_sem_b = cam("sensor.camera.semantic_segmentation", cfg["w"], cfg["h"], x=-2.3, z=1.3,
                      yaw=180.0)
        hits: "queue.Queue" = queue.Queue()
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col); col.listen(hits.put)
        lane_q: "queue.Queue" = queue.Queue()
        lv = world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        actors.append(lv); lv.listen(lane_q.put)
        # IMU — the body's own surface sense (Igor: «машина чувствительна к любому изменению
        # поверхности»). Probe 2026-07-10: kerb edge = 126 MADs over the road's own baseline,
        # rolling ON the pavement = a continuous 365-MAD rumble — the jolt carries both the
        # ENTRY event and the sustained «не моя поверхность». Subsumes the map-waypoint
        # offroad oracle AND the lane-invasion Curb clause: the body feels it, the map needn't
        # whisper it.
        imu_latest = {"az": 9.81, "ay": 0.0, "gz": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        # az = surface rumble (offroad feel, below). ay = LATERAL specific force (otoliths) → the
        # vestibular heading on curves: yaw-rate = G_lat / v (centripetal) — the turn sense vision
        # lacks (steer catches the wheel, not the road's curvature). gz = gyroscope yaw-rate direct
        # (semicircular canals), logged alongside as a cross-check. Taken from the IMU DIRECTLY —
        # otoliths sense acceleration, not (speed−prev)/dt (which would be circular).
        imu.listen(lambda m: imu_latest.update(
            az=float(m.accelerometer.z), ay=float(m.accelerometer.y), gz=float(m.gyroscope.z)))
        from collections import deque
        jolt_hist: "deque" = deque(maxlen=200)   # ~10s of MOVING samples — the surface's own baseline
        last_jolt_t = -9.0

        # AUTO lateral ruler: the world declares its own road half-width, measured, not assumed —
        # stand for a beat, read the semantic road run around the centre on the bumper rows over
        # ~45 frames, take the median. (The sandbox hands its ruler analytically; a real rig earns
        # it from the learned road edge later — this adapter earns it from the teacher channel.)
        hw_meas = []
        hw_meas_m = []                            # the same half-width in METERS (via the row's own
        #                                           depth) — the ruler that sizes the BODY fraction
        body_stack = []                           # standing-start depth frames → own-body mask
        for _ in range(45):
            ego.apply_control(carla.VehicleControl(brake=1.0))
            world.tick()
            try:
                sm = q_sem.get(timeout=2.0)
                dp = q_dep.get(timeout=2.0)
                for _q in (q_rgb, q_rgb_b, q_dep_b, q_sem_b):
                    while not _q.empty():
                        _q.get_nowait()
                tg = np.frombuffer(sm.raw_data, np.uint8).reshape(cfg["h"], cfg["w"], 4)[:, :, 2]
                a_d = np.frombuffer(dp.raw_data, np.uint8).reshape(cfg["h"], cfg["w"], 4)
                dm_r = (a_d[:, :, 2].astype(np.float64) + a_d[:, :, 1] * 256.0
                        + a_d[:, :, 0] * 65536.0) / (2 ** 24 - 1) * 1000.0
                body_stack.append(dm_r)
                roadm = (tg == 1) | (tg == 24)
                cxm = cfg["w"] // 2
                for r in range(cfg["h"] - 1, cfg["h"] - 25, -1):
                    if not roadm[r, cxm]:
                        continue
                    lo = cxm
                    while lo > 0 and roadm[r, lo - 1]:
                        lo -= 1
                    hi2 = cxm
                    while hi2 < cfg["w"] - 1 and roadm[r, hi2 + 1]:
                        hi2 += 1
                    hw_meas.append(0.5 * (hi2 - lo))
                    # px → meters at this row's own road depth. The frame spans 2·d·tan(FOV/2)
                    # metres at depth d — the «2·d» that stood here was that formula with a silent
                    # tan(45°)=1 baked in, and it would have lied by 73% the day the field widened
                    # to 120°. The angle is now declared by whoever placed the camera.
                    d_r = float(np.median(dm_r[r, lo:hi2 + 1]))
                    hw_meas_m.append(0.5 * (hi2 - lo) * _m_per_px(d_r, cfg["w"], _CAM_FOV))
            except Exception:
                pass
        hw_profile = _HW_PROFILE
        if len(hw_meas) > 30:
            b_est = float(np.clip(float(np.median(hw_meas)) / cfg["w"] - 0.012, 0.15, 0.48))
            # BODY contract: my half-width over the road's own — a real car on a wide city road
            # is far slimmer than the sandbox's 0.35 lane-filler; the fixed constant fattened
            # config space and the pass between the stop line and parked cars read impassable
            body_frac = 0.35
            try:
                bb_y = float(ego.bounding_box.extent.y)
                road_hw_m = float(np.median(hw_meas_m))
                if road_hw_m > 0.5:
                    body_frac = float(np.clip(bb_y / road_hw_m, 0.08, 0.45))
            except Exception:
                pass
            hw_profile = (0.012, b_est, body_frac)
        # OWN BODY IN THE DEPTH EYE — measured, not thresholded. UE5 hides the owner mesh from
        # the primary render (the RGB never shows the hood) but NOT from the depth SceneCapture:
        # the body sits as a permanent near surface across the lower frame (probe 2026-07-10:
        # static camera = ZERO sub-2.5m texels over 40 frames; attached = ~11k of them, 100%
        # persistent). Pixels steadily near through the standing start = my body; every frame
        # they take the honest value from the row above. (Replaced two magic repair thresholds
        # that chased this as «edge garbage» and «sub-floor junk».)
        body_px = None
        if len(body_stack) >= 10:
            body_px = (np.stack(body_stack[-30:]) < 3.5).mean(axis=0) > 0.5
            # suspension breathing: under throttle/brake pitch the hood RIM climbs a dozen
            # rows above its standing-start place — the mask measured at rest missed it and
            # the row-above repair then copied the rim's own 0.8-2.6 m down the whole bottom
            # band (the phantom «масса в 1.4 м» was our own bonnet nodding). Dilate UP.
            for _ in range(12):
                body_px[:-1] |= body_px[1:]
            body_px[0] = False
            if body_px.any():
                print(f"[carla_host] own-body depth mask: {int(body_px.sum())} px", flush=True)
        ring.init_header(fps, 6, ("linear", 8.0, V_DESIGN_U, hw_profile))
        import threading
        shared: dict = {}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        class _W:                                   # the telemetry shim _meta_from reads
            pass
        wt = _W()
        wt.lap = 0; wt.lap_clock = 0.0; wt.last_lap_time = 0.0; wt.best_lap_time = 0.0
        wt.lap_crashes = 0; wt.lap_reds = 0; wt.last_lap_crashes = 0; wt.last_lap_reds = 0
        wt.light_dist = 9.0; wt.light_color = "green"
        wt.offroad = False; wt.wheel = 0.0; wt.car_x = 0.0; wt.s = 0.0; wt.speed = 0.0

        world.tick()
        for q in (q_rgb, q_dep, q_sem, q_rgb_b, q_dep_b, q_sem_b):
            while not q.empty():
                q.get_nowait()
        ctr = 0
        sim_time = 0.0
        fps_ema = None
        hb_grace = time.time() + 30.0
        t_prev = time.perf_counter()
        last_hit_t = -9.0
        stuck_since = None
        reverse_until = -1.0
        # RED LIGHT = the sandbox's teacher (semantic 2 -> the field builds a WAIT wall; running
        # it = kinds bit 2 through the same crash channel — no «if red» in the substrate, the
        # world delivers the расплата and belief learns красный itself, exactly the sandbox arc)
        lights = world.get_actors().filter("traffic.traffic_light*")
        # Town10HD (0.10) ships its lights FROZEN (a 10s census showed zero phase changes) — a
        # frozen red is an ETERNAL wait, a frozen green never teaches. Wake the cycle: the same
        # timed light the sandbox runs (its lesson needs the phase to CHANGE).
        try:
            world.freeze_all_traffic_lights(False)
            for _tl in lights:
                _tl.set_green_time(8.0)
                _tl.set_red_time(6.0)
                _tl.set_yellow_time(1.5)
        except Exception:
            pass
        red_stop = None            # (x, y) of MY lane's stop line while its light is red
        red_crossed = False
        while True:
            steer, throttle, stop, reverse = ring.read_ctrl()
            if stop:
                break
            hb = float(ring.ctrl[C_HEARTBEAT])
            if hb > 0:
                hb_grace = max(hb_grace, hb + 10.0)
            if time.time() > hb_grace:
                break
            # our throttle is the sandbox's TARGET-PACE lever, not a pedal: t=0 → cruise, t=−1 →
            # creep-to-stop (the blocked-escape crawls at ~0.3 m/s there — raw brake=0.82 nailed
            # the car to the kerb and the escape could never walk it out). A longitudinal
            # P-controller turns the lever into CARLA pedals.
            v_now = ego.get_velocity()
            v_ms = math.sqrt(v_now.x ** 2 + v_now.y ** 2)
            target_ms = max(0.0, (1.0 + float(throttle)) * 0.5 * 8.3)
            if sim_time < 1.5:
                target_ms = min(target_ms, 1.2)  # eyes open before the gas: the field needs its
                #                                  first parvo ticks before cruise pace is honest
            # REVERSE — the substrate now DRIVES it: the field reads block=geometry, and the phased
            # manoeuvre (process/drive_runner) raises the ring's reverse bit; CARLA obeys it here. The
            # timer-reflex below is demoted to a SPINAL fallback — a pin the substrate doesn't call
            # itself (contact + pinned + still asking to move). Last CARLA remainder: the rear VIEW —
            # a rear camera published over the shm, so the backing is SEEN, not by the forward field's
            # dead-end read alone (the numpy leg turns its eye around; CARLA needs a real rear sensor).
            now_s = sim_time
            # pinned = ASKING to move and the body not answering (efference vs afference) — a
            # recent hit is no longer required: a nose against a KERB below the camera's view
            # pushes silently (no impact event, field reads free — the car sat at throttle 1.0
            # / speed 0.03, probe 2026-07-09). A red light / field cap keeps target LOW, so
            # the longer patience can't false-fire there.
            hit_pin = (target_ms > 0.3 and v_ms < 0.25 and (now_s - last_hit_t) < 0.6)
            push_pin = (target_ms > 1.0 and v_ms < 0.25)
            pinned = hit_pin or push_pin
            if pinned and stuck_since is None:
                stuck_since = now_s
            elif not pinned:
                stuck_since = None
            patience = 0.7 if hit_pin else 2.0
            if stuck_since is not None and (now_s - stuck_since) > patience and now_s > reverse_until:
                reverse_until = now_s + 0.9
                stuck_since = None
            rev_active = bool(reverse or now_s < reverse_until)
            if _autopilot:
                pass                                        # TM drives — skip substrate control (it still sees + IMU logs)
            elif rev_active:                                # the substrate's decision, or the spinal net
                ego.apply_control(carla.VehicleControl(
                    throttle=0.55, reverse=True,            # Chaos launches lazier than PhysX (0.4 took
                    #                                         3.3s to 2 m/s — the runner's stall budget
                    #                                         aborted honest manoeuvres)
                    steer=float(np.clip(-steer, -1.0, 1.0))))
            else:
                err = target_ms - v_ms
                # Chaos drivetrain needs FEEDFORWARD: pure P sagged far below target (step probe
                # 2026-07-09: 0.30 throttle holds only 1.8 m/s, 0.60 holds 8.7 — the car
                # «трогается вяло и вязнет»). Hold-map ff ≈ 0.28 + 0.045·v_target, P closes the
                # residual; below 1 m/s stay pure P — the dead-stop creep must stay a creep.
                ff = (0.28 + 0.045 * target_ms) if target_ms > 1.0 else 0.0
                ego.apply_control(carla.VehicleControl(
                    throttle=float(np.clip(ff + 0.15 * err, 0.0, 0.85)),
                    brake=float(np.clip(-0.35 * err, 0.0, 1.0)) if err < -0.3 else 0.0,
                    steer=float(np.clip(steer, -1.0, 1.0))))
            world.tick()
            sim_time += 1.0 / fps
            ctr += 1
            rgb = q_rgb.get(timeout=2.0)
            dep = q_dep.get(timeout=2.0)
            sem = q_sem.get(timeout=2.0)
            rgb_b = q_rgb_b.get(timeout=2.0)
            dep_b = q_dep_b.get(timeout=2.0)
            sem_b = q_sem_b.get(timeout=2.0)
            if reverse:                          # the substrate's OWN manoeuvre: the eye is turned
                dep, sem = dep_b, sem_b          # around (steer already mirrored above); the rear
                hi = np.frombuffer(rgb_b.raw_data, np.uint8                 # rgb is retina-sized —
                                   ).reshape(cfg["h"], cfg["w"], 4)[:, :, [2, 1, 0]]
                hi = np.kron(hi, np.ones((S, S, 1), np.uint8))              # upscale for the viewer
            else:
                hi = np.frombuffer(rgb.raw_data, np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]].copy()
            a_dep = np.frombuffer(dep.raw_data, np.uint8).reshape(cfg["h"], cfg["w"], 4)
            d_m = (a_dep[:, :, 2].astype(np.float64) + a_dep[:, :, 1] * 256.0
                   + a_dep[:, :, 0] * 65536.0) / (2 ** 24 - 1) * 1000.0
            # my own body is not the scene — masked pixels (measured at the standing start)
            # take the row-above value; the depth eye then carries the WORLD only
            if body_px is not None:
                for _r in range(1, d_m.shape[0]):
                    rb = body_px[_r]
                    if rb.any():
                        d_m[_r, rb] = d_m[_r - 1, rb]
            near = nearness(d_m)
            tags = np.frombuffer(sem.raw_data, np.uint8).reshape(cfg["h"], cfg["w"], 4)[:, :, 2]
            sem_out = np.zeros_like(tags)
            sem_out[(tags == 1) | (tags == 24)] = 1          # Road + RoadLine — the drivable teacher
            sem_out[tags == 12] = 3                          # Pedestrian
            kinds = 0
            contact = False
            while not hits.empty():
                ev = hits.get_nowait()
                contact = True
                other = getattr(ev, "other_actor", None)
                tid = getattr(other, "type_id", "") if other is not None else ""
                kinds |= 4 if "vehicle" in tid else (16 if "walker" in tid else 1)
            if contact:
                # contact EPISODE edge: a car pinned against a kerb fires the sensor EVERY tick
                # (~30 события/с flooded the pain channel); scraping the same body is ONE lesson
                if (sim_time - last_hit_t) > 0.5:
                    pass                                     # fresh episode → kinds stays
                else:
                    kinds = 0                                # continuing scrape → already told
                last_hit_t = sim_time
            while not lane_q.empty():
                ev = lane_q.get_nowait()
                # Solid markings = the paint-discipline lesson; the KERB is FELT now (IMU below)
                if any("Solid" in str(m.type)
                       for m in getattr(ev, "crossed_lane_markings", [])):
                    kinds |= 1
            # RED LIGHT — the sandbox teacher, city edition. Refresh ~1.3Hz: the nearest RED
            # light whose stop line controls MY lane ahead (stop waypoints share the approach
            # road and lane sign). Painting/crossing below run per tick off this cache.
            if ctr % 15 == 1:
                red_stop = None
                try:
                    egol_r = ego.get_location()
                    wp_e = cmap.get_waypoint(egol_r, project_to_road=True,
                                             lane_type=carla.LaneType.Driving)
                    best_d = None
                    for tl in lights:
                        if tl.get_state() != carla.TrafficLightState.Red:
                            continue
                        for swp in tl.get_stop_waypoints():
                            # MY LANE's light exactly (Igor: «машину и траекторию считаем
                            # тоннелем») — a same-direction NEIGHBOUR lane's red (a turn
                            # section) used to paint MY stop while my own light stood green.
                            # The teacher speaks lane-language: the light belongs to the lane,
                            # and changing lanes changes my light naturally. Substrate-side
                            # gating by own trajectory would be creep — the teacher paints
                            # accurately instead.
                            if wp_e is None or swp.road_id != wp_e.road_id \
                                    or swp.lane_id != wp_e.lane_id:
                                continue
                            sl = swp.transform.location
                            d = math.hypot(sl.x - egol_r.x, sl.y - egol_r.y)
                            if d < VIEW_M and (best_d is None or d < best_d):
                                best_d = d
                                red_stop = (sl.x, sl.y)
                except Exception:
                    red_stop = None
                if red_stop is None:
                    red_crossed = False
                    wt.light_dist = 9.0                      # sandbox default — «far, none matters»
                wt.light_color = "red" if red_stop is not None else "green"
            if red_stop is not None and not rev_active:
                egol_r = ego.get_location()
                fwd_r = ego.get_transform().get_forward_vector()
                dxr, dyr = red_stop[0] - egol_r.x, red_stop[1] - egol_r.y
                d_stop = math.hypot(dxr, dyr)
                wt.light_dist = d_stop * U_PER_M
                if (dxr * fwd_r.x + dyr * fwd_r.y) > 0.0:
                    # paint the stop line where the DEPTH says that distance lies on the road —
                    # the field turns semantic 2 into the full-width WAIT wall (sandbox parity)
                    band = (np.abs(d_m - d_stop) < 2.0) & (sem_out == 1)
                    sem_out[band] = 2
                elif d_stop > 1.5 and not red_crossed and v_ms > 0.8:
                    kinds |= 2                   # ran the red — the world's own расплата, once
                    red_crossed = True
            # SURFACE — the body's own read (replaces the map-waypoint offroad oracle: probe
            # 2026-07-10 — kerb edge 126 MADs over the road's own baseline, pavement rolling a
            # sustained 365-MAD rumble). Jolt over the surface's OWN recent baseline (median +
            # 8·MAD of moving samples — the substrate-relative shape everywhere else): a
            # kerb/pothole/speed bump SPIKES → the surface toll, edge-gated (collisions own
            # their 0.5s); the pavement's rumble keeps wt.offroad up until the feeling
            # HABITUATES (the rolling window absorbs it) — биология, не карта.
            jolt = abs(float(imu_latest["az"]) - 9.81)
            if v_ms > 1.0:
                jolt_hist.append(jolt)
            if len(jolt_hist) >= 40:
                jh = np.asarray(jolt_hist)
                med_j = float(np.median(jh))
                mad_j = float(np.median(np.abs(jh - med_j))) + 1e-3
                # TWO bars off the same own-distribution: FEELING rough (8·MAD — wt.offroad,
                # habituates) vs a surface EVENT (30·MAD — the toll). The city road's own
                # texture spikes to ~15 MADs at pace (the first bar tolled ~1/s — a pain hose,
                # not a lesson); the kerb sits at 126 — event means СТУПЕНЬКА, not шершавость.
                if (jolt > med_j + 30.0 * mad_j and v_ms > 1.0
                        and (sim_time - last_hit_t) > 0.5 and (sim_time - last_jolt_t) > 0.5):
                    kinds |= 1                       # the surface bit — felt, not mapped
                    last_jolt_t = sim_time
                wt.offroad = bool(float(np.median(jh[-10:])) > med_j + 8.0 * mad_j)
            v = ego.get_velocity()
            if _pose_log is not None:
                try:
                    _tp = ego.get_transform()
                    # x,y,yaw = GT (oracle — scoring only). ay,gz = the body's OWN vestibular sense
                    # (lateral G + gyro yaw-rate), logged here for sync; the map reads THEM as the
                    # heading sensor, never the GT pose.
                    _pose_log.write(f"{ctr},{sim_time:.3f},{_tp.location.x:.3f},"
                                    f"{_tp.location.y:.3f},{_tp.rotation.yaw:.3f},"
                                    f"{imu_latest['ay']:.4f},{imu_latest['gz']:.4f}\n")
                except Exception:
                    pass
            speed_u = math.sqrt(v.x ** 2 + v.y ** 2) * U_PER_M
            wt.speed = speed_u / 2.6                         # telemetry family: world speed = u/s / s-gain
            wt.wheel = float(steer); wt.s += speed_u / 2.6 * (1.0 / fps)
            if kinds:
                wt.lap_crashes += 1
                ring.push_hit(kinds, min(1.5, speed_u / max(V_DESIGN_U, 1e-6)))
            retina = _to_retina(hi, S)
            ring.publish(ctr, _meta_from(wt, sim_time, 0.0, 52.0),
                         retina, near, sem_out, hi)
            if q_rgb_r is not None:                # ПАРА одного мгновения — субстрат заработает глубину
                try:
                    _rr = q_rgb_r.get(timeout=2.0)
                    _rt = np.frombuffer(_rr.raw_data, np.uint8
                                        ).reshape(cfg["h"], cfg["w"], 4)[:, :, [2, 1, 0]]
                    ring.publish_right(retina, np.ascontiguousarray(_rt), sem_out, ctr, sim_time)
                except Exception:
                    pass
            if ctr % 2 == 0:                       # chase-cam for the engine window — ~10Hz follow
                #                                    (every 15 ticks JUMPED ~10m between updates)
                try:
                    tf = ego.get_transform()
                    yaw = math.radians(tf.rotation.yaw)
                    spectator.set_transform(carla.Transform(
                        carla.Location(x=tf.location.x - 8.0 * math.cos(yaw),
                                       y=tf.location.y - 8.0 * math.sin(yaw),
                                       z=tf.location.z + 5.0),
                        carla.Rotation(pitch=-18.0, yaw=tf.rotation.yaw)))
                except Exception:
                    pass
            shared["frame"] = hi
            shared["ctr"] = ctr
            shared["sim"] = sim_time
            shared["v_u"] = speed_u
            now = time.perf_counter()
            el = now - t_prev; t_prev = now
            inst = 1.0 / max(el, 1e-3)
            fps_ema = inst if fps_ema is None else fps_ema * 0.9 + inst * 0.1
            ring.header[H_FPS_EMA] = min(fps_ema, fps)
    except Exception:
        try:
            from process.drive_host import H_ERROR
            ring.header[H_ERROR] = 1.0
        except Exception:
            pass
        traceback.print_exc()
    finally:
        try:
            if stop_evt is not None:
                stop_evt.set()
                time.sleep(0.15)
        except Exception:
            pass
        # ASYNC FIRST: if this process gets killed mid-cleanup, a world left in synchronous_mode
        # with no ticker freezes the whole simulator (the next client times out on connect — hit
        # exactly that after a 2s-wait kill). Actor sweep can fail later; the settings must not.
        try:
            world.apply_settings(original)
        except Exception:
            pass
        for a in actors:
            try:
                # a LISTENING sensor destroyed mid-stream is the classic UE4 crash-on-cleanup
                # (the engine died after every session — the «restart крэшит UE4» gotcha):
                # stop the stream first, then destroy
                if getattr(a, "is_listening", False):
                    a.stop()
            except Exception:
                pass
        for a in actors:
            try:
                a.destroy()
            except Exception:
                pass
        ring.close()
        shm.close()


if __name__ == "__main__":
    host_main(sys.argv[1], json.loads(sys.argv[2]))
