"""CARLA world host — the world side of the drive ring (`process/drive_host.DriveRing`): the substrate samples frames
and writes motor through a seqlock ring and cannot tell a simulator from a camera or a record.

Runs on its own interpreter (.venv-carla10, Python 3.12 — the carla wheel's ABI; no torch), spawned by FreeRun:
    <.venv-carla10 python> -m process.carla_host <shm_name> <cfg-json>
The world presents what the body has: two eyes (native renders of one blueprint, `CARLA_BASELINE_M` apart, one tick
per pair), the IMU (canals ⊕ otoliths ⊕ surface jolt) and contact (collision ⊕ solid lane markings). No depth or
semantic camera: depth is earned by the pair, the world's labels are not a judge (`docs/eye.md` §11).
  ctrl      → throttle ∈ [−1, 1] is a target-pace lever; a P-controller with feedforward turns it into pedals
  sync mode → world.tick() paces the ring; the judge's world (`waits`) ticks only after the eye took the last frame
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import time

import numpy as np
from utils.swallow import swallowed

# Единица дальности — высота глаза; размах и темп объявляет мир, не занимая их у органов субстрата.
EYE_H_M = 1.5                 # объявленная высота глаза, м — та же, которой снята media
H_PER_M = 1.0 / EYE_H_M
_SPAN_H = 40.0                # размах мира в высотах глаза — даль, до которой он ищет свой светофор (`VIEW_M`)
#: Проектный темп, м/с — одно объявление на живой закон (`init_header`) и закон записи (`Recording.law`): тело живёт
#:   в метрах, и `Body.pace = |v| / v_design` честен только в одной единице.
V_DESIGN_MS = 8.3             # design pace ≈ 30 km/h city cruise, m/s

#: Разнос глаз этой стойки, м — объявление источника, не настройка.
CARLA_BASELINE_M = 0.12

#: Угол поля камеры, град.
CARLA_FOV_DEG = 90.0

#: Где камера стоит на кузове, м (x вперёд, z вверх от корня) — одно объявление на живой хост и запись живого мира
#:   (`scripts/carla_live_capture.py`).
CAM_X_M = 1.3
CAM_Z_M = 1.6



# Величины, зависящие от высоты глаза, — функции высоты: каждый мир подставляет свою.
def view_m(eye_h: float = EYE_H_M) -> float:
    """Размах мира в метрах: `_SPAN_H` высот того глаза, который снимает."""
    return float(_SPAN_H) * float(eye_h)


def v_design_h(eye_h: float = EYE_H_M) -> float:
    """Проектный темп в высотах глаза в секунду (`V_DESIGN_MS` своим глазом). Форма `× (1/h)`, а не `/ h`, нарочно:
    `8.3/1.5` и `8.3·(1/1.5)` расходятся в последнем бите, а заезд к нему чувствителен."""
    return V_DESIGN_MS * (1.0 / max(float(eye_h), 1e-9))


VIEW_M = view_m()             # свой глаз CARLA — для её же путей
V_DESIGN_H = v_design_h()     # телеметрия хоста (`push_hit`, `S_SPEED` у судьи), высот глаза в секунду


#: Умолчания хоста — одним словарём, дальше конфиг читается прямо (`.get` молчит, когда ключ перестали класть);
#:   кадр `w`·`h`, темп `fps` и `waits` кладёт прогон (`FreeRun`).
HOST_DEFAULTS = {"carla_host": "127.0.0.1", "carla_port": 2000, "spawn": None, "waits": False}


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    cfg = {**HOST_DEFAULTS, **cfg}
    from multiprocessing import shared_memory

    import carla

    from process.drive_host import (C_HEARTBEAT, C_STOP, H_FPS_EMA, DriveRing,
                                    _meta_from, _viewer_loop)
    from types import SimpleNamespace

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"])
    # всё, что может упасть, — внутри `try`: `finally` обязан снять numpy-виды кольца (`ring.close()`), иначе сборщик
    #   роняет `BufferError`, за которым не видно причины; `finally` терпит незаведённый мир
    client = world = original = tm_route = None
    actors = []
    stop_evt = None
    _pose_log = None
    try:
        client = carla.Client(cfg["carla_host"], int(cfg["carla_port"]))
        client.set_timeout(15.0)
        try:
            world = client.get_world()
        except Exception as e:
            # симулятор отвечает ошибкой в системной кодировке, и «мира нет» всплывает как `UnicodeDecodeError` —
            #   пересказываем причину
            raise RuntimeError(
                "CARLA НЕ ОТВЕЧАЕТ на "
                f"{cfg['carla_host']}:{int(cfg['carla_port'])} "
                f"({type(e).__name__}) — симулятор не запущен либо занят другим клиентом") from None
        original = world.get_settings()
        # optional GT-pose log for own-pose validation — env-gated, off in production (no file → no-op)
        _pose_log = (open(os.environ["BADDLE_POSE_LOG"], "w", buffering=1)
                     if os.environ.get("BADDLE_POSE_LOG") else None)
        fps = float(cfg["fps"])
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / fps
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        # sweep orphans of a previous session (a killed server leaves its ego parked on the spawn
        # point — the next spawn collides and the host dies before the first frame)
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name") == "baddle_ego":
                try:
                    a.destroy()
                except Exception:
                    swallowed()
        # the Charger: the longitudinal feedforward below (ff ≈ 0.28 + 0.045·v_t) was fitted on this body
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*model3*")
               or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_ego")
        cmap = world.get_map()
        spawns = cmap.get_spawn_points()
        # spawn None / −1: the point whose lane runs longest before a junction (waypoint walk) — the cold substrate gets
        # road before its first corner; an explicit index wins (probes pin their scenes)
        first = int(cfg["spawn"]) if cfg["spawn"] is not None else -1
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
            # snap to the nearest driving lane's centre, aligned along it: a spawn facing a kerb sends the cold
            # substrate onto the pavement in its first blind second
            wp = cmap.get_waypoint(ego.get_location(), project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if wp is not None:
                tf = wp.transform
                tf.location.z += 0.3
                ego.set_transform(tf)
        except Exception:
            swallowed()
        # autopilot (env `BADDLE_AUTOPILOT`): the Traffic Manager drives, the substrate still sees every frame and feels
        # the IMU — a data-capture aid, never the product path
        _autopilot = bool(os.environ.get("BADDLE_AUTOPILOT"))
        # мир судьи ждёт глаз: следующий тик — когда глаз взял прошлый кадр (судья меряет субстрат, а не синхронизацию);
        #   живой мир кадров не ждёт
        _waits = bool(cfg["waits"])
        # круг: `BADDLE_ROUTE` — поворот, который TM берёт на каждом перекрёстке; один поворот обходит квартал, и место
        #   встречается снова тем же курсом, без телепорта; без него автопилот блуждает
        _route = os.environ.get("BADDLE_ROUTE")
        if _autopilot:
            try:
                if _route:
                    tm_route = client.get_trafficmanager(8000)
                    tm_route.set_synchronous_mode(True)      # мир синхронный — без этого TM не идёт в такт
                    ego.set_autopilot(True, tm_route.get_port())
                    tm_route.set_route(ego, [_route] * 256)
                else:
                    ego.set_autopilot(True)
                print("[carla_host] AUTOPILOT on — TM drives" + (f" «{_route}» at every junction" if _route else "")
                      + ", substrate observes + IMU logs", flush=True)
            except Exception as _e:
                print(f"[carla_host] autopilot failed: {_e}", flush=True)
        W, H = int(cfg["w"]), int(cfg["h"])     # оба глаза — кадр камеры тела; зрителю отдаётся он же
        spectator = world.get_spectator()          # the engine window follows the ego (chase cam below)

        # Геометрию объявляет тот, кто ставит камеру: угол и высота глаза из кадра не выводятся, а входят в дальность из
        # плоскости пола `Z = h·f/(y − y₀)`, поэтому ставятся и объявляются одной строкой.
        # Зрительный адаптер здесь не импортировать: на `.venv-carla10` нет torch, импорт убьёт хост на старте.
        _CAM_FOV, _CAM_Z = CARLA_FOV_DEG, CAM_Z_M
        _BASE = CARLA_BASELINE_M                       # разнос глаз, м — геометрия источника

        def cam(kind, w, h, x=CAM_X_M, z=_CAM_Z, yaw=0.0, y=0.0):
            cb = bp.find(kind)
            cb.set_attribute("image_size_x", str(w))
            cb.set_attribute("image_size_y", str(h))
            cb.set_attribute("fov", str(_CAM_FOV))
            # rigid: a springy mount lets the camera nod against the body on every manoeuvre — the own hood then
            # wanders across the frame
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=x, y=y, z=z),
                                                      carla.Rotation(yaw=yaw)), attach_to=ego,
                                  attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return q

        q_rgb = cam("sensor.camera.rgb", W, H)
        # левый глаз — по имени: высоту глаза спрашиваем у мира по его позе (`_eye_h_m`)
        eye_cam = actors[-1]
        # второй глаз — тот же блюпринт и тот же кадр, на разнос глаз правее: пара — два родных рендера одной камеры
        q_rgb_r = cam("sensor.camera.rgb", W, H, y=_BASE)
        hits: "queue.Queue" = queue.Queue()
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col); col.listen(hits.put)
        lane_q: "queue.Queue" = queue.Queue()
        lv = world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        actors.append(lv); lv.listen(lane_q.put)
        # IMU — the body's own surface sense: the vertical jolt carries both a kerb entry (an event) and the sustained
        # rumble of a wrong surface; the body feels it, the map is not asked
        imu_latest = {"az": 9.81, "ay": 0.0, "gz": 0.0, "ax": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        # ax · ay = longitudinal · lateral specific force (otoliths), az = surface jolt, gz = yaw rate (canals) — read
        # from the sensor: otoliths sense acceleration, and (speed − prev)/dt would be circular.
        # рывок посадки на полосу и прикрепления датчика — не нагрузка тела: телу идут только отсчёты после прогрева
        #   (`imu_from` ставится после двух тиков)
        imu_from = {"frame": float("inf")}

        def _imu(m):
            if m.frame > imu_from["frame"]:
                imu_latest.update(ax=float(m.accelerometer.x), az=float(m.accelerometer.z),
                                  ay=float(m.accelerometer.y), gz=float(m.gyroscope.z))
        imu.listen(_imu)
        from collections import deque
        jolt_hist: "deque" = deque(maxlen=200)   # ~10 s of moving samples — the surface's own baseline
        last_jolt_t = -9.0

        def _eye_h_m() -> float:
            """Высота глаза над дорогой, м — спрошена у мира: смещение корня зависит от кузова, а высота дышит с уклоном
            и подвеской, поэтому едет покадрово. `EYE_H_M`, если мир не ответил."""
            try:
                _cz = float(eye_cam.get_transform().location.z)
                _wp = world.get_map().get_waypoint(ego.get_transform().location)
                _h = _cz - float(_wp.transform.location.z) if _wp is not None else 0.0
                return _h if _h > 0.1 else float(EYE_H_M)
            except Exception:
                swallowed()
                return float(EYE_H_M)

        # закон источника: `init_header` читает все четыре ключа
        ring.init_header({"fov_deg": _CAM_FOV, "v_design": V_DESIGN_MS,
                          "eye_h": _eye_h_m(), "baseline": CARLA_BASELINE_M})
        import threading
        shared: dict = {"frame": None, "ctr": None}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        # Что мир отдаёт телу с каждым кадром (`_meta_from`): полотно под колёсами, темп мира (телеметрия хоста для
        #   судьи), высоту глаза, вестибуляр с датчика (имена потребителя, `_feel_load`) и позу кузова.
        # Посадка — тангаж кузова: камера жёсткая и без своего наклона. В UE тангаж положителен носом вверх, поэтому
        #   наклон глаза вниз — `−pitch`, тот же знак, что у `Recording.seat_pitch`: под тормозом нос ныряет и
        #   `seat_pitch` растёт (судья — `carla_body_sense_probe` ①).
        wt = SimpleNamespace(steer=0.0, throttle=0.0,          # применённый акт этого тика (`get_control`)
                             offroad=False, speed=0.0, eye_h=_eye_h_m(), g_lat=0.0, g_lon=0.0, yaw_rate=0.0,
                             seat_pitch=0.0, roll=0.0)

        # прогрев — два тика: рывок посадки и прикрепления проживаются в них; их отсчёты IMU телу не идут (`imu_from`),
        #   кадры сливаются
        world.tick()
        imu_from["frame"] = int(world.tick())
        for q in (q_rgb, q_rgb_r):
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
        # red light: running it is bit 2 of `kinds`, the same channel as a crash — no «if red» in the substrate, the
        # world delivers the cost and belief learns red itself
        lights = world.get_actors().filter("traffic.traffic_light*")
        # Town10HD ships its lights frozen: a frozen red is an eternal wait, a frozen green never teaches — wake the cycle
        try:
            world.freeze_all_traffic_lights(False)
            for _tl in lights:
                _tl.set_green_time(8.0)
                _tl.set_red_time(6.0)
                _tl.set_yellow_time(1.5)
        except Exception:
            swallowed()
        red_stop = None            # (x, y) of my lane's stop line while its light is red
        red_crossed = False
        while True:
            if _waits and ctr > 0:
                while ring.taken() < ctr:                  # глаз ещё не взял прошлый кадр — мир стоит
                    _hb = float(ring.ctrl[C_HEARTBEAT])
                    if ring.read_ctrl()[2] or (_hb > 0 and time.time() > _hb + 10.0):
                        break                              # стоп или субстрат умолк — решит проверка ниже
                    time.sleep(0.001)
            steer, throttle, stop = ring.read_ctrl()
            if stop:
                break
            hb = float(ring.ctrl[C_HEARTBEAT])
            if hb > 0:
                hb_grace = max(hb_grace, hb + 10.0)
            if time.time() > hb_grace:
                break
            # the ctrl throttle is a target-pace lever, not a pedal (a raw brake pins the car to a kerb): target =
            # (1 + t)/2 · V_DESIGN_MS, t = −1 → stop; a longitudinal P-controller turns it into CARLA pedals
            v_now = ego.get_velocity()
            v_ms = math.sqrt(v_now.x ** 2 + v_now.y ** 2)
            target_ms = max(0.0, (1.0 + float(throttle)) * 0.5 * V_DESIGN_MS)
            if sim_time < 1.5:
                target_ms = min(target_ms, 1.2)  # eyes open before the gas: the field needs its first ticks
            # spinal reverse — the host's own reflex: a nose pinned against a kerb and still asking to move backs out
            # blind for 0.9 s (a reflex needs no view)
            now_s = sim_time
            # pinned = asking to move and the body not answering (efference vs afference), after a hit or without one:
            # a nose against a kerb below the camera's view pushes silently. A red light keeps the target low, so the
            # longer patience can't false-fire there.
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
            rev_active = now_s < reverse_until
            # под автопилотом ведёт TM — субстрат смотрит и чувствует, но руля не касается
            if not _autopilot and rev_active:               # the spinal net
                ego.apply_control(carla.VehicleControl(
                    throttle=0.55, reverse=True,            # Chaos launches lazily: less throttle backs out too slowly
                    steer=float(np.clip(-steer, -1.0, 1.0))))
            elif not _autopilot:
                err = target_ms - v_ms
                # Chaos drivetrain needs feedforward (pure P sags far below target): hold-map ff ≈ 0.28 + 0.045·v_target,
                # P closes the residual; below 1 m/s pure P — the dead-stop creep must stay a creep
                ff = (0.28 + 0.045 * target_ms) if target_ms > 1.0 else 0.0
                ego.apply_control(carla.VehicleControl(
                    throttle=float(np.clip(ff + 0.15 * err, 0.0, 0.85)),
                    brake=float(np.clip(-0.35 * err, 0.0, 1.0)) if err < -0.3 else 0.0,
                    steer=float(np.clip(steer, -1.0, 1.0))))
            world.tick()
            sim_time += 1.0 / fps
            ctr += 1
            rgb = q_rgb.get(timeout=2.0)
            retina = np.frombuffer(rgb.raw_data, np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]].copy()
            kinds = 0
            contact = False
            while not hits.empty():
                ev = hits.get_nowait()
                contact = True
                other = getattr(ev, "other_actor", None)
                tid = getattr(other, "type_id", "") if other is not None else ""
                kinds |= 4 if "vehicle" in tid else (16 if "walker" in tid else 1)
            if contact:
                # contact episode edge: a car pinned against a kerb fires the sensor every tick; scraping the same body
                # is one lesson
                if (sim_time - last_hit_t) > 0.5:
                    pass                                     # fresh episode → kinds stays
                else:
                    kinds = 0                                # continuing scrape → already told
                last_hit_t = sim_time
            while not lane_q.empty():
                ev = lane_q.get_nowait()
                # solid markings = the paint-discipline lesson; the kerb is felt by the IMU (below)
                if any("Solid" in str(m.type)
                       for m in getattr(ev, "crossed_lane_markings", [])):
                    kinds |= 1
            # every 15 ticks: the nearest red light whose stop line controls my lane (same road and lane id); the
            # crossing check below runs per tick off this cache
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
                            # my lane's light only: a neighbour lane's red (a turn section) must not
                            # stop me while my own light is green; changing lanes changes my light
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
            if red_stop is not None and not rev_active:
                egol_r = ego.get_location()
                fwd_r = ego.get_transform().get_forward_vector()
                dxr, dyr = red_stop[0] - egol_r.x, red_stop[1] - egol_r.y
                d_stop = math.hypot(dxr, dyr)
                if ((dxr * fwd_r.x + dyr * fwd_r.y) <= 0.0 and d_stop > 1.5 and not red_crossed
                        and v_ms > 0.8):
                    kinds |= 2                   # ran the red — the world's own расплата, once
                    red_crossed = True
            # surface: vertical jolt over the surface's own recent baseline (median + k·MAD of moving samples) — a kerb,
            # pothole or bump spikes → the surface toll, edge-gated; a rough surface keeps `wt.offroad` up until the
            # rolling window habituates to it
            jolt = abs(float(imu_latest["az"]) - 9.81)
            # перегрузка — отолит этого тика с датчика, не разность скоростей; оси кузова CARLA: x вперёд, y вправо
            #   (знаки по построению; судья — `scripts/carla_body_sense_probe.py`)
            wt.g_lat = float(imu_latest["ay"])
            wt.g_lon = float(imu_latest["ax"])
            # полукружные каналы — гироскоп напрямую, рад/с; `g_lat / v` много шумнее
            wt.yaw_rate = float(imu_latest["gz"])
            wt.eye_h = _eye_h_m()          # дышит с уклоном и подвеской
            # посадка и крен — с позы кузова этого тика, рад (знак посадки — у объявления `wt`)
            _rot = ego.get_transform().rotation
            wt.seat_pitch = math.radians(-float(_rot.pitch))
            wt.roll = math.radians(float(_rot.roll))
            if v_ms > 1.0:
                jolt_hist.append(jolt)
            if len(jolt_hist) >= 40:
                jh = np.asarray(jolt_hist)
                med_j = float(np.median(jh))
                mad_j = float(np.median(np.abs(jh - med_j))) + 1e-3
                # two bars off the same own distribution: feeling rough (8·MAD, `wt.offroad`, habituates) vs a surface
                # event (30·MAD, the toll) — the road's own texture spikes past 8·MAD at pace; an event is a step,
                # not roughness
                if (jolt > med_j + 30.0 * mad_j and v_ms > 1.0
                        and (sim_time - last_hit_t) > 0.5 and (sim_time - last_jolt_t) > 0.5):
                    kinds |= 1                       # the surface bit — felt, not mapped
                    last_jolt_t = sim_time
                wt.offroad = bool(float(np.median(jh[-10:])) > med_j + 8.0 * mad_j)
            v = ego.get_velocity()
            if _pose_log is not None:
                try:
                    _tp = ego.get_transform()
                    # x, y, yaw = ground truth (scoring only); ay, gz = the body's own vestibular sense, logged for sync
                    _pose_log.write(f"{ctr},{sim_time:.3f},{_tp.location.x:.3f},"
                                    f"{_tp.location.y:.3f},{_tp.rotation.yaw:.3f},"
                                    f"{imu_latest['ay']:.4f},{imu_latest['gz']:.4f}\n")
                except Exception:
                    swallowed()
            speed_u = math.sqrt(v.x ** 2 + v.y ** 2) * H_PER_M
            wt.speed = speed_u / 2.6                         # host telemetry: eye heights/s ÷ 2.6 (the judge scales back)
            _c = ego.get_control()                           # чем вели машину: автопилот или своя команда — одним каналом
            wt.steer, wt.throttle = float(_c.steer), float(_c.throttle) - float(_c.brake)
            if kinds:
                ring.push_hit(kinds, min(1.5, speed_u / max(V_DESIGN_H, 1e-6)))
            ring.publish(ctr, _meta_from(wt, sim_time), retina)
            try:                                   # пара одного тика — субстрат заработает глубину
                # правый берётся по номеру кадра левого: отстав в очереди, он дал бы на ходу пару из двух разных мест
                _rr = q_rgb_r.get(timeout=2.0)
                while _rr.frame < rgb.frame:
                    _rr = q_rgb_r.get(timeout=2.0)
                _rt = np.frombuffer(_rr.raw_data, np.uint8
                                    ).reshape(H, W, 4)[:, :, [2, 1, 0]]
                ring.publish_right(retina, np.ascontiguousarray(_rt), ctr, sim_time)
            except Exception:
                swallowed()
            if ctr % 2 == 0:                       # chase-cam for the engine window, every other tick
                try:
                    tf = ego.get_transform()
                    yaw = math.radians(tf.rotation.yaw)
                    spectator.set_transform(carla.Transform(
                        carla.Location(x=tf.location.x - 8.0 * math.cos(yaw),
                                       y=tf.location.y - 8.0 * math.sin(yaw),
                                       z=tf.location.z + 5.0),
                        carla.Rotation(pitch=-18.0, yaw=tf.rotation.yaw)))
                except Exception:
                    swallowed()
            shared["frame"] = retina
            shared["ctr"] = ctr
            now = time.perf_counter()
            el = now - t_prev; t_prev = now
            inst = 1.0 / max(el, 1e-3)
            fps_ema = inst if fps_ema is None else fps_ema * 0.9 + inst * 0.1
            ring.header[H_FPS_EMA] = min(fps_ema, fps)
    except Exception:
        traceback.print_exc()                     # the runner sees the death itself (`proc.poll()`), the cause is here
    finally:
        try:
            if stop_evt is not None:
                stop_evt.set()
                time.sleep(0.15)
        except Exception:
            swallowed()
        # async first: if this process is killed mid-cleanup, a world left in synchronous mode with no ticker freezes
        # the simulator (the next client times out on connect); the actor sweep may fail, the settings must not
        try:
            if world is not None and original is not None:   # мир мог не завестись вовсе
                world.apply_settings(original)
        except Exception:
            swallowed()
        try:
            if tm_route is not None:                          # круг ставил TM в такт мира — вернуть
                tm_route.set_synchronous_mode(False)
        except Exception:
            swallowed()
        for a in actors:
            try:
                # a listening sensor destroyed mid-stream crashes the engine on cleanup: stop the stream first
                if getattr(a, "is_listening", False):
                    a.stop()
            except Exception:
                swallowed()
        for a in actors:
            try:
                a.destroy()
            except Exception:
                swallowed()
        ring.close()
        shm.close()


if __name__ == "__main__":
    host_main(sys.argv[1], json.loads(sys.argv[2]))
