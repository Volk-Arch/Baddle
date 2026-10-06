"""CARLA world host — world side of the drive ring (`world/drive_ring`): publishes the eye pair, IMU, contact; reads motor.
The substrate cannot tell it from a camera or a record. Own interpreter (.venv-carla10, no torch), spawned by FreeRun:
`python -m world.carla_host <shm_name> <cfg-json>`.
Two eyes — native renders of one blueprint, `CARLA_BASELINE_M` apart, toed out `CARLA_TOE_DEG`, one tick per pair; no
depth/semantic camera: depth is earned by the pair, the world's labels are no judge (`docs/eye.md` §11).
Contact bits `HIT_*`: collision, kerb jolt, crossed solid marking — paint is told to the judge and does not hurt.
Throttle ∈ [−1, 1] = pedal (+gas, −brake); head past a quarter turn = reverse gear.
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import time

import numpy as np
from house.swallow import swallowed

EYE_H_M = 1.5                 # высота глаза, м — единица дальности, объявляет мир (ею снята media)
H_PER_M = 1.0 / EYE_H_M
#: Проектный темп, м/с — одно объявление на живой закон и закон записи.
V_DESIGN_MS = 8.3             # ≈ 30 km/h

#: Разнос глаз, м — закон источника.
CARLA_BASELINE_M = 0.12

#: Тяжесть мира, м/с² — закон источника; отолиты чувствуют её с разгоном, отделяет тело (`Body.feel`).
G_MS2 = 9.81

#: Поле камеры, град.
CARLA_FOV_DEG = 120.0
#: Разворот глаз наружу, град (левый −, правый +); поле пары ±(поле/2 + toe) = ±75° (`vision.eye.FIELD_HALF_DEG`).
CARLA_TOE_DEG = 15.0

#: Камера на кузове, м (x вперёд, z вверх от корня) — одно объявление на хост и `scripts/carla_live_capture.py`.
CAM_X_M = 1.3
# Шея: тяга — момент, не скорость: полная ~90°/с (взято человеческим), τ выхода на неё — масса головы (у человека
#   ~0.1…0.3 с); упор π.
NECK_RATE_RAD_S = 1.5
NECK_MAX_RAD = math.pi
NECK_TAU_S = 0.15
CAM_Z_M = 1.6


class Head:
    """Голова на шее — мир хоста: поворот с массой и упором; субстрат чувствует угол, тянет `C_NECK`."""

    __slots__ = ("yaw", "yaw_w")

    def __init__(self) -> None:
        self.yaw = self.yaw_w = 0.0      # рад, рад/с

    def step(self, pull_yaw: float, dt: float) -> None:
        """Тяга −1…1 (вправо +) за `dt`, с."""
        keep = math.exp(-float(dt) / NECK_TAU_S)
        py = max(-1.0, min(1.0, float(pull_yaw)))
        self.yaw_w = self.yaw_w * keep + py * NECK_RATE_RAD_S * (1.0 - keep)
        self.yaw += self.yaw_w * float(dt)
        if abs(self.yaw) >= NECK_MAX_RAD:
            self.yaw, self.yaw_w = math.copysign(NECK_MAX_RAD, self.yaw), 0.0   # упор


def _rot_m(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """UE-поворот (град) → 3×3 законом `carla.Transform.get_matrix` (столбцы: вперёд, вправо, вверх)."""
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                     [sp, -cp * sr, cp * cr]])


def _rot_euler(m: np.ndarray) -> tuple:
    """3×3 → (pitch, yaw, roll), град."""
    return (math.degrees(math.asin(max(-1.0, min(1.0, float(m[2, 0]))))), math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0]))),
            math.degrees(math.atan2(-float(m[2, 1]), float(m[2, 2]))))


def v_design_h(eye_h: float = EYE_H_M) -> float:
    """Темп, высот глаза/с; `× (1/h)`, не `/ h`: расходятся в последнем бите, заезд чувствителен."""
    return V_DESIGN_MS * (1.0 / max(float(eye_h), 1e-9))


V_DESIGN_H = v_design_h()     # высот глаза/с


#: Умолчания хоста одним словарём, дальше конфиг читается прямо; `w`·`h`, `fps`, `waits` кладёт `FreeRun`.
HOST_DEFAULTS = {"carla_host": "127.0.0.1", "carla_port": 2000, "spawn": None, "waits": False}


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    cfg = {**HOST_DEFAULTS, **cfg}
    from multiprocessing import shared_memory

    import carla

    from world.drive_ring import (C_HEARTBEAT, C_NECK, C_STOP, HIT_KERB, HIT_PAINT, HIT_STATIC, HIT_VEHICLE, HIT_WALKER,
                                    DriveRing, _meta_from, _viewer_loop)
    from types import SimpleNamespace

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"])
    # всё падающее — в `try`: `finally` обязан снять numpy-виды кольца (иначе `BufferError` прячет причину)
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
            # ошибка в системной кодировке прячет причину
            raise RuntimeError(
                "CARLA НЕ ОТВЕЧАЕТ на "
                f"{cfg['carla_host']}:{int(cfg['carla_port'])} "
                f"({type(e).__name__}) — симулятор не запущен либо занят другим клиентом") from None
        original = world.get_settings()
        # GT-pose log, env-gated
        _pose_log = (open(os.environ["BADDLE_POSE_LOG"], "w", buffering=1)
                     if os.environ.get("BADDLE_POSE_LOG") else None)
        fps = float(cfg["fps"])
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / fps
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        # sweep orphans of a previous session
        for a in world.get_actors().filter("*"):
            if str(getattr(a, "attributes", {}).get("role_name")).startswith("baddle_"):
                try:
                    a.destroy()
                except Exception:
                    swallowed()
        # the Charger; a Model 3 or any vehicle if absent
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*model3*")
               or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_ego")
        cmap = world.get_map()
        spawns = cmap.get_spawn_points()
        # `spawn` None — полоса у начала координат; индекс — точка спавна
        first = 0 if cfg["spawn"] is None else int(cfg["spawn"])
        ego = at = None
        for k in range(len(spawns)):
            at = spawns[(first + k) % len(spawns)]
            ego = world.try_spawn_actor(vbp, at)
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError("no free spawn point")
        actors.append(ego)
        try:
            # snap to the lane centre, along it
            wp = cmap.get_waypoint(carla.Location() if cfg["spawn"] is None else at.location, project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if wp is not None:
                tf = wp.transform
                print(f"[carla_host] старт: ({tf.location.x:.1f}, {tf.location.y:.1f}), курс {tf.rotation.yaw:.1f}°"
                      + ("" if cfg["spawn"] is None else f" — точка спавна {first}"), flush=True)
                tf.location.z += 0.3
                # ситуация судьи: поперёк полосы, град.
                tf.rotation.yaw += float(os.environ.get("BADDLE_SPAWN_YAW") or 0.0)
                ego.set_transform(tf)
                # ситуация судьи «объезд»: «м вперёд:м вправо от оси полосы»
                if os.environ.get("BADDLE_OBSTACLE"):
                    ahead, side = (float(x) for x in os.environ["BADDLE_OBSTACLE"].split(":"))
                    otf = wp.next(ahead)[0].transform
                    rv = otf.get_right_vector()
                    otf.location.x += rv.x * side
                    otf.location.y += rv.y * side
                    otf.location.z += 0.3
                    cars = [b for b in bp.filter("vehicle.*") if b.has_attribute("number_of_wheels")
                            and int(b.get_attribute("number_of_wheels")) == 4 and b.id != vbp.id]
                    cars[0].set_attribute("role_name", "baddle_obstacle")
                    car = world.try_spawn_actor(cars[0], otf)
                    if car is not None:
                        actors.append(car)
                        car.apply_control(carla.VehicleControl(hand_brake=True))
                    print(f"[carla_host] объезд: {cars[0].id} в {ahead:.0f} м, {side:+.1f} м от оси полосы — "
                          f"{'стоит' if car is not None else 'НЕ ВСТАЛА'}", flush=True)
        except Exception:
            swallowed()
        # TM drives — data-capture aid, never the product path
        _autopilot = bool(os.environ.get("BADDLE_AUTOPILOT"))
        # мир судьи ждёт глаз (судья меряет субстрат, не синхронизацию); живой мир кадров не ждёт
        _waits = bool(cfg["waits"])
        # поворот TM на каждом перекрёстке — круг
        _route = os.environ.get("BADDLE_ROUTE")
        if _autopilot:
            try:
                if _route:
                    tm_route = client.get_trafficmanager(8000)
                    tm_route.set_synchronous_mode(True)      # иначе TM не в такт
                    ego.set_autopilot(True, tm_route.get_port())
                    tm_route.set_route(ego, [_route] * 256)
                    if os.environ.get("BADDLE_LIGHTS") == "0":
                        tm_route.ignore_lights_percentage(ego, 100.0)
                else:
                    ego.set_autopilot(True)
                print("[carla_host] AUTOPILOT on — TM drives" + (f" «{_route}» at every junction" if _route else "")
                      + ", substrate observes + IMU logs", flush=True)
            except Exception as _e:
                print(f"[carla_host] autopilot failed: {_e}", flush=True)
        # другие машины под TM, дальше 15 м от старта; не орган
        _npc = int(os.environ.get("BADDLE_TRAFFIC") or 0)
        if _npc > 0:
            try:
                if tm_route is None:
                    tm_route = client.get_trafficmanager(8000)
                    tm_route.set_synchronous_mode(True)
                import random as _random
                _rng = _random.Random(0)
                _cars = [b for b in bp.filter("vehicle.*") if b.has_attribute("number_of_wheels")
                         and int(b.get_attribute("number_of_wheels")) == 4 and b.id != vbp.id]
                _near = sorted(spawns, key=lambda s: s.location.distance(at.location))
                _put = 0
                for s in _near:
                    if _put >= _npc:
                        break
                    if s.location.distance(at.location) < 15.0:
                        continue
                    b = _rng.choice(_cars)
                    b.set_attribute("role_name", "baddle_other")
                    car = world.try_spawn_actor(b, s)
                    if car is None:
                        continue
                    actors.append(car)
                    car.set_autopilot(True, tm_route.get_port())
                    if os.environ.get("BADDLE_LIGHTS") == "0":
                        tm_route.ignore_lights_percentage(car, 100.0)
                    _put += 1
                print(f"[carla_host] другие на дороге: {_put} машин под TM", flush=True)
            except Exception as _e:
                print(f"[carla_host] другие на дороге не встали: {_e}", flush=True)
        W, H = int(cfg["w"]), int(cfg["h"])
        spectator = world.get_spectator()          # chase cam

        # угол и высота глаза из кадра не выводятся — их объявляет ставящий камеру; зрение сюда не импортировать (нет torch)
        _CAM_FOV, _CAM_Z = CARLA_FOV_DEG, CAM_Z_M
        _BASE = CARLA_BASELINE_M

        eyes: list = []

        def cam(kind, w, h, x=CAM_X_M, z=_CAM_Z, yaw=0.0, y=0.0, fov=_CAM_FOV):
            cb = bp.find(kind)
            cb.set_attribute("image_size_x", str(w))
            cb.set_attribute("image_size_y", str(h))
            cb.set_attribute("fov", str(fov))
            # без размытия движения: умолчание движка смазывает кадр на всяком повороте шеи
            cb.set_attribute("motion_blur_intensity", "0.0")
            # rigid: no nod against the body
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=x, y=y, z=z),
                                                      carla.Rotation(yaw=yaw)), attach_to=ego,
                                  attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            eyes.append((a, float(y), float(z), float(yaw)))   # шея вертит вокруг левого
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return q

        q_rgb = cam("sensor.camera.rgb", W, H, yaw=-CARLA_TOE_DEG)
        eye_cam = actors[-1]
        q_rgb_r = cam("sensor.camera.rgb", W, H, y=_BASE, yaw=CARLA_TOE_DEG)
        hits: "queue.Queue" = queue.Queue()
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col); col.listen(hits.put)
        lane_q: "queue.Queue" = queue.Queue()
        lv = world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        actors.append(lv); lv.listen(lane_q.put)
        # IMU: ax·ay — otoliths, az — surface jolt, gz — yaw rate, gy — pitch rate (UE: nose up = −gy); read from the
        #   sensor, not (speed − prev)/dt; the surface is felt, the map is not asked
        imu_latest = {"az": G_MS2, "ay": 0.0, "gy": 0.0, "gz": 0.0, "ax": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        # рывок посадки — не нагрузка тела
        imu_from = {"frame": float("inf")}

        def _imu(m):
            if m.frame > imu_from["frame"]:
                imu_latest.update(ax=float(m.accelerometer.x), az=float(m.accelerometer.z),
                                  ay=float(m.accelerometer.y), gy=float(m.gyroscope.y), gz=float(m.gyroscope.z))
        imu.listen(_imu)
        from collections import deque
        jolt_hist: "deque" = deque(maxlen=200)   # ~10 s — the surface's own baseline
        last_jolt_t = -9.0

        def _eye_h_m() -> float:
            """Высота глаза над дорогой, м, покадрово; `EYE_H_M`, если мир молчит."""
            try:
                _cz = float(eye_cam.get_transform().location.z)
                _wp = world.get_map().get_waypoint(ego.get_transform().location)
                _h = _cz - float(_wp.transform.location.z) if _wp is not None else 0.0
                return _h if _h > 0.1 else float(EYE_H_M)
            except Exception:
                swallowed()
                return float(EYE_H_M)

        # закон источника: оптика, темп, высота глаза, база ⊕ тело (полуширина; зад и перёд кузова от глаз, м)
        _bb = ego.bounding_box
        rear_x = float(_bb.location.x) - float(_bb.extent.x)   # зад кузова, м от корня
        ring.init_header({"fov_deg": _CAM_FOV, "v_design": V_DESIGN_MS,
                          "eye_h": _eye_h_m(), "baseline": CARLA_BASELINE_M, "toe": CARLA_TOE_DEG,
                          "half": float(_bb.extent.y), "rear": CAM_X_M - rear_x,
                          "front": float(_bb.location.x) + float(_bb.extent.x) - CAM_X_M,
                          "neck_rate": NECK_RATE_RAD_S, "gravity": G_MS2})
        import threading
        shared: dict = {"frame": None, "ctr": None}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        # поза кузова (`pose_*`, град. UE) — только судье; телу тангаж — гироскоп, нос вверх +
        wt = SimpleNamespace(steer=0.0, throttle=0.0,          # применённый акт тика
                             speed=0.0, eye_h=_eye_h_m(), g_lat=0.0, g_lon=0.0, yaw_rate=0.0, pitch_rate=0.0,
                             pose_pitch=0.0, pose_roll=0.0, neck=0.0,
                             foreign=1.0 if _autopilot else 0.0)  # руль и педаль в чужих руках

        # прогрев: пока кузов садится на подвеску (≥ 2 тиков, ≤ 3 с); его IMU телу не идёт
        world.tick()
        _f = int(world.tick())
        for _ in range(int(3 * fps)):
            if abs(float(ego.get_velocity().z)) < 0.01:
                break
            _f = int(world.tick())
        imu_from["frame"] = _f
        for q in (q_rgb, q_rgb_r):
            while not q.empty():
                q.get_nowait()
        ctr = 0
        sim_time = 0.0
        # движок рисует прошлый тик (CARLA #9898) — кадр несёт мету прошлого тика
        _meta_prev, _sim_prev = None, 0.0
        head = Head()
        back = False
        hb_grace = time.time() + 30.0
        last_hit_t = -9.0
        while True:
            if _waits and ctr > 0:
                while ring.taken() < ctr:                  # глаз не взял кадр — мир стоит
                    _hb = float(ring.ctrl[C_HEARTBEAT])
                    if ring.read_ctrl()[2] or (_hb > 0 and time.time() > _hb + 10.0):
                        break
                    time.sleep(0.001)
            steer, throttle, stop = ring.read_ctrl()
            if stop:
                break
            hb = float(ring.ctrl[C_HEARTBEAT])
            if hb > 0:
                hb_grace = max(hb_grace, hb + 10.0)
            if time.time() > hb_grace:
                break
            v_now = ego.get_velocity()
            v_ms = math.sqrt(v_now.x ** 2 + v_now.y ** 2)
            pedal = float(np.clip(throttle, -1.0, 1.0))
            if not _autopilot:
                ego.apply_control(carla.VehicleControl(
                    throttle=max(0.0, pedal), brake=max(0.0, -pedal), reverse=abs(head.yaw) > 0.5 * math.pi,
                    steer=float(np.clip(steer, -1.0, 1.0))))
            head.step(float(ring.ctrl[C_NECK]), 1.0 / fps)
            wt.neck = head.yaw
            back = abs(head.yaw) > 0.5 * math.pi
            if head.yaw != 0.0:
                # вокруг левого глаза; `set_transform` датчика — мировой; поза = кузов ⊗ шея ⊗ toe, не сумма Эйлера
                _c, _s, _et = math.cos(head.yaw), math.sin(head.yaw), ego.get_transform()
                _mb = _rot_m(_et.rotation.pitch, _et.rotation.yaw, _et.rotation.roll)
                for _eye, _ey, _ez, _eyaw in eyes:
                    _ep, _eyw, _er = _rot_euler(_mb @ _rot_m(0.0, math.degrees(head.yaw) + _eyaw, 0.0))
                    _eye.set_transform(carla.Transform(
                        _et.transform(carla.Location(x=(rear_x if back else CAM_X_M) - _ey * _s, y=_ey * _c, z=_ez)),
                        carla.Rotation(pitch=_ep, yaw=_eyw, roll=_er)))
            world.tick()
            sim_time += 1.0 / fps
            ctr += 1
            rgb = q_rgb.get(timeout=2.0)
            retina = np.frombuffer(rgb.raw_data, np.uint8).reshape(H, W, 4)     # `PLANES`
            kinds = 0
            contact = False
            while not hits.empty():
                ev = hits.get_nowait()
                contact = True
                other = getattr(ev, "other_actor", None)
                tid = getattr(other, "type_id", "") if other is not None else ""
                kinds |= HIT_VEHICLE if "vehicle" in tid else (HIT_WALKER if "walker" in tid else HIT_STATIC)
            if contact:
                # one scrape episode = one lesson
                if (sim_time - last_hit_t) <= 0.5:
                    kinds = 0
                last_hit_t = sim_time
            while not lane_q.empty():
                ev = lane_q.get_nowait()
                # сплошная разметка — судье, порознь; краска не боль
                if any("Solid" in str(m.type)
                       for m in getattr(ev, "crossed_lane_markings", [])):
                    kinds |= HIT_PAINT
            jolt = abs(float(imu_latest["az"]) - G_MS2)
            wt.g_lat = float(imu_latest["ay"])         # x вперёд, y вправо
            wt.g_lon = float(imu_latest["ax"])
            wt.yaw_rate = float(imu_latest["gz"])      # рад/с
            wt.pitch_rate = -float(imu_latest["gy"])      # нос вверх + (знак судит `carla_body_sense_probe`)
            wt.eye_h = _eye_h_m()
            _rot = ego.get_transform().rotation
            wt.pose_pitch, wt.pose_roll = float(_rot.pitch), float(_rot.roll)
            if v_ms > 1.0:
                jolt_hist.append(jolt)
            if len(jolt_hist) >= 40:
                jh = np.asarray(jolt_hist)
                med_j = float(np.median(jh))
                mad_j = float(np.median(np.abs(jh - med_j))) + 1e-3
                # surface event: past 30·MAD of the road's own texture (which spikes to ~8·MAD)
                if (jolt > med_j + 30.0 * mad_j and v_ms > 1.0
                        and (sim_time - last_hit_t) > 0.5 and (sim_time - last_jolt_t) > 0.5):
                    kinds |= HIT_KERB
                    last_jolt_t = sim_time
            v = ego.get_velocity()
            if _pose_log is not None:
                try:
                    _tp = ego.get_transform()
                    # cols: ctr, t, x, y, yaw (GT), ay, gz, |off| м, off (вправо +), lane yaw, junction 1/0
                    _wl = cmap.get_waypoint(_tp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                    _off = _tp.location.distance(_wl.transform.location) if _wl is not None else float("nan")
                    _rv = _wl.transform.get_right_vector() if _wl is not None else None
                    _side = ((_tp.location.x - _wl.transform.location.x) * _rv.x
                             + (_tp.location.y - _wl.transform.location.y) * _rv.y) if _rv is not None else float("nan")
                    _lyaw = _wl.transform.rotation.yaw if _wl is not None else float("nan")
                    _junc = float(_wl.is_junction) if _wl is not None else float("nan")
                    _pose_log.write(f"{ctr},{sim_time:.3f},{_tp.location.x:.3f},"
                                    f"{_tp.location.y:.3f},{_tp.rotation.yaw:.3f},"
                                    f"{imu_latest['ay']:.4f},{imu_latest['gz']:.4f},{_off:.3f},{_side:.3f},{_lyaw:.3f},"
                                    f"{_junc:.0f}\n")
                except Exception:
                    swallowed()
            speed_u = math.sqrt(v.x ** 2 + v.y ** 2) * H_PER_M
            wt.speed = speed_u / 2.6                         # eye heights/s ÷ 2.6 (the judge scales back)
            _c = ego.get_control()                           # автопилот или своя команда
            wt.steer, wt.throttle = float(_c.steer), float(_c.throttle) - float(_c.brake)
            if kinds:
                ring.push_hit(kinds, min(1.5, speed_u / max(V_DESIGN_H, 1e-6)))
            _meta_now = _meta_from(wt, sim_time)
            _meta_shown, _sim_shown = (_meta_now, sim_time) if _meta_prev is None else (_meta_prev, _sim_prev)
            _meta_prev, _sim_prev = _meta_now, sim_time
            ring.publish(ctr, _meta_shown)
            try:
                # пара одного тика: правый — по номеру кадра левого
                _rr = q_rgb_r.get(timeout=2.0)
                while _rr.frame < rgb.frame:
                    _rr = q_rgb_r.get(timeout=2.0)
                _rt = np.frombuffer(_rr.raw_data, np.uint8).reshape(H, W, 4)
                ring.publish_pair(retina, _rt, ctr, _sim_shown)
            except Exception:
                swallowed()
            if ctr % 2 == 0:                       # chase cam, every other tick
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
    except Exception:
        traceback.print_exc()
    finally:
        try:
            if stop_evt is not None:
                stop_evt.set()
                time.sleep(0.15)
        except Exception:
            swallowed()
        # async first: a sync world without a ticker freezes the simulator
        try:
            if world is not None and original is not None:
                world.apply_settings(original)
        except Exception:
            swallowed()
        try:
            if tm_route is not None:
                tm_route.set_synchronous_mode(False)
        except Exception:
            swallowed()
        for a in actors:
            try:
                # stop a listening sensor before destroy — else the engine crashes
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
