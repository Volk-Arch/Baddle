"""CARLA world host — world side of the drive ring (`world/drive_ring`): publishes the eye pair, the tick's senses (IMU of
the eye's frame, by frame number, like the pair), one touch count; reads motor. The substrate cannot tell it from a camera
or a record. Own interpreter (.venv-carla10, no torch), spawned by FreeRun: `python -m world.carla_host <shm_name> <cfg-json>`.
Two eyes — native renders of one blueprint, `CARLA_BASELINE_M` apart, toed out `CARLA_TOE_DEG`, one tick per pair; no
depth/semantic camera: depth is earned by the pair, the world's labels are no judge (`docs/eye.md` §11).
Виды касаний — судье логом позы (`BADDLE_POSE_LOG`: столкновение, толчок бордюра, пересечённая сплошная); телу — один счёт
касаний (эпизоды столкновения); бордюр тело чувствует само (вертикаль отолита).
Мир судьи начинается с покоя: в мире автопилота хост держит тормоз, пока кузов не простоит два мига (`MOMENT_S`), и лишь
тогда учитель (TM) берёт руль — постоянного хода отолит не чувствует.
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
from house.laws import MOMENT_S
from house.swallow import swallowed

#: Виды касаний — битами порознь, метки судьи (лог позы); телу — лишь счёт эпизодов столкновения.
HIT_STATIC = 1; HIT_KERB = 2; HIT_VEHICLE = 4; HIT_PAINT = 8; HIT_WALKER = 16
HIT_TOUCH = HIT_STATIC | HIT_VEHICLE | HIT_WALKER

#: Разнос глаз, м — закон источника.
CARLA_BASELINE_M = 0.12

#: Тяжесть мира, м/с² — закон источника; отолиты чувствуют её с разгоном, отделяет тело (`Body.sense`).
G_MS2 = 9.81

#: Поле камеры, град.
CARLA_FOV_DEG = 120.0
#: Разворот глаз наружу, град (левый −, правый +); поле пары ±(поле/2 + toe) = ±75° (`vision.eye.FIELD_HALF_DEG`).
CARLA_TOE_DEG = 15.0
#: Кадр камеры, пиксели — 16:9, как у записей; ширина выбрана: фокус 1034.6 при поле 120° ≈ 1024 у 2048 на 90°
#:   (`vision.optics.CAM`)
CAM_W_PX = 3584
CAM_H_PX = CAM_W_PX * 9 // 16

#: Камера на кузове, м (x вперёд, z вверх от корня) — объявление хоста.
CAM_X_M = 1.3
#: Глаза впереди оси поворота кузова, м — закон источника (`pivot`): корень кузова идёт так, будто он в 1.14 м впереди оси
#:   поворота (снос = atan(ω·L/v) на carla_live2048: p25…75 1.11…1.17 м, связь 0.995), камера — на `CAM_X_M` впереди корня
CARLA_PIVOT_M = CAM_X_M + 1.14
#: Отолиты впереди оси поворота кузова, м — закон источника (`otolith`): датчик ускорения хоста — у корня кузова
CARLA_OTOLITH_M = CARLA_PIVOT_M - CAM_X_M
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


def gear_of(neck: float) -> float:
    """ПЕРЕДАЧА МИРА ХОСТА — физика кузова, не тела: голова за четверть оборота (`neck`, рад) смотрит с зада кузова, и
    газ везёт назад (−1); иначе вперёд (+1). Ключом закона её получают тело живьём и запись (`world.record`)."""
    return -1.0 if abs(float(neck)) > 0.5 * math.pi else 1.0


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


#: Где движок — объявление хоста; конфиг кладёт `FreeRun` (`fps`, `waits`, `spawn`, `carla_port`; порт None — этот).
CARLA_HOST, CARLA_PORT = "127.0.0.1", 2000


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    from multiprocessing import shared_memory

    import carla

    from world.drive_ring import C_HEARTBEAT, C_NECK, DriveRing, _meta_from, _viewer_loop
    from types import SimpleNamespace

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=CAM_W_PX, h=CAM_H_PX)
    # всё падающее — в `try`: `finally` обязан снять numpy-виды кольца (иначе `BufferError` прячет причину)
    client = world = original = tm = None
    actors = []
    stop_evt = None
    _pose_log = None
    try:
        port = CARLA_PORT if cfg["carla_port"] is None else int(cfg["carla_port"])
        client = carla.Client(CARLA_HOST, port)
        client.set_timeout(15.0)
        try:
            world = client.get_world()
        except Exception as e:
            # ошибка в системной кодировке прячет причину
            raise RuntimeError(
                "CARLA НЕ ОТВЕЧАЕТ на "
                f"{CARLA_HOST}:{port} "
                f"({type(e).__name__}) — симулятор не запущен либо занят другим клиентом") from None
        original = world.get_settings()
        # лог позы — судье (истина мира, виды касаний, применённый акт, час публикации); тело его не видит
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
        # кузов тела — Charger (на нём выведены `CARLA_PIVOT_M` и `CARLA_OTOLITH_M`); нет его — громкий отказ, не чужой кузов
        vbps = bp.filter("vehicle.dodge.charger")
        if not vbps:
            raise RuntimeError("в движке нет vehicle.dodge.charger — кузова тела нет; чужим кузовом он не подменяется")
        vbp = vbps[0]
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
        # другие машины под TM, дальше 15 м от старта; не орган
        _npc = int(os.environ.get("BADDLE_TRAFFIC") or 0)
        if _autopilot or _npc > 0:
            tm = client.get_trafficmanager(8000)                 # один TM, в такт мира
            tm.set_synchronous_mode(True)
        if _autopilot:
            ego.apply_control(carla.VehicleControl(brake=1.0))   # учитель возьмёт руль после покоя кузова
        if _npc > 0:
            try:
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
                    car.set_autopilot(True, tm.get_port())
                    if os.environ.get("BADDLE_LIGHTS") == "0":
                        tm.ignore_lights_percentage(car, 100.0)
                    _put += 1
                print(f"[carla_host] другие на дороге: {_put} машин под TM", flush=True)
            except Exception as _e:
                print(f"[carla_host] другие на дороге не встали: {_e}", flush=True)
        spectator = world.get_spectator()          # chase cam

        # угол и высота глаза из кадра не выводятся — их объявляет ставящий камеру; зрение сюда не импортировать (нет torch)
        eyes: list = []

        def cam(y, yaw):
            """Глаз — камера на кузове: вбок `y`, м, разворот `yaw`, град."""
            cb = bp.find("sensor.camera.rgb")
            cb.set_attribute("image_size_x", str(CAM_W_PX))
            cb.set_attribute("image_size_y", str(CAM_H_PX))
            cb.set_attribute("fov", str(CARLA_FOV_DEG))
            # без размытия движения: умолчание движка смазывает кадр на всяком повороте шеи
            cb.set_attribute("motion_blur_intensity", "0.0")
            # rigid: no nod against the body
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=CAM_X_M, y=y, z=CAM_Z_M),
                                                      carla.Rotation(yaw=yaw)), attach_to=ego,
                                  attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            eyes.append((a, float(y), CAM_Z_M, float(yaw)))   # шея вертит вокруг левого
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return q

        q_rgb = cam(0.0, -CARLA_TOE_DEG)
        q_rgb_r = cam(CARLA_BASELINE_M, CARLA_TOE_DEG)
        hits: "queue.Queue" = queue.Queue()
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col); col.listen(hits.put)
        lane_q: "queue.Queue" = queue.Queue()
        lv = world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        actors.append(lv); lv.listen(lane_q.put)
        # IMU: ax·ay — otoliths, az — surface jolt, gz — yaw rate, gy — pitch rate (UE: nose up = −gy); read from the
        #   sensor, not (speed − prev)/dt; the surface is felt, the map is not asked. Очередью, как глаза: чувства тика —
        #   по номеру кадра, тем же законом, что пара
        q_imu: "queue.Queue" = queue.Queue()
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        imu.listen(q_imu.put)
        from collections import deque
        jolt_hist: "deque" = deque(maxlen=200)   # ~10 s — the surface's own baseline
        last_jolt_t = -9.0

        # закон источника: оптика, база ⊕ тело (высота глаза — камера над низом кузова, анатомия: её знают позой, не картой;
        #   полуширина; зад и перёд кузова от глаз, м; руки — на руле и педали, когда ведёт своя команда)
        _bb = ego.bounding_box
        rear_x = float(_bb.location.x) - float(_bb.extent.x)   # зад кузова, м от корня
        ring.init_header({"fov_deg": CARLA_FOV_DEG,
                          "eye_h": CAM_Z_M - (float(_bb.location.z) - float(_bb.extent.z)),
                          "baseline": CARLA_BASELINE_M, "toe": CARLA_TOE_DEG, "pivot": CARLA_PIVOT_M,
                          "otolith": CARLA_OTOLITH_M,
                          "half": float(_bb.extent.y), "rear": CAM_X_M - rear_x,
                          "front": float(_bb.location.x) + float(_bb.extent.x) - CAM_X_M,
                          "neck_rate": NECK_RATE_RAD_S, "gravity": G_MS2, "hands": 0.0 if _autopilot else 1.0})
        import threading
        shared: dict = {"frame": None, "ctr": None}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        # чувства тика — телу (тангаж — гироскоп, нос вверх +); поза кузова, ход и виды касаний — судье логом позы
        wt = SimpleNamespace(steer=0.0, throttle=0.0,          # применённый акт тика
                             g_lat=0.0, g_lon=0.0, g_vert=G_MS2, yaw_rate=0.0, pitch_rate=0.0, neck=0.0, gear=1.0)

        # прогрев: пока кузов садится на подвеску (≥ 2 тиков, ≤ 3 с); его IMU телу не идёт (рывок посадки — не нагрузка)
        world.tick()
        world.tick()
        for _ in range(int(3 * fps)):
            if abs(float(ego.get_velocity().z)) < 0.01:
                break
            world.tick()
        for q in (q_rgb, q_rgb_r, q_imu):
            while not q.empty():
                q.get_nowait()
        ctr = 0
        sim_time = 0.0
        # движок рисует прошлый тик (CARLA #9898) — кадр несёт мету прошлого тика
        _meta_prev, _sim_prev = None, 0.0
        head = Head()
        hb_grace = time.time() + 30.0
        last_hit_t = -9.0
        engaged, still_s = not _autopilot, 0.0          # своя нога ведёт с первого тика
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
                    throttle=max(0.0, pedal), brake=max(0.0, -pedal), reverse=gear_of(head.yaw) < 0.0,
                    steer=float(np.clip(steer, -1.0, 1.0))))
            elif not engaged:
                # мир судьи начинается с покоя: тормоз, пока кузов не простоит два мига, — потом руль берёт учитель
                ego.apply_control(carla.VehicleControl(brake=1.0))
                still_s = still_s + 1.0 / fps if v_ms < 0.05 else 0.0
                if still_s >= 2.0 * MOMENT_S - 1e-9:
                    ego.set_autopilot(True, tm.get_port())
                    if _route:
                        tm.set_route(ego, [_route] * 256)
                    if os.environ.get("BADDLE_LIGHTS") == "0":
                        tm.ignore_lights_percentage(ego, 100.0)
                    engaged = True
                    print(f"[carla_host] учитель взял руль после покоя {still_s:.2f} с — TM drives"
                          + (f" «{_route}» at every junction" if _route else ""), flush=True)
            head.step(float(ring.ctrl[C_NECK]), 1.0 / fps)
            wt.neck = head.yaw
            wt.gear = gear_of(head.yaw)                   # передача — факт мира телу ключом закона
            back = wt.gear < 0.0
            if head.yaw != 0.0:
                # вокруг левого глаза; `set_transform` датчика — мировой; поза = кузов ⊗ шея ⊗ toe, не сумма Эйлера
                _c, _s, _et = math.cos(head.yaw), math.sin(head.yaw), ego.get_transform()
                _mb = _rot_m(_et.rotation.pitch, _et.rotation.yaw, _et.rotation.roll)
                for _eye, _ey, _ez, _eyaw in eyes:
                    _ep, _eyw, _er = _rot_euler(_mb @ _rot_m(0.0, math.degrees(head.yaw) + _eyaw, 0.0))
                    _eye.set_transform(carla.Transform(
                        _et.transform(carla.Location(x=(rear_x if back else CAM_X_M) - _ey * _s, y=_ey * _c, z=_ez)),
                        carla.Rotation(pitch=_ep, yaw=_eyw, roll=_er)))
            f_tick = int(world.tick())
            sim_time += 1.0 / fps
            ctr += 1
            rgb = q_rgb.get(timeout=2.0)
            while rgb.frame < f_tick:                  # кадр тика — по его номеру; запоздавший кадр прогрева — мимо
                rgb = q_rgb.get(timeout=2.0)
            retina = np.frombuffer(rgb.raw_data, np.uint8).reshape(CAM_H_PX, CAM_W_PX, 4)     # `PLANES`
            kinds = 0
            contact = False
            while not hits.empty():
                ev = hits.get_nowait()
                contact = True
                other = getattr(ev, "other_actor", None)
                tid = getattr(other, "type_id", "") if other is not None else ""
                kinds |= HIT_VEHICLE if "vehicle" in tid else (HIT_WALKER if "walker" in tid else HIT_STATIC)
            if contact:
                ring.touch()                               # каждое касание — телу: ожидаемую боль глушит Пирс–Холл у учащегося
                if (sim_time - last_hit_t) <= 0.5:         # судье — эпизод касаний одной строкой
                    kinds = 0
                last_hit_t = sim_time
            while not lane_q.empty():
                ev = lane_q.get_nowait()
                # сплошная разметка — судье, порознь; краска не боль
                if any("Solid" in str(m.type)
                       for m in getattr(ev, "crossed_lane_markings", [])):
                    kinds |= HIT_PAINT
            m = q_imu.get(timeout=2.0)                 # чувства кадра глаза — по номеру кадра, как пара
            while m.frame < rgb.frame:
                m = q_imu.get(timeout=2.0)
            ax, ay, az = float(m.accelerometer.x), float(m.accelerometer.y), float(m.accelerometer.z)
            gy, gz = float(m.gyroscope.y), float(m.gyroscope.z)
            jolt = abs(az - G_MS2)
            wt.g_lat = ay                              # x вперёд, y вправо
            wt.g_lon = ax
            wt.yaw_rate = gz                           # рад/с
            wt.pitch_rate = -gy                        # нос вверх + (знак судит `carla_body_sense_probe`)
            wt.g_vert = az                             # вертикаль отолита — телу сырой; бордюр ниже — бит судье
            if v_ms > 1.0:
                jolt_hist.append(jolt)
            if len(jolt_hist) >= 40:
                jh = np.asarray(jolt_hist)
                med_j = float(np.median(jh))
                mad_j = float(np.median(np.abs(jh - med_j))) + 1e-3
                # surface event for the judge (HIT_KERB): past 30·MAD of the road's own texture (which spikes to ~8·MAD)
                if (jolt > med_j + 30.0 * mad_j and v_ms > 1.0
                        and (sim_time - last_hit_t) > 0.5 and (sim_time - last_jolt_t) > 0.5):
                    kinds |= HIT_KERB
                    last_jolt_t = sim_time
            _c = ego.get_control()                           # автопилот или своя команда
            wt.steer, wt.throttle = float(_c.steer), float(_c.throttle) - float(_c.brake)
            _meta_now = _meta_from(wt, sim_time)
            _meta_shown, _sim_shown = (_meta_now, sim_time) if _meta_prev is None else (_meta_prev, _sim_prev)
            _meta_prev, _sim_prev = _meta_now, sim_time
            ring.publish(ctr, _meta_shown)
            pub = float("nan")
            try:
                # пара одного тика: правый — по номеру кадра левого
                _rr = q_rgb_r.get(timeout=2.0)
                while _rr.frame < rgb.frame:
                    _rr = q_rgb_r.get(timeout=2.0)
                _rt = np.frombuffer(_rr.raw_data, np.uint8).reshape(CAM_H_PX, CAM_W_PX, 4)
                ring.publish_pair(retina, _rt, ctr, _sim_shown)
                pub = time.perf_counter()                    # час публикации — одни часы QPC с сервером (судье такта)
            except Exception:
                swallowed()
            if _pose_log is not None:
                # cols: 0 ctr · 1 t · 2 x · 3 y · 4 yaw (GT) · 5 ay · 6 gz · 7 |off| м · 8 off (вправо +) · 9 lane yaw ·
                #   10 junction 1/0 · 11 ход м/с · 12 тангаж · 13 крен (град., UE) · 14 руль · 15 педаль (газ − тормоз) ·
                #   16 задний ход 1/0 (применённые) · 17 виды касаний (`HIT_*`) · 18 час публикации пары (perf_counter)
                _tp, _v = ego.get_transform(), ego.get_velocity()
                try:                                         # полоса — у карты; нет её — nan
                    _wl = cmap.get_waypoint(_tp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                    _wo, _rv = _wl.transform.location, _wl.transform.get_right_vector()
                    lane = (_tp.location.distance(_wo), (_tp.location.x - _wo.x) * _rv.x + (_tp.location.y - _wo.y) * _rv.y,
                            float(_wl.transform.rotation.yaw), float(_wl.is_junction))
                except Exception:
                    lane = (float("nan"),) * 4
                    swallowed()
                _pose_log.write(f"{ctr},{sim_time:.3f},{_tp.location.x:.3f},{_tp.location.y:.3f},{_tp.rotation.yaw:.3f},"
                                f"{ay:.4f},{gz:.4f},{lane[0]:.3f},{lane[1]:.3f},{lane[2]:.3f},{lane[3]:.0f},"
                                f"{math.hypot(_v.x, _v.y):.4f},{_tp.rotation.pitch:.4f},{_tp.rotation.roll:.4f},"
                                f"{float(_c.steer):.6f},{float(_c.throttle) - float(_c.brake):.6f},{int(bool(_c.reverse))},"
                                f"{int(kinds)},{pub:.6f}\n")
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
            if tm is not None:
                tm.set_synchronous_mode(False)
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
