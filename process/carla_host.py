"""CARLA world host — the world side of the drive ring (`process/drive_host.DriveRing`): the substrate samples frames
and writes motor through a seqlock ring and cannot tell a simulator from a camera or a record.

Runs on its own interpreter (.venv-carla10, Python 3.12 — the carla wheel's ABI; no torch), spawned by FreeRun:
    <.venv-carla10 python> -m process.carla_host <shm_name> <cfg-json>
The world presents what the body has: two eyes (native renders of one blueprint, `CARLA_BASELINE_M` apart, one tick
per pair), the IMU (canals ⊕ otoliths ⊕ surface jolt) and contact — collision, kerb jolt and a crossed solid marking
as separate bits (`drive_host.HIT_*`): paint is told to the judge and does not hurt. No depth or
semantic camera: depth is earned by the pair, the world's labels are not a judge (`docs/eye.md` §11).
  ctrl      → throttle ∈ [−1, 1] is the body's PEDAL: plus is gas, minus is brake — the feet belong to the body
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
# Шея тела: как быстро полная тяга поворачивает голову и докуда она поворачивается — геометрия тела, как высота глаза
#   (взяты человеческими: удобный поворот головы ~90°/с, предел ~70°); чем шея отвечает тяге, мышца проживает сама.
#   У ГОЛОВЫ ЕСТЬ МАССА: тяга мышцы — момент, а не скорость; скорость поворота выходит на тягу за `NECK_TAU_S` (момент
#   инерции головы к вязкости шеи, у человека ~0.1…0.3 с). ⊗ Голова без массы (тяга = скорость сразу): прожитый лаг мышцы —
#   один тик, петля «шея гасит отклонение глаза» шла с постоянной 0.15 с, и голова металась за каждой фиксацией на полной
#   скорости (живьём 09-20, нога учителя: 37% шагов голова шла быстрее 2.5°/шаг, объяснённое поля 0.54 → 0.27)
NECK_RATE_RAD_S = 1.5
NECK_MAX_RAD = 1.2
NECK_TAU_S = 0.15
#: ГОЛОВА — ТЕЛО НА ШЕЕ (09-23; Игорь 09-22: «в углу центробежная сила выносит голову наружу, шея её держит и на выходе
#:   отпускает»). Бросок кузова уводит голову на упругой шее: боковой — НАКЛОНОМ к наружному плечу (у пассажира она уходит туда
#:   сама, с запаздыванием, а водитель держит её и наклоняет в поворот — Wada et al. 2012, Human Factors 54: 226; у водителя
#:   наклон следует видимой кривизне дороги, не силе — Zikovitz & Harris 1999, Ergonomics 42: 740), продольный — КИВКОМ
#:   (торможение — подбородок вниз, разгон — назад). Наклон и кивок — вторая и третья оси той же шеи: полная тяга ведёт голову
#:   с той же скоростью, что поворачивает (`NECK_RATE_RAD_S`), масса та же (`NECK_TAU_S`), упоры — `TILT_MAX_RAD` ·
#:   `NOD_MAX_RAD`; расслабленная шея сама приходит к равновесию под нагрузкой за `NECK_RELAX_S`, и это равновесие — уход
#:   головы на `NECK_LOAD` радиан на каждый м/с² броска (взято по порядку величины пассивного крена головы пассажира: градусы
#:   при 0.2 g; шея одна — упругость одна на обе оси). У поворота головы нагрузки нет: центр масс головы почти на его оси
TILT_MAX_RAD = 0.7                   # докуда голова наклоняется к плечу — ~40°, человеческий диапазон
NOD_MAX_RAD = 0.7                    # докуда голова кивает вперёд и назад — ~40°, человеческий удобный диапазон
NECK_LOAD = 0.037                    # пассивный уход головы, рад на м/с² броска: ~4° при 1.9 м/с²
NECK_RELAX_S = 0.5                   # за сколько расслабленная шея приходит к равновесию под нагрузкой, с (у пассажира — с запаздыванием)
NECK_PIVOT_M = 0.2                   # ось наклона и кивка — на столько ниже глаз (нижний шейный отдел), м
CAM_Z_M = 1.6


class Head:
    """Голова на шее — мир хоста, не орган субстрата: три оси — поворот, наклон к плечу и кивок; у всех масса (скорость
    выходит на тягу мышцы за `NECK_TAU_S`) и упор (упор гасит скорость). Наклон ещё валит боковой бросок кузова, кивок —
    продольный, и обе держит упругость шеи. Субстрат чувствует углы (проприоцепция шеи) и тянет мышцами (`C_NECK` · `C_TILT`
    · `C_NOD`); нагрузки числом он не получает — голова ей просто уходит."""

    __slots__ = ("yaw", "yaw_w", "tilt", "tilt_w", "nod", "nod_w")

    def __init__(self) -> None:
        self.yaw = self.yaw_w = self.tilt = self.tilt_w = self.nod = self.nod_w = 0.0   # углы на туловище, рад, и скорости, рад/с

    def step(self, pull_yaw: float, pull_tilt: float, pull_nod: float, g_lat: float, g_lon: float, dt: float) -> None:
        """Тик мира: тяги мышц −1…1 (поворот вправо · наклон к правому плечу · подбородок вниз — плюс), бросок кузова, м/с²:
        боковой вправо — плюс (в правом повороте голову валит влево, к наружному плечу), продольный вперёд — плюс (торможение —
        минус: голова кивает вперёд)."""
        keep = math.exp(-float(dt) / NECK_TAU_S)
        py = max(-1.0, min(1.0, float(pull_yaw)))
        self.yaw_w = self.yaw_w * keep + py * NECK_RATE_RAD_S * (1.0 - keep)
        self.yaw, self.yaw_w = self._stop(self.yaw + self.yaw_w * float(dt), self.yaw_w, NECK_MAX_RAD)
        self.tilt, self.tilt_w = self._loaded(self.tilt, self.tilt_w, pull_tilt, g_lat, keep, dt, TILT_MAX_RAD)
        self.nod, self.nod_w = self._loaded(self.nod, self.nod_w, pull_nod, g_lon, keep, dt, NOD_MAX_RAD)

    @classmethod
    def _loaded(cls, angle: float, rate: float, pull: float, throw: float, keep: float, dt: float, limit: float) -> tuple:
        """Ось под нагрузкой: скорость выходит на тягу мышцы за массу головы, а упругость шеи тянет её к равновесию под
        броском — уходу на `NECK_LOAD` против броска."""
        want = max(-1.0, min(1.0, float(pull))) * NECK_RATE_RAD_S - (angle + NECK_LOAD * float(throw)) / NECK_RELAX_S
        rate = rate * keep + want * (1.0 - keep)
        return cls._stop(angle + rate * float(dt), rate, limit)

    @staticmethod
    def _stop(angle: float, rate: float, limit: float) -> tuple:
        if abs(angle) >= limit:
            return math.copysign(limit, angle), 0.0                   # упор шеи гасит скорость
        return angle, rate


# Величины, зависящие от высоты глаза, — функции высоты: каждый мир подставляет свою.
def v_design_h(eye_h: float = EYE_H_M) -> float:
    """Проектный темп в высотах глаза в секунду (`V_DESIGN_MS` своим глазом). Форма `× (1/h)`, а не `/ h`, нарочно:
    `8.3/1.5` и `8.3·(1/1.5)` расходятся в последнем бите, а заезд к нему чувствителен."""
    return V_DESIGN_MS * (1.0 / max(float(eye_h), 1e-9))


V_DESIGN_H = v_design_h()     # телеметрия хоста (`push_hit`, `S_SPEED` у судьи), высот глаза в секунду


#: Умолчания хоста — одним словарём, дальше конфиг читается прямо (`.get` молчит, когда ключ перестали класть);
#:   кадр `w`·`h`, темп `fps` и `waits` кладёт прогон (`FreeRun`).
HOST_DEFAULTS = {"carla_host": "127.0.0.1", "carla_port": 2000, "spawn": None, "waits": False}


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    cfg = {**HOST_DEFAULTS, **cfg}
    from multiprocessing import shared_memory

    import carla

    from process.drive_host import (C_HEARTBEAT, C_NECK, C_NOD, C_REVERSE, C_STOP, C_TILT, HIT_KERB, HIT_PAINT, HIT_STATIC,
                                    HIT_VEHICLE, HIT_WALKER, DriveRing, _meta_from, _viewer_loop)
    from types import SimpleNamespace

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"], ww=cfg["ww"], wh=cfg["wh"])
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
            if str(getattr(a, "attributes", {}).get("role_name")).startswith("baddle_"):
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
        # маршрут — точкой старта: `spawn` None — полоса у начала координат мира (первый маршрут живого судьи и всех живых
        #   записей: квартал с четырьмя правыми поворотами); индекс — эта точка спавна карты (второй маршрут — кольцо с
        #   изгибами вне перекрёстков)
        first = 0 if cfg["spawn"] is None else int(cfg["spawn"])
        ego = at = None
        for k in range(len(spawns)):           # the wanted point first, then walk the list
            at = spawns[(first + k) % len(spawns)]
            ego = world.try_spawn_actor(vbp, at)
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError("no free spawn point")
        actors.append(ego)
        try:
            # snap to the driving lane's centre, aligned along it: a spawn facing a kerb sends the cold substrate onto
            # the pavement in its first blind second. ⊗ `ego.get_location()`: до первого тика синхронного мира это
            # (0, 0, 0) — тело прилипало к полосе у начала координат при ЛЮБОЙ точке спавна
            wp = cmap.get_waypoint(carla.Location() if cfg["spawn"] is None else at.location, project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if wp is not None:
                tf = wp.transform
                print(f"[carla_host] старт: ({tf.location.x:.1f}, {tf.location.y:.1f}), курс {tf.rotation.yaw:.1f}°"
                      + ("" if cfg["spawn"] is None else f" — точка спавна {first}"), flush=True)
                tf.location.z += 0.3
                # ситуация судьи «носом к стене»: тело ставится поперёк полосы (градусы от её оси)
                tf.rotation.yaw += float(os.environ.get("BADDLE_SPAWN_YAW") or 0.0)
                ego.set_transform(tf)
                # ситуация судьи «объезд» (роадмап 52): машина стоит в полосе тела — `BADDLE_OBSTACLE` = «метров
                #   вперёд:метров вправо от оси полосы»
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
                    if os.environ.get("BADDLE_LIGHTS") == "0":   # короткая цепочка судьи: учитель не стоит на красном
                        tm_route.ignore_lights_percentage(ego, 100.0)
                else:
                    ego.set_autopilot(True)
                print("[carla_host] AUTOPILOT on — TM drives" + (f" «{_route}» at every junction" if _route else "")
                      + ", substrate observes + IMU logs", flush=True)
            except Exception as _e:
                print(f"[carla_host] autopilot failed: {_e}", flush=True)
        # ДРУГИЕ НА ДОРОГЕ (судья элементарных реакций, Игорь 09-23: «главное, чтобы не сталкивалось с другими»; env
        #   `BADDLE_TRAFFIC` = сколько машин): живые машины под Traffic Manager в такт мира, на ближайших к старту точках спавна
        #   дальше 15 м; ведут себя сами, красный свет — как у учителя (`BADDLE_LIGHTS`); органом не являются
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
        # ИНСТРУКТОР С ДВОЙНЫМ УПРАВЛЕНИЕМ (env `BADDLE_INSTRUCTOR` = сколько метров от оси полосы он терпит; маршрут —
        #   `BADDLE_ROUTE`): ведёт СВОЯ нога; ушла с полосы — руль берёт TM и возвращает тело на ось, вернул и выровнял —
        #   отдаёт. Идеальный учитель никогда не показывает поз, в которые попадает ученик (мерено 09-20: посул вида в изгибе —
        #   шаблон вида учителя, недорулил на 6° → посул гаснет); инструктор показывает именно их, и возврат тело ЧУВСТВУЕТ —
        #   поворотом каналов, тем же уроком «поворот с тех пор». У субстрата правок нет: так учат водить людей
        _instr = (float(os.environ["BADDLE_INSTRUCTOR"]) if os.environ.get("BADDLE_INSTRUCTOR") and not _autopilot else None)
        _tm_i, _holds, _calm, _takes = None, False, 0, 0
        if _instr is not None:
            _tm_i = client.get_trafficmanager(8000)
            _tm_i.set_synchronous_mode(True)
            print(f"[carla_host] ИНСТРУКТОР: берёт руль дальше {_instr:.1f} м от оси полосы, отдаёт на оси", flush=True)
        W, H = int(cfg["w"]), int(cfg["h"])     # оба глаза — кадр камеры тела; зрителю отдаётся он же
        WW, WH, WFOV = int(cfg["ww"]), int(cfg["wh"]), float(cfg["wfov"])   # периферия — широкая камера тела
        spectator = world.get_spectator()          # the engine window follows the ego (chase cam below)

        # Геометрию объявляет тот, кто ставит камеру: угол и высота глаза из кадра не выводятся, а входят в дальность из
        # плоскости пола `Z = h·f/(y − y₀)`, поэтому ставятся и объявляются одной строкой.
        # Зрительный адаптер здесь не импортировать: на `.venv-carla10` нет torch, импорт убьёт хост на старте.
        _CAM_FOV, _CAM_Z = CARLA_FOV_DEG, CAM_Z_M
        _BASE = CARLA_BASELINE_M                       # разнос глаз, м — геометрия источника

        eyes: list = []

        def cam(kind, w, h, x=CAM_X_M, z=_CAM_Z, yaw=0.0, y=0.0, fov=_CAM_FOV):
            cb = bp.find(kind)
            cb.set_attribute("image_size_x", str(w))
            cb.set_attribute("image_size_y", str(h))
            cb.set_attribute("fov", str(fov))
            # rigid: a springy mount lets the camera nod against the body on every manoeuvre — the own hood then
            # wanders across the frame
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=x, y=y, z=z),
                                                      carla.Rotation(yaw=yaw)), attach_to=ego,
                                  attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            eyes.append((a, float(y), float(z)))          # глаза головы: шея поворачивает их вокруг левого глаза и наклоняет
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return q

        q_rgb = cam("sensor.camera.rgb", W, H)
        # левый глаз — по имени: высоту глаза спрашиваем у мира по его позе (`_eye_h_m`)
        eye_cam = actors[-1]
        # второй глаз — тот же блюпринт и тот же кадр, на разнос глаз правее: пара — два родных рендера одной камеры
        q_rgb_r = cam("sensor.camera.rgb", W, H, y=_BASE)
        # периферия — широкая камера там же, где острая (те же x · z · курс): свои у неё только угол и размер
        #   (`adapters.eye.WIDE_CAM` — камера тела); сетчатка одна на обе, клетку вне острого кадра читает она
        q_wide = cam("sensor.camera.rgb", WW, WH, fov=WFOV)
        hits: "queue.Queue" = queue.Queue()
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col); col.listen(hits.put)
        lane_q: "queue.Queue" = queue.Queue()
        lv = world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        actors.append(lv); lv.listen(lane_q.put)
        # IMU — the body's own surface sense: the vertical jolt carries both a kerb entry (an event) and the sustained
        # rumble of a wrong surface; the body feels it, the map is not asked
        imu_latest = {"az": 9.81, "ay": 0.0, "gy": 0.0, "gz": 0.0, "ax": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        # ax · ay = longitudinal · lateral specific force (otoliths), az = surface jolt, gz = yaw rate · gy = pitch rate
        # (canals; nose up is −gy: in UE's left-handed frame ω × r about +y carries the nose down — judged by
        # `carla_body_sense_probe` ①) — read from the sensor: otoliths sense acceleration, and (speed − prev)/dt would be
        # circular.
        # рывок посадки на полосу и прикрепления датчика — не нагрузка тела: телу идут только отсчёты после прогрева
        #   (`imu_from` ставится после двух тиков)
        imu_from = {"frame": float("inf")}

        def _imu(m):
            if m.frame > imu_from["frame"]:
                imu_latest.update(ax=float(m.accelerometer.x), az=float(m.accelerometer.z),
                                  ay=float(m.accelerometer.y), gy=float(m.gyroscope.y), gz=float(m.gyroscope.z))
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

        # закон источника: оптика обеих камер, темп, высота глаза, база
        # …и геометрия тела: где его перёд относительно глаза (половина длины кузова ⊕ сдвиг его центра − вынос камеры)
        _bb = ego.bounding_box
        ring.init_header({"fov_deg": _CAM_FOV, "v_design": V_DESIGN_MS,
                          "eye_h": _eye_h_m(), "baseline": CARLA_BASELINE_M, "wide_fov": WFOV,
                          "nose": max(0.0, float(_bb.location.x) + float(_bb.extent.x) - CAM_X_M),
                          "neck_rate": NECK_RATE_RAD_S, "tilt_rate": NECK_RATE_RAD_S, "nod_rate": NECK_RATE_RAD_S})
        import threading
        shared: dict = {"frame": None, "ctr": None}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        # Что мир отдаёт телу с каждым кадром (`_meta_from`): темп мира (телеметрия хоста для судьи), высоту глаза,
        #   вестибуляр с датчика (имена потребителя, `_feel_load`) — отолиты и оба канала, рыскание и тангаж.
        # Тангаж телу — КАНАЛ (гироскоп), носом вверх — плюс, как у живого тела: глаз держит мир сам (VOR ⊕ проскальзывание,
        #   что читает поле), позы он не спрашивает (Игорь 09-28: «процесс независимый от тангажа… сам рассчитываться»).
        #   Поза кузова (тангаж и крен, град., как их отдаёт UE) — только судье и записи судьи (`pose_pitch` ·
        #   `pose_roll`, в законе источника их нет); ⊗ до 09-28 телу шла сама поза — посадка `seat_pitch`.
        wt = SimpleNamespace(steer=0.0, throttle=0.0,          # применённый акт этого тика (`get_control`)
                             speed=0.0, eye_h=_eye_h_m(), g_lat=0.0, g_lon=0.0, yaw_rate=0.0, pitch_rate=0.0,
                             pose_pitch=0.0, pose_roll=0.0, neck=0.0, tilt=0.0, nod=0.0,
                             driven=1.0 if _autopilot else 0.0,   # тело везёт УЧИТЕЛЬ — на своей линии (инструктор везёт с оси)
                             foreign=1.0 if _autopilot else 0.0)  # руль и педаль в чужих руках этого тика (учитель · инструктор)

        # прогрев — пока тело не СЕЛО на дорогу: мир ставит кузов над землёй, и он падает на подвеску (09-20 на сырье своей
        #   ноги: первые кадры глаз стоял на 1.78 м против 1.51 севшего, пара читала дорогу «стоящим в 3.6 м» — рука брала
        #   руль на первом же кадре, и тело уходило со старта вбок, две ноги из трёх). Падение — артефакт постановки, не мир:
        #   тики идут, пока кузов движется по вертикали (не меньше двух — рывок прикрепления; не больше трёх секунд); их
        #   отсчёты IMU телу не идут (`imu_from`), кадры сливаются
        world.tick()
        _f = int(world.tick())
        for _ in range(int(3 * fps)):
            if abs(float(ego.get_velocity().z)) < 0.01:
                break
            _f = int(world.tick())
        imu_from["frame"] = _f
        for q in (q_rgb, q_rgb_r, q_wide):
            while not q.empty():
                q.get_nowait()
        ctr = 0
        sim_time = 0.0
        head = Head()                                      # голова на шее — поворот, наклон и кивок, с массой и нагрузкой
        hb_grace = time.time() + 30.0
        last_hit_t = -9.0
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
            # the ctrl throttle is the body's pedal: plus — gas, minus — brake (09-17: the feet belong to the body; the pace
            # lever, the P-controller with its hold-map and the «eyes open before the gas» cap are gone — a body that has
            # no lived norm does not press the gas, and a standing body has no looming to brake on)
            v_now = ego.get_velocity()
            v_ms = math.sqrt(v_now.x ** 2 + v_now.y ** 2)
            pedal = float(np.clip(throttle, -1.0, 1.0))
            # the gear is the body's own act (`Wheel`: «I press and the body does not answer» → back): the host applies it
            # and has no reflex of its own. Under the autopilot the TM drives — the substrate watches and feels
            if _instr is not None:
                _tp_i = ego.get_transform()
                _wl_i = cmap.get_waypoint(_tp_i.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                _off_i = _tp_i.location.distance(_wl_i.transform.location) if _wl_i is not None else 99.0
                _dh_i = (abs(((_tp_i.rotation.yaw - _wl_i.transform.rotation.yaw + 180.0) % 360.0) - 180.0)
                         if _wl_i is not None else 180.0)
                # только уход с оси полосы: курс против ближайшей полосы в перекрёстке ничего не значит — там полосы лежат
                #   крест-накрест (⊗ 09-20: «курс 147°» в 0.7 м от оси — перехват посреди перекрёстка, TM не нашёл пути и УБРАЛ тело)
                if not _holds and _off_i > _instr:
                    _holds, _calm, _takes = True, 0, _takes + 1
                    ego.set_autopilot(True, _tm_i.get_port())
                    if _route:
                        _tm_i.set_route(ego, [_route] * 256)
                    if os.environ.get("BADDLE_LIGHTS") == "0":
                        _tm_i.ignore_lights_percentage(ego, 100.0)
                    print(f"[carla_host] инструктор ВЗЯЛ руль t={sim_time:.1f} (от оси {_off_i:.1f} м, курс {_dh_i:.0f}°) — {_takes}-й раз", flush=True)
                elif _holds:
                    _calm = _calm + 1 if (_off_i < 0.3 and _dh_i < 3.0) else 0
                    if _calm >= int(fps):                  # секунду на оси и по курсу — руль возвращается ученику
                        _holds = False
                        ego.set_autopilot(False, _tm_i.get_port())
                        print(f"[carla_host] инструктор ОТДАЛ руль t={sim_time:.1f}", flush=True)
            # чьи руки на руле и педали этого тика — факт тела (у водителя — сила на руле, которой он не делал): тяга рук и ног
            #   живёт только своими руками (`Wheel.live_frame`)
            wt.foreign = 1.0 if (_autopilot or _holds) else 0.0
            if not _autopilot and not _holds:
                ego.apply_control(carla.VehicleControl(
                    throttle=max(0.0, pedal), brake=max(0.0, -pedal), reverse=bool(ring.ctrl[C_REVERSE]),
                    steer=float(np.clip(steer, -1.0, 1.0))))
            # голова: мышцы шеи поворачивают, наклоняют и кивают ею тягой (под автопилотом голова тоже своя), бросок кузова
            #   валит её — боковой к наружному плечу, продольный кивком; бросок — отолиты прошлого тика (IMU кузова)
            head.step(float(ring.ctrl[C_NECK]), float(ring.ctrl[C_TILT]), float(ring.ctrl[C_NOD]), float(imu_latest["ay"]),
                      float(imu_latest["ax"]), 1.0 / fps)
            wt.neck, wt.tilt, wt.nod = head.yaw, head.tilt, head.nod
            if head.yaw != 0.0 or head.tilt != 0.0 or head.nod != 0.0:
                # глаза поворачиваются вокруг левого глаза (правый идёт по дуге — разнос глаз остаётся поперёк взгляда),
                #   наклоняются и кивают вокруг оси на `NECK_PIVOT_M` ниже них. `set_transform` прикреплённого датчика здесь
                #   МИРОВОЙ, не относительный (проверено живьём 09-20: относительная поза уводила глаз на 60 м от тела) —
                #   мировая поза составляется из позы тела; прикрепление держит новый относительный сдвиг, и глаз дальше едет с
                #   телом. Крен UE положителен правым боком вниз — тот же знак, что у наклона к правому плечу; тангаж UE
                #   положителен носом вверх — кивок вниз его уменьшает
                _c, _s, _et = math.cos(head.yaw), math.sin(head.yaw), ego.get_transform()
                _ct, _st = math.cos(head.tilt), math.sin(head.tilt)
                _cn, _sn = math.cos(head.nod), math.sin(head.nod)
                for _eye, _ey, _ez in eyes:
                    _yh = _ey * _ct + NECK_PIVOT_M * _st           # вбок в голове после наклона
                    _up = NECK_PIVOT_M * _ct - _ey * _st           # глаз над осью шеи после наклона
                    _xh = _up * _sn                                # кивок вниз несёт глаза вперёд
                    _zh = _ez + _up * _cn - NECK_PIVOT_M
                    _eye.set_transform(carla.Transform(
                        _et.transform(carla.Location(x=CAM_X_M + _xh * _c - _yh * _s, y=_xh * _s + _yh * _c, z=_zh)),
                        carla.Rotation(pitch=_et.rotation.pitch - math.degrees(head.nod),
                                       yaw=_et.rotation.yaw + math.degrees(head.yaw),
                                       roll=_et.rotation.roll + math.degrees(head.tilt))))
            world.tick()
            sim_time += 1.0 / fps
            ctr += 1
            rgb = q_rgb.get(timeout=2.0)
            retina = np.frombuffer(rgb.raw_data, np.uint8).reshape(H, W, 4)     # как отдал движок (`drive_host.PLANES`)
            kinds = 0
            contact = False
            while not hits.empty():
                ev = hits.get_nowait()
                contact = True
                other = getattr(ev, "other_actor", None)
                tid = getattr(other, "type_id", "") if other is not None else ""
                kinds |= HIT_VEHICLE if "vehicle" in tid else (HIT_WALKER if "walker" in tid else HIT_STATIC)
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
                # a crossed solid marking is told to the judge, apart; paint has no bodily signal and is not pain
                if any("Solid" in str(m.type)
                       for m in getattr(ev, "crossed_lane_markings", [])):
                    kinds |= HIT_PAINT
            # surface: vertical jolt over the surface's own recent baseline (median + k·MAD of moving samples) — a kerb,
            # pothole or bump spikes → the surface toll, edge-gated
            jolt = abs(float(imu_latest["az"]) - 9.81)
            # перегрузка — отолит этого тика с датчика, не разность скоростей; оси кузова CARLA: x вперёд, y вправо
            #   (знаки по построению; судья — `scripts/carla_body_sense_probe.py`)
            wt.g_lat = float(imu_latest["ay"])
            wt.g_lon = float(imu_latest["ax"])
            # полукружные каналы — гироскоп напрямую, рад/с; `g_lat / v` много шумнее
            wt.yaw_rate = float(imu_latest["gz"])
            wt.pitch_rate = -float(imu_latest["gy"])      # носом вверх — плюс (знак судит `carla_body_sense_probe` ①)
            wt.eye_h = _eye_h_m()          # дышит с уклоном и подвеской
            # поза кузова этого тика — судье (истина мира, не вход органа), град., как её отдаёт UE
            _rot = ego.get_transform().rotation
            wt.pose_pitch, wt.pose_roll = float(_rot.pitch), float(_rot.roll)
            if v_ms > 1.0:
                jolt_hist.append(jolt)
            if len(jolt_hist) >= 40:
                jh = np.asarray(jolt_hist)
                med_j = float(np.median(jh))
                mad_j = float(np.median(np.abs(jh - med_j))) + 1e-3
                # a surface event is a step past 30·MAD of the road's own texture (which spikes past 8·MAD at pace)
                if (jolt > med_j + 30.0 * mad_j and v_ms > 1.0
                        and (sim_time - last_hit_t) > 0.5 and (sim_time - last_jolt_t) > 0.5):
                    kinds |= HIT_KERB                # the surface bit — felt, not mapped
                    last_jolt_t = sim_time
            v = ego.get_velocity()
            if _pose_log is not None:
                try:
                    _tp = ego.get_transform()
                    # x, y, yaw = ground truth (scoring only); ay, gz = the body's own vestibular sense, logged for sync;
                    # column 7 — metres from the axis of the nearest driving lane (the judge's «holds the lane»), column 8 —
                    # the same signed, right of the lane's direction plus, column 9 — the lane's own yaw (the lateral step
                    # and the heading error the lane probe measures)
                    _wl = cmap.get_waypoint(_tp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
                    _off = _tp.location.distance(_wl.transform.location) if _wl is not None else float("nan")
                    _rv = _wl.transform.get_right_vector() if _wl is not None else None
                    _side = ((_tp.location.x - _wl.transform.location.x) * _rv.x
                             + (_tp.location.y - _wl.transform.location.y) * _rv.y) if _rv is not None else float("nan")
                    _lyaw = _wl.transform.rotation.yaw if _wl is not None else float("nan")
                    _pose_log.write(f"{ctr},{sim_time:.3f},{_tp.location.x:.3f},"
                                    f"{_tp.location.y:.3f},{_tp.rotation.yaw:.3f},"
                                    f"{imu_latest['ay']:.4f},{imu_latest['gz']:.4f},{_off:.3f},{_side:.3f},{_lyaw:.3f}\n")
                except Exception:
                    swallowed()
            speed_u = math.sqrt(v.x ** 2 + v.y ** 2) * H_PER_M
            wt.speed = speed_u / 2.6                         # host telemetry: eye heights/s ÷ 2.6 (the judge scales back)
            _c = ego.get_control()                           # чем вели машину: автопилот или своя команда — одним каналом
            wt.steer, wt.throttle = float(_c.steer), float(_c.throttle) - float(_c.brake)
            if kinds:
                ring.push_hit(kinds, min(1.5, speed_u / max(V_DESIGN_H, 1e-6)))
            ring.publish(ctr, _meta_from(wt, sim_time), retina)
            try:                                   # пара одного тика ⊕ периферия — субстрат заработает глубину и края
                # правый и широкий берутся по номеру кадра левого: отстав в очереди, они дали бы на ходу пару из
                #   двух разных мест
                _rr = q_rgb_r.get(timeout=2.0)
                while _rr.frame < rgb.frame:
                    _rr = q_rgb_r.get(timeout=2.0)
                _rt = np.frombuffer(_rr.raw_data, np.uint8).reshape(H, W, 4)
                _wr = q_wide.get(timeout=2.0)
                while _wr.frame < rgb.frame:
                    _wr = q_wide.get(timeout=2.0)
                _wt = np.frombuffer(_wr.raw_data, np.uint8).reshape(WH, WW, 4)
                ring.publish_pair(retina, _rt, _wt, ctr, sim_time)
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
