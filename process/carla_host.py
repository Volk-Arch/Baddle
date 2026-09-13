"""CARLA world HOST — the drive ring's world side (`process/drive_host.DriveRing`), the world is CARLA's UE5
engine. The decoupling bought exactly this: the world is a process behind a seqlock ring; the substrate
samples frames and writes motor and cannot tell a simulator from a camera or a record.

Runs on its OWN interpreter (.venv-carla10, Python 3.12 — the carla wheel's ABI), spawned by FreeRun:
    <.venv-carla10 python> -m process.carla_host <shm_name> <cfg-json>
process.drive_host imports cleanly there (numpy-only) and provides the ring protocol AND the viewer painter.

⊙ THE WORLD PRESENTS WHAT THE BODY HAS (09-10, Igor): two eyes — the body's sharp camera (`adapters.eye.
SHARP_CAM`, 1024 wide at 90°, the record's camera), both NATIVE renders of one blueprint, the right one
`CARLA_BASELINE_M` to the right, one tick per pair — the IMU (canals ⊕ otoliths ⊕ the surface jolt) and
contact (collision ⊕ solid lane markings). ⊗ No depth camera, no semantic camera, no rear eye: depth is
earned by the pair, the world's labels are not a judge (`vision-laws` §8), the rear view served only the
substrate's reverse manoeuvre, gone since 08-25 (the host's spinal reflex backs out blind). Measured 09-10
(`lived_judge_probe` Ⓓ): at the old 256×144 retina the body's speed read 0.42…0.62 of the truth, at the
body's camera 0.81…0.96.
  apply_control      → ZOH from the ctrl block: throttle ≥ 0 → gas, < 0 → brake
  sync mode          → world.tick() paces the ring exactly like a wall clock would; the judge's world (`waits`)
                       ticks only after the eye took the last frame (09-11) — every frame seen, one frame a step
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

# ⊙⊙ ЕДИНИЦА ДАЛЬНОСТИ — ВЫСОТА ГЛАЗА, поэтому и объявленный темп в ней же.
# Прежде здесь жила «единица поля» (1 u = 7.5 м) — третья шкала дальности на тракте, существовавшая
# только затем, чтобы её переводили. Снята вместе с переводом.
EYE_H_M = 1.5                 # высота глаза — та же, которой снята вся media (`phase_visual`)
H_PER_M = 1.0 / EYE_H_M
# ⊗⊗ ЭТО ЧИСЛО БОЛЬШЕ НЕ ЗАНИМАЕТСЯ У СУБСТРАТА (08-28, поле проходимости снесено). Оно прошло
# три формы: голое `VIEW_M = 60.0` → `Z_MAX × высота глаза`, занятое у СЕТКИ ПОЛЯ → объявление
# МИРА о собственной дальности. Третья честнее второй: занимать у органа субстрата — значит
# связать ружьё мира с сеткой органа, и разъедутся они молча (ровно тот довод, которым вторая
# форма и заводилась, только теперь он повёрнут на неё саму).
# ⊘⊘ И ОТКРЫТО ВСЛУХ, А НЕ ПОЧИНЕНО ЗДЕСЬ: у канала близости ДВА объявленных числа — размах 40
# высот и усиление 16, — и ни одно из них не выведено. У глаза есть свой предел, и он ФИЗИЧЕН:
# биение однозначно ровно ±σ КЛЕТКИ, а σ у каждого кольца своя ⇒ «докуда я вижу» есть не одно
# число, а свойство, на которое каждая клетка отвечает сама (`adapters/eye.Sight.verge_max`).
# Подставить его сюда прямо сейчас значило бы ПЕРЕПИСАТЬ ЖИВОЙ ЗАКОН (f·B/σ_фовеи даёт иной
# порядок, чем нынешние 60 м) внутри коммита о сносе — то есть править закон по вкусу, не имея
# судьи. Пункт заведён в роадмапе со своим замером.
_SPAN_H = 40.0                # размах канала близости в ВЫСОТАХ ГЛАЗА — объявление МИРА
_V_DESIGN_MS = 8.3            # design pace ≈ 30 km/h city cruise, in METRES/s — сторона МИРА
_DEPTH_SCALE = 16.0           # bumper-row nearness family (drive_world parity)

#: ⊙⊙ РАЗНОС ГЛАЗ ЭТОЙ СТОЙКИ, м — ОБЪЯВЛЕНИЕ, а не настройка. До 08-24 стояло
#: `cfg.get("baseline", 0.12)`, но ключа `baseline` не кладёт в cfg НИ ОДНО место в дереве:
#: умолчание и было единственным значением, лишь изображая настраиваемость. Врать константой
#: нельзя даже себе — величина либо объявлена, либо её нет.
CARLA_BASELINE_M = 0.12

#: ⊙ УГОЛ ЭТОЙ КАМЕРЫ. Жил ЛОКАЛЬНОЙ переменной внутри `host_main`, поэтому субстрат
#: объявлял его СВОИМ литералом (`drive_runner: set_optics(fov_deg=90.0)`) — второе
#: объявление одной величины, связанное только тем, что числа совпадали.
CARLA_FOV_DEG = 90.0

#: ⊙ ГДЕ КАМЕРА СТОИ́Т НА ТЕЛЕ, м (оси кузова: x вперёд, z вверх от корня). Жило литералами в `host_main`; одно
#:   объявление на живой хост и на запись живого мира (`scripts/carla_live_capture.py`) — запись видит тем же глазом.
CAM_X_M = 1.3
CAM_Z_M = 1.6



# ⊗⊗⊗⊗ ВЫСОТА ГЛАЗА БЫЛА ОБЪЯВЛЕНА ДВАЖДЫ, И ВТОРОЕ ОБЪЯВЛЕНИЕ ПРАВИЛО ЧУЖИМ МИРОМ. `EYE_H_M`
# здесь — высота камеры CARLA; `metadrive_world._SENSOR_OFFSET[2]` — высота камеры MetaDrive, и
# именно её MetaDrive отдаёт субстрату в `depth_law`. Но закон близости, проектный темп и дальность
# навигатора MetaDrive ИМПОРТИРОВАЛ отсюда, то есть считал их по высоте ЧУЖОГО глаза. Сейчас оба
# числа равны 1.5, поэтому расхождения не видно ВООБЩЕ; подними камеру — и субстрат получит новую
# высоту контрактом, а канал останется на старой, молча.
# ⇒ величины, зависящие от высоты, стали ФУНКЦИЯМИ высоты, и каждый мир подставляет СВОЮ. Ни одно
# число не изменилось при 1.5 (40 высот × 1.5 = те же 60.0; 8.3/1.5 = тот же проектный темп) —
# изменилось то, чьё оно.
def view_m(eye_h: float = EYE_H_M) -> float:
    """Размах канала близости в МЕТРАХ. Метры получаются только вместе с высотой ТОГО глаза,
    который снимает: `_SPAN_H` объявлен в высотах, и каждый мир подставляет свою."""
    return float(_SPAN_H) * float(eye_h)


def v_design_h(eye_h: float = EYE_H_M) -> float:
    """Проектный темп в ВЫСОТАХ ГЛАЗА в секунду. Та же скорость в м/с, пересчитанная своим глазом:
    подними камеру — и те же 8.3 м/с станут МЕНЬШИМ числом высот в секунду.
    ⚠⚠ ФОРМА АРИФМЕТИКИ СОХРАНЕНА ДОСЛОВНО (`× (1/h)`, а не `/ h`), И ЭТО НЕ ПЕДАНТИЗМ. Здесь
    стояло `8.3 * H_PER_M`; `8.3/1.5` отличается от `8.3·(1/1.5)` НА ОДИН ПОСЛЕДНИЙ БИТ, и этого
    хватило: величина доходит до `_pace_abs`, оттуда до педали, и эталон уехал 1.055 → 0.993 на
    одном сиде из трёх. Заезд к последнему биту ЧУВСТВИТЕЛЕН, поэтому сведение объявлений обязано
    быть побитовым — иначе своя же правка неотличима от находки."""
    return _V_DESIGN_MS * (1.0 / max(float(eye_h), 1e-9))


VIEW_M = view_m()             # ⊙ CARLA-сторона: её собственный глаз, для её же путей
V_DESIGN_H = v_design_h()


def nearness(d_m, eye_h: float = EYE_H_M):
    """Camera METRES → the substrate's depth channel: NEARNESS (bumper 16 … out of range 0).

    The substrate has no metres in any organ — every depth reader here is written against nearness
    (`ground_domain`: «sky rows sit at ~0»; `_select_gaze` reads a fovea NEARER than the scene).
    This is the one law that turns a world's ruler into that channel; the recorded captures under
    `media/*/depths.npy` keep raw metres, so anything replaying them must pass through here. Handed
    to probes rather than re-derived per file — four copies of the same clip lived in scripts/.
    ⚠ `eye_h` — высота ТОГО глаза, что снял эти метры. Умолчание есть глаз CARLA, и оно верно
    ровно для её путей; чужой мир обязан назвать свой, иначе канал поедет по чужой мерке."""
    return np.clip(1.0 - np.asarray(d_m, dtype=float) / view_m(eye_h), 0.0, 1.0) * _DEPTH_SCALE


def focal_w_frac(fov_deg: float) -> float:
    """Фокус В ДОЛЯХ ШИРИНЫ кадра: `f/W = 0.5/tan(fov/2)`. Безразмерен ⇒ переживает
    передискретизацию, в отличие от фокуса в пикселях (тот уехал вчетверо, `depth_law` ⚠⚠)."""
    return 0.5 / max(math.tan(math.radians(fov_deg) * 0.5), 1e-9)


def horizon_frac(seat_pitch: float, fov_deg: float, w: int, h: int) -> float:
    """Куда для НЫНЕШНЕЙ посадки глаза проецируется горизонтальное направление, в долях высоты.

    ⊙⊙⊙⊙ ОДНО МЕСТО РОЖДЕНИЯ НА ДВА МИРА. Формула жила ВНУТРИ `metadrive_world.eye_pose`, а у
    CARLA её не было вовсе — и потому живой хост CARLA публиковал `_meta_from`, который зовёт
    `world.eye_pose()`, имея телеметрией `class _W: pass`. Падало `AttributeError` на ПЕРВОЙ же
    публикации (проверено прогоном 08-25), с 08-14, и не заметил никто: судят по MetaDrive и по
    записям, а записи снимают ПЯТЬ отдельных скриптов со своим путём.
    ⇒ величина переехала сюда, к остальной оптике источника (`nearness`, `view_m`, `v_design_h`),
    и оба мира зовут ОДНУ.
    ⚠⚠ АРИФМЕТИКА СОХРАНЕНА ПОБИТОВО (`f·W/H·tan`, а не `f·(W/H)·tan`) — по той же причине, по
    какой она сохранена в `v_design_h`: один последний бит доходит до педали.
    ⊙ `seat_pitch` — наклон глаза ВНИЗ ОТ СВОЕЙ ДОРОГИ, рад, положителен вниз. Его даёт ТЕЛО
    (тангаж кузова на своих колёсах ⊕ вынос глаза), а не картинка: покадровый замер горизонта по
    изображению запрещён как циркулярный."""
    return 0.5 - focal_w_frac(fov_deg) * float(w) / max(float(h), 1.0) * math.tan(seat_pitch)




#: ⊙ УМОЛЧАНИЯ ХОСТА ОБЪЯВЛЕНЫ ОДИН РАЗ — дальше конфиг читается прямо (роадмап 32: `.get(имя, число)` молчит
#: ровно тогда, когда ключ перестали класть)
HOST_DEFAULTS = {"ring_slots": 4, "eyes": True, "carla_host": "127.0.0.1", "carla_port": 2000, "fps": 30.0, "spawn": None}


def host_main(shm_name: str, cfg: dict) -> None:
    import traceback
    cfg = {**HOST_DEFAULTS, **cfg}
    from multiprocessing import shared_memory

    import carla

    from process.drive_host import (C_HEARTBEAT, C_STOP, H_FPS_EMA, DriveRing,
                                    _meta_from, _viewer_loop)

    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"], K=cfg["ring_slots"], eyes=bool(cfg["eyes"]))
    # ⊗⊗ ПОДКЛЮЧЕНИЕ К СИМУЛЯТОРУ ЛЕЖАЛО СНАРУЖИ `try`, И ПАДЕНИЕ ЗДЕСЬ ТЕРЯЛО ВЕСЬ `finally`.
    #    Общая память уже создана строкой выше, а `ring.close()` — тот самый снимающий numpy-виды
    #    страж — до неё не доходил. Дальше сборщик мусора звал `SharedMemory.__del__`, виды всё ещё
    #    держали буфер, и наружу выходило `BufferError: cannot close exported pointers exist` —
    #    сообщение, по которому НЕ ВИДНО, что симулятор просто не запущен. Теперь всё, что может
    #    упасть, стои́т внутри, а `finally` терпит незаведённый мир.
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
            # ⊙ СИМУЛЯТОР ОТВЕЧАЕТ ОШИБКОЙ В СИСТЕМНОЙ КОДИРОВКЕ, и питон роняет её как
            #   `UnicodeDecodeError` — то есть «мира нет» приходит под видом поломки текста.
            #   Пересказываем причину так, чтобы её было видно и по ней можно было судить.
            raise RuntimeError(
                "CARLA НЕ ОТВЕЧАЕТ на "
                f"{cfg['carla_host']}:{int(cfg['carla_port'])} "
                f"({type(e).__name__}) — симулятор не запущен либо занят другим клиентом") from None
        original = world.get_settings()
        # optional GT-pose log for own-pose validation — env-gated, OFF in production (no file → no-op)
        _pose_log = (open(os.environ["BADDLE_POSE_LOG"], "w", buffering=1)
                     if os.environ.get("BADDLE_POSE_LOG") else None)
        fps = float(cfg["fps"])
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
                    swallowed()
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
            # SNAP to the nearest driving lane's centre, aligned ALONG it — a spawn that faces a
            # kerb sends the cold substrate onto the pavement in its first blind second
            wp = cmap.get_waypoint(ego.get_location(), project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if wp is not None:
                tf = wp.transform
                tf.location.z += 0.3
                ego.set_transform(tf)
        except Exception:
            swallowed()
        # AUTOPILOT — env-gated: the CARLA Traffic Manager drives (reliable road-following that CLOSES
        # loops through the block) while the substrate still SEES every frame (held field) and the IMU
        # logs the real turns. For CAPTURING a loop-closing drive when the newborn policy won't gas —
        # a data-capture aid, never the product path (the substrate drives itself in the real run).
        _autopilot = bool(os.environ.get("BADDLE_AUTOPILOT"))
        # ⊙ МИР СУДЬИ ЖДЁТ ГЛАЗ (09-11, Игорь: «иначе получается меряют разное»; судья оценивает работу субстрата, а
        #   не синхронизацию времени): следующий тик — когда глаз взял прошлый кадр. Живой мир кадров не ждёт.
        _waits = bool(cfg.get("waits"))
        # ⊙ КРУГ (09-12, роадмап 3): `BADDLE_ROUTE` — поворот, который Traffic Manager берёт на КАЖДОМ перекрёстке; один
        #   и тот же поворот обходит квартал, и место встречается снова тем же курсом, без телепорта (мерено 09-12 с этой
        #   точки старта: круг 383 · 391 м). Без него автопилот блуждает, как прежде.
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
        _CAM_FOV, _CAM_Z = CARLA_FOV_DEG, CAM_Z_M
        _EYES = bool(cfg.get("eyes", True))            # ⊙ даровая снята умолчанием 08-12
        _BASE = CARLA_BASELINE_M                       # разнос глаз, м — геометрия источника

        def cam(kind, w, h, x=CAM_X_M, z=_CAM_Z, yaw=0.0, y=0.0):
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
        # ⊙ ЛЕВЫЙ ГЛАЗ ЗАПОМНЕН ИМЕНЕМ: его положение в мире И ЕСТЬ высота глаза, и спросить
        # её надо у МИРА, а не у объявления (см. `_eye_h_m` ниже).
        eye_cam = actors[-1]
        # ⊙⊙⊙ ВТОРОЙ ГЛАЗ — ТОТ ЖЕ БЛЮПРИНТ И ТОТ ЖЕ КАДР, на разнос глаз правее (09-10): пара есть два РОДНЫХ
        #   рендера одной камеры. ⊗ Прежде левый рендерился вдвое крупнее и усреднялся, правый шёл родным
        #   мелким — у пары была разная оптика, и оба были 256×144 при камере тела 1024 (ход тела 0.42…0.62).
        # ⊗ Камеры глубины, семантики и три задних сняты 09-10: глубину зарабатывает пара, семантика мира
        #   не судья (`vision-laws` §8), задний вид жил ради заднего хода субстрата, снесённого 08-25.
        q_rgb_r = cam("sensor.camera.rgb", W, H, y=_BASE) if _EYES else None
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
        imu_latest = {"az": 9.81, "ay": 0.0, "gz": 0.0, "ax": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        # az = surface rumble (offroad feel, below). ay = LATERAL specific force (otoliths) → the
        # vestibular heading on curves: yaw-rate = G_lat / v (centripetal) — the turn sense vision
        # lacks (steer catches the wheel, not the road's curvature). gz = gyroscope yaw-rate direct
        # (semicircular canals), logged alongside as a cross-check. Taken from the IMU DIRECTLY —
        # otoliths sense acceleration, not (speed−prev)/dt (which would be circular).
        # ⊗⊗⊗⊗ ПРОДОЛЬНАЯ ОСЬ ВЫБРАСЫВАЛАСЬ ПРЯМО ЗДЕСЬ, В ЛЯМБДЕ, — и это была единственная ось,
        # которой не хватало телу, чтобы почувствовать разгон и торможение. Датчик стоя́л на машине,
        # слушал и отдавал всё; из шести чисел брались три, а до субстрата не доходило НИ ОДНО:
        # у `imu_latest` было ровно два потребителя — порог тряски и строка в CSV. Мерено 08-25.
        # ⊗ РЫВОК ПОСАДКИ — НЕ НАГРУЗКА ТЕЛА (09-11): посадку на полосу (`set_transform` выше) и прикрепление датчика
        #   IMU мерил ускорением — |ay| 5273 м/с² в первом кадре каждого прогона, и тело чувствовало его первым кадром
        #   (грань тонуса `vest_lat`, вестибулярный слот коры, `_lived_turn`). Телу идут только отсчёты тиков после
        #   прогрева мира (`imu_from` ставится ниже, после двух тиков прогрева).
        imu_from = {"frame": float("inf")}

        def _imu(m):
            if m.frame > imu_from["frame"]:
                imu_latest.update(ax=float(m.accelerometer.x), az=float(m.accelerometer.z),
                                  ay=float(m.accelerometer.y), gz=float(m.gyroscope.z))
        imu.listen(_imu)
        from collections import deque
        jolt_hist: "deque" = deque(maxlen=200)   # ~10s of MOVING samples — the surface's own baseline
        last_jolt_t = -9.0

        def _eye_h_m() -> float:
            """ВЫСОТА ГЛАЗА НАД ДОРОГОЙ, м — СПРОШЕНА У МИРА, а не объявлена.

            ⊗⊗⊗⊗ ЗДЕСЬ БЫЛО ТРИ РАСХОДЯЩИХСЯ ОБЪЯВЛЕНИЯ ОДНОЙ ВЕЛИЧИНЫ: `EYE_H_M = 1.5` (по ней
            считается близость и линейка мира), `_CAM_Z = 1.6` (где камера стои́т на самом деле) и
            `drive_runner: set_optics(eye_h=1.6)` (что говорят субстрату) ⇒ канал масштабировался
            по одному числу, а геометрия объявлялась другим. Мерено 08-25 на Charger'е: камера при
            монтаже 1.6 стои́т на **1.603**, то есть канал врал на −6.4%.
            ⊙ И КОНСТАНТА ЗДЕСЬ НЕВОЗМОЖНА В ПРИНЦИПЕ: смещение корня есть свойство КУЗОВА (у
            первой попавшейся машины −0.198 м, у Charger'а +0.003), и одно число не может быть
            верным для двух. Замер стоил мне ложного «объявление врёт на 15%» — он был снят на
            ЧУЖОМ кузове.
            ⊙⊙ И ОНА ДЫШИТ: на записи мерено СКО **63.6 мм** при размахе 308 — уклон дороги плюс
            подвеска. Поэтому едет ПОКАДРОВО, а не в заголовке, ровно как горизонт."""
            try:
                _cz = float(eye_cam.get_transform().location.z)
                _wp = world.get_map().get_waypoint(ego.get_transform().location)
                _h = _cz - float(_wp.transform.location.z) if _wp is not None else 0.0
                return _h if _h > 0.1 else float(EYE_H_M)
            except Exception:
                swallowed()
                return float(EYE_H_M)

        # ⊗⊗⊗⊗ И ЗДЕСЬ ХОСТ ПАДАЛ ЕЩЁ РАНЬШЕ, ЧЕМ НА `eye_pose`: `init_header` читает ЧЕТЫРЕ ключа
        # закона, а сюда подавали ДВА ⇒ `KeyError: 'eye_h'` (проверено прогоном 08-25). То есть
        # падений подряд было ДВА, и утренняя починка назвала причиной второе.
        ring.init_header(fps, 6, {"fov_deg": _CAM_FOV, "v_design": V_DESIGN_H,
                                  "eye_h": _eye_h_m(), "baseline": CARLA_BASELINE_M})
        import threading
        shared: dict = {}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="carla-host-viewer", daemon=True).start()

        class _W:                                   # the telemetry shim _meta_from reads
            def eye_pose(self):
                """(горизонт, курс) в долях кадра — ТА ЖЕ пара, что у MetaDrive, ТОЙ ЖЕ формулой.

                ⊗⊗⊗⊗ ЕЁ ЗДЕСЬ НЕ БЫЛО ВОВСЕ, И ХОСТ ПАДАЛ НА ПЕРВОЙ ПУБЛИКАЦИИ. `_meta_from` зовёт
                `world.eye_pose()` с 08-14 (`d955393f`), а телеметрией CARLA был `class _W: pass`
                ⇒ `AttributeError` вне `try`, ловил только внешний обработчик: ставил `H_ERROR` и
                выходил. Проверено прогоном 08-25 — тем же шимом, той же функцией. Не заметил никто
                десять дней: судьи ходят по MetaDrive и по записям, а записи снимают ПЯТЬ отдельных
                скриптов, кольца не касающихся. ⊙ Тот же класс, что уже чинённый `route_frac`
                четвёртым аргументом, — второй экземпляр.

                ⊙⊙ ПОСАДКА ЕСТЬ ТАНГАЖ КУЗОВА, и здесь она чище, чем у MetaDrive: камера привинчена
                ЖЁСТКО (`AttachmentType.Rigid` — нарочно, чтобы не кивала на манёврах) и без
                собственного наклона (`Rotation(yaw=yaw)`, тангаж 0) ⇒ наклон глаза от дороги есть
                РОВНО тангаж кузова, без выноса. У MetaDrive к нему добавляется −5° посадки.
                ⚠⚠ ЗНАК ВЗЯТ ПО ПОСТРОЕНИЮ И ЖДЁТ ЖИВОГО ЗАМЕРА. В UE (CARLA) и в Panda3D
                (MetaDrive) тангаж положителен НОСОМ ВВЕРХ, поэтому наклон глаза вниз есть
                `−pitch`, как и в `seat_pitch`. Читанием это не проверяется — ровно на таком знаке
                `eye_pose` прожил год перевёрнутым (см. `metadrive_world.eye_pose`).
                ⊙ ПРЕ-РЕГИСТРАЦИЯ живого прогона: стоя на ровном — `pitch ≈ 0` и горизонт ≈ 0.5
                (нынешнее замороженное значение) · ПОД ТОРМОЗОМ нос ныряет, глаз смотрит вниз,
                горизонт обязан уехать ВВЕРХ по кадру, то есть `hf < 0.5`. Уедет вниз — знак
                перевёрнут, и правка в нём, а не у потребителя.

                ⊗ КУРС ТОЖДЕСТВЕННО 0.5, И ЭТО НЕ УМОЛЧАНИЕ, А СОСТОЯНИЕ: акт глаза до CARLA не
                доезжает — `_look` читается из кольца и ВЫБРАСЫВАЕТСЯ (ниже, `read_ctrl`).
                Пока это так, поворачиваться нечему; когда акт проведут, курс считается тем же
                `focal_w_frac`, что у MetaDrive."""
                try:
                    _p = float(ego.get_transform().rotation.pitch)
                except Exception:
                    swallowed()
                    return 0.5, 0.5
                return horizon_frac(math.radians(-_p), _CAM_FOV, W, H), 0.5
        wt = _W()
        wt.lap = 0; wt.lap_clock = 0.0; wt.last_lap_time = 0.0; wt.best_lap_time = 0.0
        wt.lap_crashes = 0; wt.lap_reds = 0; wt.last_lap_crashes = 0; wt.last_lap_reds = 0
        wt.light_dist = 9.0; wt.light_color = "green"
        wt.offroad = False; wt.wheel = 0.0; wt.car_x = 0.0; wt.s = 0.0; wt.speed = 0.0
        wt.eye_h = _eye_h_m()
        # ⊙ ВЕСТИБУЛЯР — те же имена, какими его зовёт потребитель (`_feel_load`, `ω = g_lat/v`).
        # У MetaDrive это АРИФМЕТИКА (`yaw_rate·speed` и `Δv/dt`), здесь — показание ДАТЧИКА,
        # который всё это время стоял на машине. Отолиты чувствуют ускорение, а не разность
        # скоростей: `(speed − prev)/dt` было бы кругом.
        wt.g_lat = 0.0; wt.g_lon = 0.0; wt.yaw_rate = 0.0

        # ⊙ ПРОГРЕВ — ДВА ТИКА: рывок посадки и прикрепление датчиков проживаются в них; отсчёты IMU этих тиков телу не
        #   идут (`imu_from`), кадры прогрева сливаются
        world.tick()
        imu_from["frame"] = int(world.tick())
        for q in (q_rgb, q_rgb_r):
            while q is not None and not q.empty():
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
            swallowed()
        red_stop = None            # (x, y) of MY lane's stop line while its light is red
        red_crossed = False
        while True:
            if _waits and ctr > 0:
                while ring.taken() < ctr:                  # глаз ещё не взял прошлый кадр — мир стоит
                    _hb = float(ring.ctrl[C_HEARTBEAT])
                    if ring.read_ctrl()[2] or (_hb > 0 and time.time() > _hb + 10.0):
                        break                              # стоп или субстрат умолк — решит проверка ниже
                    time.sleep(0.001)
            # ⊙ Четвёртой приходит команда ГОЛОВЫ (поворот глаза); в этом мире глаз пока неподвижен, и она
            #   здесь не читается — но распаковка обязана быть полной, иначе смена контракта падает молча.
            steer, throttle, stop, _look = ring.read_ctrl()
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
            # SPINAL REVERSE — the host's own reflex: a nose pinned against a kerb and still asking to move
            # backs out blind for 0.9 s (a reflex needs no view). ⊗ The substrate's own reverse manoeuvre and
            # the rear eye it looked through are gone (08-25 / 09-10).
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
            rev_active = now_s < reverse_until
            if _autopilot:
                pass                                        # TM drives — skip substrate control (it still sees + IMU logs)
            elif rev_active:                                # the spinal net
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
                wt.light_dist = d_stop * H_PER_M
                # ⊗ покраска стоп-линии в семантику по глубине мира снята 09-10 вместе с обеими камерами: её
                #   читало поле проходимости, снесённое 08-28; расплата за проезд на красный осталась
                if ((dxr * fwd_r.x + dyr * fwd_r.y) <= 0.0 and d_stop > 1.5 and not red_crossed
                        and v_ms > 0.8):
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
            # ⊙ ТЕЛО ЧУВСТВУЕТ ПЕРЕГРУЗКУ ТЕМ ЖЕ КАДРОМ, каким видит. Берётся ПРЯМО с датчика, без
            # разности скоростей: у MetaDrive это `yaw_rate·speed` и `Δv/dt` (арифметика мира),
            # здесь — сам отолит. ⚠⚠ ЗНАКИ ВЗЯТЫ ПО ПОСТРОЕНИЮ И ЖДУТ ЖИВОГО ЗАМЕРА, как и тангаж
            # в `_W.eye_pose`: у CARLA оси кузова x вперёд · y вправо, и `ay` объявлен боковой
            # удельной силой ещё в докстринге самого IMU. ПРЕ-РЕГИСТРАЦИЯ: в ПРАВОМ повороте
            # `g_lat` обязан быть того же знака, что у MetaDrive при том же повороте (там
            # `yaw_rate·speed`); разойдутся — знак здесь, а не у потребителя. Судья —
            # `scripts/carla_body_sense_probe.py`.
            wt.g_lat = float(imu_latest["ay"])
            wt.g_lon = float(imu_latest["ax"])
            # ⊙⊙⊙⊙ ПОЛУКРУЖНЫЕ КАНАЛЫ — СВОИМ ЧИСЛОМ, БЕЗ ДЕЛЕНИЯ. Гироскоп стоял на машине и
            # писался В ЛОГ, пока субстрат восстанавливал ту же величину как `g_lat/v`. Мерено
            # 08-25 (`carla_body_sense_probe` ②bis, 275 кадров): канал даёт corr **+0.821** с
            # истиной мира при СКО 0.157 рад/с против её 0.158; деление — corr **+0.122** при СКО
            # **1.229**, восьмикратно шумнее судимого. Единица подтверждена ОТНОШЕНИЕМ размахов
            # (0.992 ⇒ рад/с), а не догадкой.
            wt.yaw_rate = float(imu_latest["gz"])
            wt.eye_h = _eye_h_m()          # ⊙ дышит вместе с уклоном и подвеской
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
                    swallowed()
            speed_u = math.sqrt(v.x ** 2 + v.y ** 2) * H_PER_M
            wt.speed = speed_u / 2.6                         # telemetry family: world speed = u/s / s-gain
            wt.wheel = float(steer); wt.s += speed_u / 2.6 * (1.0 / fps)
            # ⊗⊗ ДОЛЮ МАРШРУТА ОБЪЯВЛЯЕТ САМ МИР — так решено переездом дальности (`3bd1a616`), и
            # `_meta_from` с тех пор читает `world.route_frac`. Хост CARLA не обновили: он всё ещё
            # передавал длину ЧЕТВЁРТЫМ аргументом, которого у функции больше нет, и падал
            # `TypeError` на первой же публикации. ⇒ длина остаётся здесь, у того, кто ей владеет.
            wt.route_frac = (wt.s / 52.0) % 1.0
            if kinds:
                wt.lap_crashes += 1
                ring.push_hit(kinds, min(1.5, speed_u / max(V_DESIGN_H, 1e-6)))
            ring.publish(ctr, _meta_from(wt, sim_time), retina)
            if q_rgb_r is not None:                # ПАРА одного мгновения — субстрат заработает глубину
                try:
                    # ⊗⊗⊗⊗ «ОДНО МГНОВЕНИЕ» БЫЛО ИМЕНЕМ, А НЕ МЕХАНИЗМОМ (живой Ⓓ 09-10). Прогрев и сброс после
                    #   него осушали очереди всех камер, кроме этой: в ней лежало 45 кадров, и петля брала по
                    #   одному самый старый — правый глаз опаздывал на 45 тиков, 2.25 с сима (NCC правого с
                    #   левым 0.55 без сдвига, 0.95 со сдвигом 45). Стоя не видно (0.88); на ходу «пара» есть
                    #   два разных места — ход тела читался 0.12 истины. Пара — кадры ОДНОГО тика: правый
                    #   берётся по номеру кадра левого.
                    _rr = q_rgb_r.get(timeout=2.0)
                    while _rr.frame < rgb.frame:
                        _rr = q_rgb_r.get(timeout=2.0)
                    _rt = np.frombuffer(_rr.raw_data, np.uint8
                                        ).reshape(H, W, 4)[:, :, [2, 1, 0]]
                    ring.publish_right(retina, np.ascontiguousarray(_rt), ctr, sim_time)
                except Exception:
                    swallowed()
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
                    swallowed()
            shared["frame"] = retina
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
            swallowed()
        traceback.print_exc()
    finally:
        try:
            if stop_evt is not None:
                stop_evt.set()
                time.sleep(0.15)
        except Exception:
            swallowed()
        # ASYNC FIRST: if this process gets killed mid-cleanup, a world left in synchronous_mode
        # with no ticker freezes the whole simulator (the next client times out on connect — hit
        # exactly that after a 2s-wait kill). Actor sweep can fail later; the settings must not.
        try:
            if world is not None and original is not None:   # мир мог не завестись вовсе
                world.apply_settings(original)
        except Exception:
            swallowed()
        try:
            if tm_route is not None:                          # ⊙ круг ставил TM в такт мира — вернуть, как было
                tm_route.set_synchronous_mode(False)
        except Exception:
            swallowed()
        for a in actors:
            try:
                # a LISTENING sensor destroyed mid-stream is the classic UE4 crash-on-cleanup
                # (the engine died after every session — the «restart крэшит UE4» gotcha):
                # stop the stream first, then destroy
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
