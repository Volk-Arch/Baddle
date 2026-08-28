"""carla_drive_route_capture — the same route, but DRIVEN. The one capture that has speed in it.

Every attention hypothesis on the roadmap is about driving: «когда едешь — больше внимания на
ближние объекты; медленнее едешь — больше деталей». The existing route capture teleports the ego
along waypoints at a fixed 1.5 m step, so there is no speed in the data AT ALL — a distance probe
run on it tested the shadow of the hypothesis, not the hypothesis (it came back flat, 0.54σ against
0.60σ, and that null means nothing). The same gap blocks the felt third of an episode: constant-step
teleport never produces the state variation the «состояние» of (место ⊕ объект ⊕ состояние) needs.

Autopilot is not the answer either — it wandered, and produced 230 «revisits» not one of which
shared a heading, which is unpassable by construction for a directional view.

So: the fixed waypoint ROUTE is kept (same streets, same headings, a revisit is a real revisit) and
the ego DRIVES it under physics — pure-pursuit steering toward a speed-scaled lookahead, and a target
speed set by the curvature AHEAD, so the car brakes into corners and opens up on straights the way
the hypotheses assume. Frames are taken on a fixed TIME interval rather than a fixed distance, which
is the whole point: at constant time, speed becomes the spacing between frames.

Laps differ the way laps really differ — a small lateral/heading jitter at the start and a different
cruise speed each lap (nobody drives a road at the same speed twice), so the same place is met again
from a slightly different approach at a different pace. Never the same frame.

Records per frame: rgb · depth (metres) · x, y, yaw, lap, SPEED (m/s).

⚠ Runs on .venv-carla10:  .venv-carla10/Scripts/python.exe scripts/carla_drive_route_capture.py
"""
from __future__ import annotations

import os
import sys
import math

import numpy as np

# ⊙ РАСКЛАДКА `poses.npy` ОБЪЯВЛЕНА ОДИН РАЗ И ЗДЕСЬ ЧИТАЕТСЯ, а не повторяется: под этим
# именем жили ЧЕТЫРЕ разные раскладки, и читатель брал столбец 3 как номер круга у всех.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.recording import POSE_COLS, POSE_N  # noqa: E402


# ⊙ Выход и разрешение параметризованы (`CAP_SET`, `CAP_W`/`CAP_H`, `CAP_LAPS`), чтобы снять ТУ ЖЕ
# трассу при другом размере сетчатки и сравнить органы на одной сцене. ⚠ По умолчанию — прежние
# значения, чтобы эталонная запись не затиралась случайным запуском.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media",
                   os.environ.get("CAP_SET", "carla_drive_route"))
W, H, FOV = int(os.environ.get("CAP_W", 256)), int(os.environ.get("CAP_H", 144)), 90.0
STEP_M, LAPS = 1.5, int(os.environ.get("CAP_LAPS", 4))
# ⚠ Длина маршрута параметризована, потому что буфер ПРЕДВЫДЕЛЯЕТСЯ на всю трассу: при
# 576×1024 со вторым глазом полный круг просит ~3.8 ГБ ОЗУ. Для замера по корзинам
# дальности хватает короткого перегона.
ROUTE_M = float(os.environ.get("CAP_ROUTE_M", 340.0))
# ⊙⊙ ВТОРОЙ ГЛАЗ (`CAP_STEREO=1`). У субстрата есть тракт, который ЗАРАБАТЫВАЕТ глубину из пары
# (орган `_earned_disparity` — та же цепь, что у физической стереокамеры), но записи с двумя
# глазами не было НИ ОДНОЙ: и CARLA, и песочница по умолчанию отдают глубину даром. Захват с
# парой даёт то, чего у настоящей камеры не будет никогда — ЭТАЛОН кадр в кадр: заработанную
# глубину можно сверить с истинной на тех же пикселях.
# ⚠ База — не вкус, а диапазон: f = W/(2·tan(FOV/2)) px, диспаритет d = f·b/Z. При b = 0.065 м
# (человеческий IPD) и W = 256 вся дорожная сцена ложится МЕНЬШЕ ЧЕМ В ПИКСЕЛЬ, то есть такая
# пара — орган ДОТЯГИВАНИЯ, а не дороги. Ставится параметром, чтобы прогон отвечал «на каком
# удалении работает», а не «работает ли».
# ⊙ ПАРА ПИШЕТСЯ ПО УМОЛЧАНИЮ (Igor 07-30). Стоит она один лишний rgb-поток, а даёт то, чего иначе
# не бывает: любая проба может спросить ЗАРАБОТАННУЮ глубину и сверить её с истинной на тех же кадрах.
# ⚠⚠ Но ЕХАТЬ субстрат по-прежнему должен на истинной: при базе 0.12 м заработанная слепа за 15-25 м
# (`stereo_earned_probe`), а рулю нужно 60. Переключать живой тракт на неё — сознательно ослепить руль,
# пока база не станет широкой. Пара — для замеров и для reach-масштаба, не для дороги.
STEREO = os.environ.get("CAP_STEREO", "1") == "1"
BASELINE = float(os.environ.get("CAP_BASELINE", 0.12))     # метры между глазами
DT = 0.05                      # 20 Hz physics
CAPTURE_EVERY = 4              # → 5 Hz frames; at 9 m/s that is 1.8 m apart, at 3 m/s 0.6 m
CRUISE, SLOW = 9.0, 3.0        # m/s — open road vs tight corner
CURV_GAIN = 0.22               # how hard curvature ahead pulls the target speed down
LOOKAHEAD_MIN, LOOKAHEAD_K = 4.0, 0.9      # metres, and metres per m/s of speed
MAX_TICKS_PER_LAP = 4000
JITTER_LAT, JITTER_YAW = 0.7, 4.0
# ⭐⭐ БОКОВОЕ КАЧАНИЕ В ПОЛОСЕ (`CAP_SWAY_M` метров, `CAP_SWAY_S` секунд период). Ради него и
# заведено: у ПАРАЛЛАКСА база есть БОКОВОЙ разнос точек съёмки, а на прямой он тождественно ноль
# (мерено 08-18: медиана 0.000 м) — оттого третье свидетельство на всех прежних записях не входило
# НИ РАЗУ. Качание даёт базу, которая РАСТЁТ с числом кадров между парой, и это ровно та величина,
# по которой меряется, докуда держится сопоставление задержанного вида.
# ⊙ Двигать сам глаз нельзя: `set_transform` у прикреплённого сенсора в CARLA 0.10 задаёт МИРОВОЕ
# положение, и камера отрывается от машины (проверено). Качается тело — глаз едет с ним.
SWAY_M = float(os.environ.get("CAP_SWAY_M", 0.0))
SWAY_S = float(os.environ.get("CAP_SWAY_S", 4.0))
# ⭐⭐ СТОЙКА ГОЛОВЫ (`CAP_HEAD_M` метров) — ДВА ПОЛОЖЕНИЯ ГЛАЗА В ОДНОМ МИГЕ. Тело качать
# бесполезно: машина не успевает вильнуть за кадр, и качание даёт базу ВМЕСТЕ с проездом, а мерено
# 08-20, что рушит сопоставление именно ПРОЕЗД (10-25 м: 83-91% против **18.0%** при малом проезде и
# той же базе). У человека параллакс даёт движение ГОЛОВЫ — база без продольного хода, — и акт
# субстрата (`world.sway`) устроен так же. Двигать прикреплённый сенсор в CARLA 0.10 нельзя
# (`set_transform` задаёт МИРОВОЕ положение), поэтому оба положения снимаются одновременно.
HEAD_M = float(os.environ.get("CAP_HEAD_M", 0.0))
# ⭐⭐⭐⭐ ПЕРИФЕРИЯ (`CAP_WIDE_FOV`, по умолчанию ВКЛЮЧЕНА). Ни одна запись широкого потока не
# содержала, и это делало периферию НЕСУДИМОЙ: `honesty` идёт по записям и физически не мог её
# увидеть, а живой MetaDrive её не передавал. Орган работал в проде и не заходил ни к одному судье.
# ⊙ Она есть ОТДЕЛЬНЫЙ СЕНСОР со своим углом и своим разрешением, а не тот же кадр пошире: у
#   прямолинейной линзы `f = (W/2)/tan(fov/2)`, поэтому при одной ширине шире угол значит грубее
#   пиксель. Разделение «широкая тупая ⊕ узкая острая» и есть та анатомия, которую тракт объявляет.
# ⚠ Разрешение берётся ВДВОЕ меньше острого — ровно та пара, что стои́т в живом мире (1024×576 при
#   90° против 512×288 при 150°), чтобы запись и живой мир судились одним прибором.
WIDE_FOV = float(os.environ.get("CAP_WIDE_FOV", 150.0))
WIDE_W = int(os.environ.get("CAP_WIDE_W", 0)) or max(W // 2, 32)
WIDE_H = int(os.environ.get("CAP_WIDE_H", 0)) or max(H // 2, 32)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _curvature_ahead(route, ri, span=12):
    """Degrees of heading change over the next ~span·STEP_M metres of ROUTE — known before the corner
    is reached, which is what lets the car brake INTO it rather than discover it."""
    a = route[min(ri, len(route) - 1)].transform.rotation.yaw
    b = route[min(ri + span, len(route) - 1)].transform.rotation.yaw
    return abs((b - a + 180.0) % 360.0 - 180.0)


def _advance(route, loc, ri):
    """Nearest route index at or ahead of `ri` — progress along the route, never backwards."""
    best, bd = ri, route[ri].transform.location.distance(loc)
    for j in range(ri + 1, min(ri + 40, len(route))):
        d = route[j].transform.location.distance(loc)
        if d < bd:
            best, bd = j, d
    return best


def main() -> int:
    import carla
    import queue

    os.makedirs(OUT, exist_ok=True)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = DT
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name", "").startswith("baddle_"):
                try:
                    a.destroy()
                except Exception:
                    pass
        cmap = world.get_map()

        wp = cmap.get_waypoint(cmap.get_spawn_points()[0].location, project_to_road=True)
        route, travelled = [wp], 0.0
        while travelled < ROUTE_M:
            nxt = route[-1].next(STEP_M)
            if not nxt:
                break
            pick = nxt[0]
            if len(nxt) > 1:                       # at a fork keep the straightest continuation
                cur = route[-1].transform.rotation.yaw
                pick = min(nxt, key=lambda w: abs((w.transform.rotation.yaw - cur + 180) % 360 - 180))
            travelled += route[-1].transform.location.distance(pick.transform.location)
            route.append(pick)
        print(f"[drive] {len(route)} waypoints, {travelled:.0f} m", flush=True)

        cam_bp = bp.find("sensor.camera.rgb")
        dep_bp = bp.find("sensor.camera.depth")
        # ⊙⊙ СЕМАНТИКА (`CAP_SEMANTIC=1`) — ЭТАЛОН ПО ПИКСЕЛЯМ, которого нет ни в одной записи.
        # Без неё вопросы «дробится ли вещь» и «слиплись ли две» решаются косвенно: своей метрики у
        # них нет, а синтетические сцены для этого негодны (порог границы субстрат-относителен, у
        # синтетики статистика произвольна — проба ошиблась пять раз, `occlusion_probe`).
        # ⚠ Камера ставится НА ТОТ ЖЕ ГЛАЗ, что RGB и глубина: иное положение сделало бы разметку
        # несопоставимой попиксельно, а это ровно тот молчаливый стык, на котором проект горел.
        # ⊙⊙⊙ ЭКЗЕМПЛЯРЫ, А НЕ КЛАССЫ. Чистота по КЛАССУ поощряет дробление по построению:
        # половина машины — 100% «машина», и осколок чище целой вещи. Судить «собрали или
        # раздробили» можно только поэкземплярной разметкой (IoU с ЭКЗЕМПЛЯРОМ), иначе метрика
        # награждает ровно тот дефект, который ищется.
        SEM = os.environ.get("CAP_SEMANTIC", "").strip() not in ("", "0")
        # ⚠ ЭКЗЕМПЛЯРНАЯ камера РОНЯЕТ ПРОЦЕСС на CARLA 0.10/UE5 (жёсткий выход без трейсбека,
        # изолировано: тот же захват с семантической проходит целиком). Берётся семантическая,
        # а «вещь» ниже по течению = связная область одного класса. ⊗ Не пере-пробовать без
        # обновления симулятора.
        sem_bp = bp.find("sensor.camera.semantic_segmentation") if SEM else None
        for b in (cam_bp, dep_bp) + ((sem_bp,) if sem_bp is not None else ()):
            b.set_attribute("image_size_x", str(W))
            b.set_attribute("image_size_y", str(H))
            b.set_attribute("fov", str(FOV))
        wide_bp = None
        if WIDE_FOV > 0.0:
            wide_bp = bp.find("sensor.camera.rgb")
            wide_bp.set_attribute("image_size_x", str(WIDE_W))
            wide_bp.set_attribute("image_size_y", str(WIDE_H))
            wide_bp.set_attribute("fov", str(WIDE_FOV))
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_drive_probe")
        veh = world.try_spawn_actor(vbp, route[0].transform)
        if veh is None:
            print("[drive] spawn blocked")
            return 1
        actors.append(veh)
        # ⊙⊙ ТРАФИК (`CAP_TRAFFIC=N`) — без него в ближней зоне НЕТ ПРЕДМЕТОВ, одна дорога. Мерено
        # 07-30 на `carla_stereo_1024`: пиксели «не пол и ближе 10 м» это 0.7% кадра и восемь кадров
        # из пятнадцати, а по составу — не машины, а высокое близкое (медианная строка 44 из 576,
        # то есть крона и фасады). На такой выборке точность стерео вблизи судить нельзя: судишь
        # то, чего в кадре нет. Машины ставятся на ближайшие к маршруту точки спавна и едут сами.
        n_traf = int(os.environ.get("CAP_TRAFFIC", 0))
        if n_traf > 0:
            tm = client.get_trafficmanager()
            tm.set_synchronous_mode(True)     # ⚠ мир синхронный — без этого автопилот не идёт в такт
            r_locs = [w.transform.location for w in route]
            pts = sorted(world.get_map().get_spawn_points(),
                         key=lambda p: min(p.location.distance(l) for l in r_locs))
            tbps = bp.filter("vehicle.*")
            put = 0
            for p in pts[1:]:
                if put >= n_traf:
                    break
                a = world.try_spawn_actor(tbps[put % len(tbps)], p)
                if a is not None:
                    a.set_autopilot(True, tm.get_port())
                    actors.append(a)
                    put += 1
            print(f"[drive] трафик: поставлено {put} из {n_traf}", flush=True)
        eye = carla.Transform(carla.Location(x=1.4, z=1.5))
        # ⭐⭐⭐⭐ ВЕСТИБУЛЯР ЗАПИСЫВАЕТСЯ С ДАТЧИКА, А НЕ ВЫВОДИТСЯ ИЗ ПОЗЫ (08-28). До сегодня ни
        # одна запись не несла ни перегрузок, ни поворота, и всякая проба, которой нужен вестибуляр,
        # обязана была считать его из позы — то есть спрашивать у СЛЕДСТВИЯ то, чем живёт причина.
        # Датчик тот же и слушается той же строкой, что в живом тракте (`process/carla_host`):
        # `ay` боковая удельная сила (отолиты) · `ax` продольная · `gz` гироскоп (полукружные).
        imu_latest = {"ax": 0.0, "ay": 0.0, "gz": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=veh)
        actors.append(imu)
        imu.listen(lambda m: imu_latest.update(ax=float(m.accelerometer.x),
                                               ay=float(m.accelerometer.y),
                                               gz=float(m.gyroscope.z)))
        cam = world.spawn_actor(cam_bp, eye, attach_to=veh)
        dep = world.spawn_actor(dep_bp, eye, attach_to=veh)
        actors += [cam, dep]
        q, qd = queue.Queue(), queue.Queue()
        cam.listen(q.put)
        dep.listen(qd.put)
        sem = qs = None
        if sem_bp is not None:
            sem = world.spawn_actor(sem_bp, eye, attach_to=veh)
            actors.append(sem)
            qs = queue.Queue()
            sem.listen(qs.put)
        cam_w = qw = None
        if wide_bp is not None:
            # ⚠ НА ТОТ ЖЕ ГЛАЗ, что RGB/глубина/семантика: иное положение развело бы углы, и
            #   сведение двух источников в одну сетку перестало бы быть сведением.
            cam_w = world.spawn_actor(wide_bp, eye, attach_to=veh)
            actors.append(cam_w)
            qw = queue.Queue()
            cam_w.listen(qw.put)
            _fw = WIDE_W / (2 * math.tan(math.radians(WIDE_FOV) / 2))
            print(f"[drive] ПЕРИФЕРИЯ: {WIDE_FOV:.0f}° · {WIDE_W}×{WIDE_H} · пиксель "
                  f"{math.degrees(math.atan(1.0 / _fw)) * 60:.2f}' против "
                  f"{math.degrees(math.atan(2 * math.tan(math.radians(FOV) / 2) / W)) * 60:.2f}' у острой",
                  flush=True)
        cam_hl = cam_hr = qhl = qhr = None
        if HEAD_M > 0.0:
            cam_hl = world.spawn_actor(cam_bp, carla.Transform(
                carla.Location(x=1.4, y=-HEAD_M, z=1.5)), attach_to=veh)
            cam_hr = world.spawn_actor(cam_bp, carla.Transform(
                carla.Location(x=1.4, y=+HEAD_M, z=1.5)), attach_to=veh)
            actors += [cam_hl, cam_hr]
            qhl, qhr = queue.Queue(), queue.Queue()
            cam_hl.listen(qhl.put); cam_hr.listen(qhr.put)
            print(f"[drive] СТОЙКА ГОЛОВЫ: два положения глаза ±{HEAD_M:.2f} м ⇒ база "
                  f"{2*HEAD_M:.2f} м при НУЛЕВОМ проезде", flush=True)
        cam_r = qr = None
        if STEREO:
            # ⚠ ПРАВЫЙ глаз смещён по +y (вправо в осях машины) — именно этого ждёт орган глубины:
            # он катит правый кадр ВПРАВО и ищет совпадение, а у пары «левый в начале координат,
            # правый правее» близкая точка в правом кадре стоит ЛЕВЕЕ на d = f·b/Z.
            eye_r = carla.Transform(carla.Location(x=1.4, y=BASELINE, z=1.5))
            cam_r = world.spawn_actor(cam_bp, eye_r, attach_to=veh)
            actors.append(cam_r)
            qr = queue.Queue()
            cam_r.listen(qr.put)
            print(f"[drive] СТЕРЕО: база {BASELINE:.3f} м · f = {W / (2 * math.tan(math.radians(FOV) / 2)):.0f} px"
                  f" ⇒ диспаритет 1 px на {W / (2 * math.tan(math.radians(FOV) / 2)) * BASELINE:.1f} м,"
                  f" {int(os.environ.get('CAP_MAXD', 24))} px на"
                  f" {W / (2 * math.tan(math.radians(FOV) / 2)) * BASELINE / int(os.environ.get('CAP_MAXD', 24)):.2f} м",
                  flush=True)

        rng = np.random.default_rng(11)
        cap = len(route) * LAPS * 3
        # ⊗⊗⊗⊗ БУФЕРЫ ЖИЛИ В ОПЕРАТИВНОЙ, И ЭТО ОГРАНИЧИВАЛО НЕ ДИСК, А ЧЕСТНОСТЬ ПРОГОНА. Кадр
        # 1024×576 со стерео, широкой, глубиной и семантикой стои́т ~6.9 МБ; при `cap` в две-три
        # тысячи это два десятка гигабайт, а `np.save(arr[:k])` в конце делал ЕЩЁ ОДНУ копию. Оттого
        # вся `media` и снята на 256×144 — то есть разрешение записи выбирала не оптика тела, а
        # размер планки в питоне. ⇒ пишем СРАЗУ НА ДИСК (`open_memmap`), и потолок исчезает.
        _TMP = os.path.join(OUT, ".tmp")
        os.makedirs(_TMP, exist_ok=True)

        def _alloc(name, shape, dtype):
            return np.lib.format.open_memmap(os.path.join(_TMP, name + ".npy"),
                                             mode="w+", dtype=dtype, shape=shape)

        frames = _alloc("frames", (cap, H, W, 3), np.uint8)
        depths = _alloc("depths", (cap, H, W), np.float32)
        sems = _alloc("semantic", (cap, H, W), np.uint8) if sem is not None else None
        # ⚠ ПОЗЫ ТОЖЕ НА ДИСК. Первый прогон 08-28 упал на обрезке кадров — картинки уцелели в
        # `.tmp`, а позы жили в оперативной и пропали вместе с процессом. А позы и есть смысл этого
        # прогона: команда и вестибуляр. Что дорого — то пишется сразу.
        poses = _alloc("poses", (cap, POSE_N), np.float64)   # раскладка — `utils.recording.POSE_COLS`
        rights = _alloc("frames_right", (cap, H, W, 3), np.uint8) if STEREO else None
        wides = _alloc("frames_wide", (cap, WIDE_H, WIDE_W, 3), np.uint8) if cam_w is not None else None
        heads = ((_alloc("head_l", (cap, H, W, 3), np.uint8),
                  _alloc("head_r", (cap, H, W, 3), np.uint8)) if cam_hl is not None else None)
        k = 0
        for lap in range(LAPS):
            tr = route[0].transform
            yaw0 = tr.rotation.yaw
            loc0 = carla.Location(x=tr.location.x, y=tr.location.y, z=tr.location.z + 0.3)
            rot0 = carla.Rotation(pitch=0.0, yaw=yaw0, roll=0.0)
            if lap > 0:                                   # a different approach, not a replay
                lat = float(rng.uniform(-JITTER_LAT, JITTER_LAT))
                loc0.x += lat * math.cos(math.radians(yaw0 + 90.0))
                loc0.y += lat * math.sin(math.radians(yaw0 + 90.0))
                rot0.yaw += float(rng.uniform(-JITTER_YAW, JITTER_YAW))
            veh.set_transform(carla.Transform(loc0, rot0))
            veh.set_target_velocity(carla.Vector3D(0, 0, 0))
            veh.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
            cruise = CRUISE * (0.85 + 0.10 * lap)         # nobody drives a road at the same speed twice
            ri, ticks, lap0 = 0, 0, k
            for _ in range(4):                            # let the drop settle before driving
                world.tick()
                q.get(timeout=20.0), qd.get(timeout=20.0)
                if qs is not None:
                    qs.get(timeout=20.0)
                # ⚠ ПРАВУЮ ОЧЕРЕДЬ ДРЕНИРОВАТЬ ТОЖЕ, иначе за четыре такта на круг она уходит вперёд
                # и пара РАЗЪЕЗЖАЕТСЯ: левый кадр от одного мгновения, правый от другого. Блок-матчинг
                # на такой паре даёт правдоподобную карту неверной глубины — тракт, питающийся мусором.
                if STEREO:
                    qr.get(timeout=20.0)
                if qw is not None:
                    qw.get(timeout=20.0)
            while ri < len(route) - 2 and ticks < MAX_TICKS_PER_LAP:
                t = veh.get_transform()
                loc = t.location
                v = veh.get_velocity()
                speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                ri = _advance(route, loc, ri)

                # STEER — pure pursuit toward a point that recedes as the car speeds up
                look = LOOKAHEAD_MIN + LOOKAHEAD_K * speed
                tgt_i, acc = ri, 0.0
                while tgt_i < len(route) - 1 and acc < look:
                    acc += route[tgt_i].transform.location.distance(route[tgt_i + 1].transform.location)
                    tgt_i += 1
                tp = route[tgt_i].transform.location
                tpx, tpy = tp.x, tp.y
                if SWAY_M > 0.0:
                    # ⊙ Прицел сносится ПОПЕРЁК маршрута по синусу — тело идёт за ним, и глаз
                    #   выписывает боковую дугу, не сходя с полосы.
                    _yaw = math.radians(route[tgt_i].transform.rotation.yaw)
                    _off = SWAY_M * math.sin(2.0 * math.pi * (ticks * DT) / max(SWAY_S, 1e-3))
                    tpx, tpy = tp.x - _off * math.sin(_yaw), tp.y + _off * math.cos(_yaw)
                desired = math.atan2(tpy - loc.y, tpx - loc.x)
                err = (desired - math.radians(t.rotation.yaw) + math.pi) % (2 * math.pi) - math.pi
                steer = _clamp(err / (math.pi / 4.0), -1.0, 1.0)

                # SPEED — the corner is known before it arrives, so the car brakes INTO it
                want = max(SLOW, cruise - CURV_GAIN * _curvature_ahead(route, ri))
                dv = want - speed
                ctrl = carla.VehicleControl(
                    throttle=float(_clamp(0.45 * dv, 0.0, 0.75)),
                    steer=float(steer),
                    brake=float(_clamp(-0.35 * dv, 0.0, 1.0)))
                veh.apply_control(ctrl)
                world.tick()
                img, idp = q.get(timeout=20.0), qd.get(timeout=20.0)
                ism = qs.get(timeout=20.0) if qs is not None else None
                imr = qr.get(timeout=20.0) if STEREO else None
                imw = qw.get(timeout=20.0) if qw is not None else None
                ihl = qhl.get(timeout=20.0) if qhl is not None else None
                ihr = qhr.get(timeout=20.0) if qhr is not None else None
                if ticks % CAPTURE_EVERY == 0 and k < cap:
                    frames[k] = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(H, W, 4)[..., :3][..., ::-1]
                    raw = np.frombuffer(idp.raw_data, dtype=np.uint8).reshape(H, W, 4).astype(np.float64)
                    depths[k] = ((raw[..., 2] + raw[..., 1] * 256.0 + raw[..., 0] * 65536.0)
                                 / 16777215.0 * 1000.0).astype(np.float32)
                    if sems is not None and ism is not None:
                        # ⊙ У instance-камеры класс лежит в КРАСНОМ канале, а НОМЕР ЭКЗЕМПЛЯРА
                        # в зелёном ⊕ синем. Сохраняются все три: класс отдельным слоем, экземпляр
                        # собранным целым — иначе две машины одного класса неразличимы.
                        sems[k] = np.frombuffer(ism.raw_data, dtype=np.uint8
                                                ).reshape(H, W, 4)[..., 2]  # класс в КРАСНОМ
                    if STEREO:
                        rights[k] = np.frombuffer(imr.raw_data, dtype=np.uint8
                                                  ).reshape(H, W, 4)[..., :3][..., ::-1]
                    if wides is not None and imw is not None:
                        wides[k] = np.frombuffer(imw.raw_data, dtype=np.uint8
                                                 ).reshape(WIDE_H, WIDE_W, 4)[..., :3][..., ::-1]
                    if heads is not None and ihl is not None and ihr is not None:
                        heads[0][k] = np.frombuffer(ihl.raw_data, dtype=np.uint8
                                                    ).reshape(H, W, 4)[..., :3][..., ::-1]
                        heads[1][k] = np.frombuffer(ihr.raw_data, dtype=np.uint8
                                                    ).reshape(H, W, 4)[..., :3][..., ::-1]
                    # ⊗ ТАНГАЖ И КРЕН БРАЛИСЬ БЫ ИЗ ТОГО ЖЕ `t.rotation`, ЧТО И `yaw`, и не
                    # брались — оттого горизонт всей `media` заморожен на 0.5 (см. `POSE_COLS`).
                    # ⊗⊗⊗⊗ ВЫСОТА ГЛАЗА МЕРЯЕТСЯ У МИРА, А НЕ ОБЪЯВЛЯЕТСЯ. `carla_host.EYE_H_M`
                    # говорит 1.5 — столько же, сколько монтаж камеры от КОРНЯ машины, — но корень
                    # CARLA сидит НИЖЕ дороги (колёса ниже него): мерено 08-25, −0.198 м, так что
                    # глаз стои́т на ~1.302 и объявление врёт на **+15.2%**. Та же болезнь, что у
                    # MetaDrive (там 36%) и по той же причине: высота считалась ОТ НАЧАЛА КУЗОВА.
                    # ⊙ Покадрово: подвеска дышит, и высота дышит с ней.
                    _cz = float(cam.get_transform().location.z)
                    _wp = world.get_map().get_waypoint(loc)
                    _eh = _cz - float(_wp.transform.location.z) if _wp is not None else 0.0
                    # ⊗⊗⊗⊗ КОМАНДА СТОЯЛА ЗДЕСЬ ЖЕ И ВЫБРАСЫВАЛАСЬ. `ctrl` строится тиком выше
                    # (руль, газ, тормоз), машина им РЕАЛЬНО ведётся — а в запись шёл только ИСХОД.
                    # Оттого судья вождения и не мог спросить «что я сделал → что вышло»: мерено
                    # 08-27, прожитый акт из позы не несёт о следующем виде ничего (−0.002).
                    poses[k] = (loc.x, loc.y, t.rotation.yaw, lap, speed,
                                t.rotation.pitch, t.rotation.roll, _eh,
                                float(ctrl.steer), float(ctrl.throttle) - float(ctrl.brake),
                                imu_latest["ay"], imu_latest["ax"], imu_latest["gz"])
                    k += 1
                ticks += 1
            sp = poses[lap0:k, POSE_COLS.index("speed")]
            print(f"[drive] lap {lap}: {k - lap0} frames, {ticks} ticks, "
                  f"speed {sp.min():.1f}–{sp.max():.1f} m/s (mean {sp.mean():.1f})", flush=True)
        def _finalise(name, arr, n):
            """Обрезать до `n` кадров ПОТОКОМ — ни один массив целиком в память не поднимается."""
            if arr is None:
                return
            dst = np.lib.format.open_memmap(os.path.join(OUT, name + ".npy"), mode="w+",
                                            dtype=arr.dtype, shape=(int(n),) + arr.shape[1:])
            for _s in range(0, int(n), 64):
                _e = min(_s + 64, int(n))      # ⚠ хвост: у приёмника осталось меньше 64 строк
                dst[_s:_e] = arr[_s:_e]
            dst.flush(); del dst

        if heads is not None:
            _finalise("head_l", heads[0], k)
            _finalise("head_r", heads[1], k)
        _finalise("frames", frames, k)
        _finalise("depths", depths, k)
        _finalise("poses", poses, k)
        if sems is not None:
            _finalise("semantic", sems, k)
        if STEREO:
            _finalise("frames_right", rights, k)
        if wides is not None:
            _finalise("frames_wide", wides, k)
            # ⊙ ЗАКОН ПЕРИФЕРИИ ЛЕЖИТ РЯДОМ С ЕЁ КАДРАМИ. Вывести его из формы массива нельзя: угол
            #   и размер независимы, а `heading_frac`/`eye_h` у неё те же, что у острой (тот же глаз).
            np.save(os.path.join(OUT, "wide.npy"),
                    np.array([WIDE_FOV, WIDE_W, WIDE_H], dtype=np.float64))
        allsp = np.asarray(poses[:k, POSE_COLS.index("speed")])   # снять ДО закрытия memmap
        del frames, depths, rights, wides, sems, heads, poses     # закрыть memmap до удаления
        import shutil as _sh
        _sh.rmtree(_TMP, ignore_errors=True)
        print(f"[drive] {k} frames over {LAPS} driven laps → {OUT}", flush=True)
        print(f"[drive] speed across the capture: {allsp.min():.1f}–{allsp.max():.1f} m/s, "
              f"sd {allsp.std():.2f} — THIS is what the teleport had none of", flush=True)
        return 0
    finally:
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
