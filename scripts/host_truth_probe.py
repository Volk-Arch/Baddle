"""host_truth_probe — ИСТИНА ХОСТА для ответов звеньев тела: чем кузов CARLA отвечает педали и рулю (роадмап II · 58).

Звено тела проживает свой ответ само — пробой и своими актами (`process/muscle`); с чем его сверять? Не с учителем: его
усиления — его регулятор в замкнутой петле и его рабочие точки (09-23: ноги 3.90 учителя через ноль против 2.05 своего старта
на одной машине). Истину даёт сам мир — манёвром, которым звено и живёт, в тех же единицах:

  педаль  толчки газа ИЗ ПОКОЯ длиной самого долгого лага пробы (0.9 с) на четырёх уровнях (0.25 · 0.5 · 0.75 · 1.0), между
          ними тормоз до стоянки; чувство — средний продольный толчок отолита (IMU `ax`) за толчок → прямая «газ → толчок»:
          НАКЛОН и ПОРОГ (газ, с которого мотор толкает) — те же два числа, что проживает мышца ног (`gain` · `−bias/gain`);
  руль    на СВОЁМ ходу тела (`HT_STEER_V`, 7 м/с; газ держит ход) толчки руля В ЕДИНИЦЕ ТЯГИ РУК (руль·ход = половина хода
          пробы, знаки «+ − − +»; длина `HT_STEER_SPAN` — 0.9 с толчок пробы, дольше — установившийся ответ), чувство —
          рыскание гироскопа во второй половине толчка → поворот на единицу руль·ход: то, что проживает мышца рук на своём
          ходу (ответ руля зависит от рабочей точки: на 1 м/с толчок пробы есть полруля).

Руль мерится на ПРЯМОЙ с запасом (спавн с самой длинной прямой полосой впереди, `HT_SPAWN` — задать свой) и без касаний
(датчик столкновений, снос от оси полосы; толчки не на свободной прямой — `hands_gain` None). Руль хоста — КВАДРАТ команды
(κ = 0.32·руль·|руль| на своём ходу; 09-23, 1797 пар своих ног): ответ на единицу руль·ход зависит от самого руля, и толчок
пробы (руль = 0.5/ход) мерит его в своей точке — на малом ходу руль пробы крупнее, и «ответ падал с ходом» (0.053 → 0.037 на
3…4.7 м/с, 0.022 на 7.3 — чистая прямая).

Проба мира, не органа: органа в ней нет. Печатает таблицу и строку JSON (`HOST_TRUTH {...}`).
⚠ Runs on .venv-carla10 (py3.12 wheel ABI), CARLA должна быть поднята; мир то же кольцо, что у судьи:
    .venv-carla10/Scripts/python.exe scripts/host_truth_probe.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.swallow import swallowed  # noqa: E402

FPS = 20.0
SPAN = 0.9                 # самый долгий лаг пробы мышцы (`process.muscle.LAGS[-1]`) — длина толчка
HALF = 0.5                 # толчок пробы — половина хода (`process.muscle.HALF`)
SPAWN = os.environ.get("HT_SPAWN")        # None — спавн с самой длинной прямой полосой впереди
#: длина толчка руля, с: 0.9 — толчок пробы (что живёт проба рук); дольше — установившийся ответ, которым живёт дуга рук
STEER_SPAN = float(os.environ.get("HT_STEER_SPAN", str(SPAN)))
#: на каком ходу мерить руль, м/с: руки живут и пробуют себя на СВОЁМ ходу тела (`Wheel._trial`: ответ руля зависит от рабочей
#:   точки — на 1 м/с толчок пробы есть полруля); ход учителя кольца ~7…8 м/с
STEER_V = float(os.environ.get("HT_STEER_V", "7.0"))


def main() -> int:
    import carla

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        cmap = world.get_map()

        def straight(sp):                                   # сколько метров полоса идёт прямо (±2°) и без перекрёстка
            wp0 = cmap.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp0 is None:
                return 0.0
            wp_, d = wp0, 0.0
            while d < 300.0:
                nx = wp_.next(2.0)
                if not nx or nx[0].is_junction:
                    break
                dy = abs(((nx[0].transform.rotation.yaw - wp0.transform.rotation.yaw + 180.0) % 360.0) - 180.0)
                if dy > 2.0:
                    break
                wp_, d = nx[0], d + 2.0
            return d
        sps = cmap.get_spawn_points()
        k_sp = int(SPAWN) if SPAWN is not None else max(range(len(sps)), key=lambda i: straight(sps[i]))
        at = sps[k_sp]
        print(f"спавн {k_sp}: прямая полоса впереди {straight(at):.0f} м")
        wp = cmap.get_waypoint(at.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        tf = wp.transform if wp is not None else at
        tf.location.z += 0.3
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        ego = world.spawn_actor(vbp, tf)
        actors.append(ego)
        imu_latest = {"ax": 0.0, "gz": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        imu.listen(lambda m: imu_latest.update(ax=float(m.accelerometer.x), gz=float(m.gyroscope.z)))
        hits = []
        col = world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        actors.append(col)
        col.listen(lambda e: hits.append(1))

        def off_lane():                                     # метров от оси ближайшей полосы
            tp = ego.get_transform()
            wl = cmap.get_waypoint(tp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            return tp.location.distance(wl.transform.location) if wl is not None else float("nan")

        def tick(throttle=0.0, brake=0.0, steer=0.0):
            ego.apply_control(carla.VehicleControl(throttle=float(throttle), brake=float(brake), steer=float(steer)))
            world.tick()
            v = ego.get_velocity()
            return math.hypot(v.x, v.y), float(imu_latest["ax"]), float(imu_latest["gz"])

        for _ in range(int(3 * FPS)):                       # кузов садится на подвеску, стоит на тормозе
            tick(brake=1.0)

        print("ПЕДАЛЬ — толчки газа из покоя (0.9 с), между ними тормоз до стоянки")
        levels, pushes = (0.25, 0.5, 0.75, 1.0), []
        for g in levels:
            for _ in range(int(2.0 * FPS)):
                tick(brake=1.0)
            ax = []
            for i in range(int(SPAN * FPS)):
                v, a, _ = tick(throttle=g)
                ax.append(a)
            push = float(np.mean(ax[1:]))                     # первый тик — отклик мира на команду прошлого тика
            pushes.append(push)
            print(f"   газ {g:.2f}: толчок {push:+.2f} м/с² (ход к концу толчка {v:.2f} м/с)")
            for _ in range(int(2.5 * FPS)):
                tick(brake=1.0)
        A = np.vstack([np.asarray(levels), np.ones(len(levels))]).T
        slope, icpt = np.linalg.lstsq(A, np.asarray(pushes), rcond=None)[0]
        thr = -icpt / slope if slope > 0 else float("nan")
        print(f"   ⇒ прямая: наклон {slope:.2f} м/с² на единицу газа · порог газа {thr:.2f} · через ноль {np.mean(np.asarray(pushes) / np.asarray(levels)):.2f}")

        print(f"РУЛЬ — на ходу {STEER_V:.0f} м/с толчки в единице тяги рук (руль·ход = 0.5) по {STEER_SPAN:.1f} с, знаки «+ − − +»")
        v = 0.0

        def hold(v_now):                                    # газ, что держит ход у STEER_V
            return float(np.clip(0.35 + 0.6 * (STEER_V - v_now), 0.0, 1.0))
        for i in range(int(10 * FPS)):                      # разгон до своего хода и секунда на нём
            v, _a, _w = tick(throttle=hold(v))
            if v >= STEER_V - 0.2:
                for _ in range(int(1.0 * FPS)):
                    v, _a, _w = tick(throttle=hold(v))
                break
        hits.clear()
        ratios, offs = [], []
        for k in range(4):
            sign = 1.0 if k % 4 in (0, 3) else -1.0
            steer = sign * min(1.0, HALF / max(v, 0.5))
            gz = []
            for i in range(int(STEER_SPAN * FPS)):
                v, _a, w = tick(throttle=hold(v), steer=steer)
                gz.append((w, steer * v))
            second = gz[len(gz) // 2:]                         # вторая половина толчка
            ratios.append(float(np.mean([w for w, _p in second]) / np.mean([p for _w, p in second])))
            for _ in range(int(SPAN * FPS)):
                v, _a, _w = tick(throttle=hold(v))
            offs.append(off_lane())
        gain_h = float(np.median(ratios))
        print(f"   поворот на единицу руль·ход по толчкам: {', '.join(f'{r:.3f}' for r in ratios)} · медиана {gain_h:.3f} 1/м (ход {v:.1f} м/с)")
        clean = not hits and max(offs) <= 1.5
        print(f"   касаний {len(hits)} · от оси полосы после толчков {', '.join(f'{o:.2f}' for o in offs)} м → "
              + ("толчки чистые" if clean else "VOID: толчки не на свободной прямой"))
        out = {"feet_slope": round(float(slope), 3), "feet_threshold": round(float(thr), 3),
               "feet_through_zero": round(float(np.mean(np.asarray(pushes) / np.asarray(levels))), 3),
               "hands_gain": round(gain_h, 4) if clean else None, "hands_v": round(float(v), 2), "spawn": k_sp,
               "pushes": [round(p, 3) for p in pushes]}
        print("HOST_TRUTH " + json.dumps(out))
        return 0
    finally:
        for a in actors:
            try:
                if getattr(a, "is_listening", False):
                    a.stop()
            except Exception:
                swallowed()
        for a in actors:
            try:
                a.destroy()
            except Exception:
                swallowed()
        try:
            world.apply_settings(original)
        except Exception:
            swallowed()


if __name__ == "__main__":
    raise SystemExit(main())
