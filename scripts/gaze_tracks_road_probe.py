"""gaze_tracks_road_probe — ВЕДЁТ ли взгляд за дорогой, и доходит ли это до руля.

Руль читает горизонталь взгляда: `gaze_bias = (held − 0.5) × 4.2` (runtime_sensors, дорсальный
гейт). Значит у правки «взгляд стал состоянием» есть прямое следствие для вождения: пока глаз
СТОИТ, стоит и смещение руля. Старый взгляд пере-выбирался каждый кадр с гауссианом пурсуита вокруг
прошлой точки — то есть шёл ЗА уезжающей точкой; новый держится, пока соперник не перебьёт запас.

Меряется на одинаковых мирах (сиды 0,1,2), в каждом срезе кода отдельно:
  1. ДВИЖЕТСЯ ли глаз      — медиана |Δcx| и доля кадров без сдвига;
  2. ВЕДЁТ ли за дорогой   — corr(cx−0.5, кривизна впереди). Метрика НАКАЗЫВАЕТ замерший глаз;
  3. ПРЕДВИДИТ ли поворот  — та же корреляция со сдвигом на 10 кадров (0.6 с) вперёд: смотрит ли
     глаз туда, где дорога будет. Задумывалось контролем, оказалось отдельным измерением;
  4. доходит ли до РУЛЯ    — corr(руль, кривизна);
  5. ИСХОД                 — съезды с полотна.

⚠ Съезд считается ТОЛЬКО событием из латча (бит 0). Порог |car_x| > 0.92 снаружи шага недостижим по
построению: мир стягивает машину обратно (×0.674) внутри того же `step()`.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == "scripts" else r"C:\git\Baddle"
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("GTR_FRAMES", 700))
SEEDS = [int(s) for s in os.environ.get("GTR_SEEDS", "0,1,2").split(",")]
LEAD = 10                                    # кадров (~0.6 с) — на сколько глаз обгоняет дорогу
from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def run_one(seed: int):
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    global _ACCEPTS
    _ACCEPTS = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(w=256, h=144, lights=[], seed=seed)
    rows = []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        curv = float(world.nav_hint())
        # ⊙ Проба ходит по СРЕЗАМ КОДА, и у старых сигнатура беднее (отолиты g_lat/g_lon пришли
        # 07-22). Аргументы фильтруются по фактической сигнатуре — иначе сравнение срезов ломается
        # об историю API, а не об то, что мы меряем.
        kw = dict(depth=world.depth, semantic=world.semantic, nav=curv,
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in _ACCEPTS})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        vs = getattr(rt, "_video_stream", None)
        fov = getattr(vs, "_last_fovea", None) or {}
        rows.append((float(fov.get("cx", 0.5)), float(fov.get("cy", 0.5)), curv, steer,
                     float(world.car_x), float(world.speed),
                     1.0 if (int(kinds or 0) & 1) else 0.0))
    return np.array(rows, dtype=float)


def corr(u, v):
    if len(u) < 3 or u.std() < 1e-9 or v.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(u, v)[0, 1])


def main():
    # ⊙ Печатаю ПОСИДНО, потому что сравнение между срезами кода — ПАРНОЕ: тот же сид = тот же мир,
    # и разница по паре несёт куда меньше разброса, чем разница средних. Событийные метрики (съезды)
    # гуляют втрое от сида к сиду; |car_x| — среднее по 700 кадрам, и ведёт себя спокойно.
    print(f"{'сид':>4}{'|Δcx| мед':>11}{'стоит':>8}{'в поворот':>11}{'предвидит':>11}"
          f"{'руль~кривизна':>15}{'съездов':>9}{'|car_x|':>9}{'скорость':>10}")
    acc = []
    for s in SEEDS:
        a = run_one(s)
        cx, cy, curv, st, carx, spd, off = (a[:, i] for i in range(7))
        d = np.abs(np.diff(cx))
        row = (float(np.median(d)), float((d < 1e-6).mean()),
               corr(cx - 0.5, curv), corr((cx - 0.5)[:-LEAD], curv[LEAD:]),
               corr(st, curv), float(off.sum()), float(np.abs(carx).mean()),
               float(spd.mean()))
        acc.append(row)
        print(f"{s:>4}{row[0]:>11.4f}{row[1]:>8.0%}{row[2]:>+11.3f}{row[3]:>+11.3f}"
              f"{row[4]:>+15.3f}{int(row[5]):>9}{row[6]:>9.3f}{row[7]:>10.3f}", flush=True)
    arr = np.array(acc, dtype=float)
    m, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1) if len(acc) > 1 else np.zeros(8)
    print(f"{'сред':>4}{m[0]:>11.4f}{m[1]:>8.0%}{m[2]:>+11.3f}{m[3]:>+11.3f}"
          f"{m[4]:>+15.3f}{m[5]:>9.1f}{m[6]:>9.3f}{m[7]:>10.3f}")
    print(f"{'σ':>4}{'':>11}{'':>8}{sd[2]:>11.3f}{sd[3]:>11.3f}{sd[4]:>15.3f}"
          f"{sd[5]:>9.1f}{sd[6]:>9.3f}")
    print(f"\n  ПАРНО сравнивать по сидам · съездов на 100 кадров {100 * m[5] / FRAMES:.2f} · "
          f"кадров на сид {FRAMES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
