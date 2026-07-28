"""city_throttle_probe — ЧТО связывает педаль в городе.

Школа: в городе газ падает с 44% на первом круге до 1-2% со второго, скорость залипает на 0.551,
круг 36 с вместо 22 — и аварий от этого БОЛЬШЕ (3 → 36), то есть ползание не защищает. Реверс тут
ни при чём (он входит при |speed| < 0.12), и поле на 90° не давится (v_open на углах ВЫШЕ).

У педали четыре звена, и связывать может любое:

    _motor_throttle   привычка (OU-дрожь) ⊕ политика с весом conf = 0.6
          ↓
    cap = 2·v_open − 1              лицензия среды
          ↓
    max(throttle, _pace_floor)      храповик, растущий когда поле разрешает прибавить
          ↓
    throttle

Проба печатает все четыре по кругам и показывает, КАКОЕ из них равно итогу — то и держит. Плюс
доля кадров, где каждое звено оказалось связывающим.

⚠ Метрика, несущая утверждение, тут не «медленно», а «кто именно не пускает»: если итог всё время
равен `_motor_throttle`, поле ни при чём и виновата выученная привычка; если равен капу — среда
честно закрыта; если равен храповику — педаль держит собственная инерция разрешений.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/city_throttle_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
SEED = int(os.environ.get("CT_SEED", 2))
CITY = os.environ.get("CT_CITY", "1") == "1"
from utils.determinism import pin  # noqa: E402

pin()                                # точный харнесс: см. utils/determinism.py


def main():
    import inspect

    from api.runtime import Runtime
    from process.drive_world import DriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = DriveWorld(w=256, h=144, lights=[], city=CITY, seed=SEED)
    rows = []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        vo = float(getattr(fld, "v_open", 1.0) or 1.0) if fld is not None else 1.0
        _vs = getattr(rt, "_video_stream", None)
        rows.append((float(world.lap), float(getattr(rt, "_motor_throttle", 0.0)),
                     2.0 * vo - 1.0, float(getattr(rt, "_pace_floor", 0.0)),
                     throttle, float(world.speed), vo,
                     # ЧУВСТВО ТЕМПА и его эталон: `spd` = gflow/peak, а peak затухает 0.98/тик,
                     # значит после долгого ползания эталон опускается до ползания и spd → 1.0
                     float(getattr(_vs, "_gflow_sm", 0.0) or 0.0),
                     float(getattr(_vs, "_gflow_peak", 1.0) or 1.0),
                     float(getattr(fld, "_sf", 1.0) or 1.0) if fld is not None else 1.0))

    a = np.array(rows, dtype=float)
    lap, habit, cap, pf, thr, spd, vo, gsm, gpk, sf = (a[:, i] for i in range(10))
    print(f"кадров {len(a)} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED}\n")
    print(f"{'круг':>5}{'привычка':>10}{'кап':>8}{'храповик':>10}{'ИТОГ':>8}"
          f"{'v_open':>8}{'скорость':>10}{'поток':>8}{'ПИК':>8}{'sf':>7}{'порог роста':>13}")
    for L in sorted(set(lap.tolist())):
        s = lap == L
        if s.sum() < 30:
            continue
        print(f"{int(L):>5}{habit[s].mean():>10.3f}{cap[s].mean():>8.3f}{pf[s].mean():>10.3f}"
              f"{thr[s].mean():>8.3f}{vo[s].mean():>8.3f}{spd[s].mean():>10.3f}"
              f"{gsm[s].mean():>8.2f}{gpk[s].mean():>8.2f}{sf[s].mean():>7.3f}"
              f"{sf[s].mean() * 1.05:>13.3f}")

    # КТО СВЯЗЫВАЕТ: итог совпадает с чьим значением (в пределах кванта дрожи)
    tol = 0.02
    b_habit = np.abs(thr - habit) <= tol
    b_cap = (np.abs(thr - cap) <= tol) & ~b_habit
    b_pf = (np.abs(thr - pf) <= tol) & ~b_habit & ~b_cap
    # ⊙ Храповик асимметричен: растёт на 0.08·_rel за тик (на тонком ≈ +0.027), а в ветке «иначе»
    # становится min(_pf, max(0, cap)) — то есть ОДИН кадр с cap ≤ 0 (v_open ≤ 0.5) сбрасывает его
    # в ноль. Средние это прячут, поэтому считаю ПРОВАЛЫ.
    zero_hit = vo <= 0.5                       # кадр, обнуляющий пол
    climb = vo > sf * 1.05                     # кадр, в котором пол растёт
    runs, cur = [], 0
    for z in zero_hit:
        if z:
            runs.append(cur); cur = 0
        else:
            cur += 1
    runs.append(cur)
    runs = np.array(runs, dtype=float)
    print(f"\n  ХРАПОВИК: кадров-обнулителей (v_open ≤ 0.5) {zero_hit.mean():>5.1%} · "
          f"кадров роста {climb.mean():>5.1%}")
    print(f"    между обнулениями в среднем {runs.mean():.0f} кадров, медиана {np.median(runs):.0f} — "
          f"за них пол успевает подняться до ~{min(1.0, 0.027 * np.median(runs)):.2f}")
    print(f"\n  СВЯЗЫВАЕТ (итог совпал с этим звеном, ±{tol}):")
    print(f"    привычка+политика {b_habit.mean():>6.0%}  ·  кап поля {b_cap.mean():>6.0%}  ·  "
          f"храповик {b_pf.mean():>6.0%}  ·  ничьё {1 - (b_habit | b_cap | b_pf).mean():>6.0%}")
    print(f"  средние: привычка {habit.mean():+.3f} · кап {cap.mean():+.3f} · "
          f"храповик {pf.mean():+.3f} · итог {thr.mean():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
