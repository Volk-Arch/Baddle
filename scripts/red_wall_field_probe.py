"""red_wall_field_probe — чувствует ли ГОНКА поля семантическую стену, или только рисует её.

Мерено на заезде: поле красит стоп-линию во всю ширину ряда (`state[rr, :] = 2`), сообщает
`block == "semantic"` на четверти подъездов к красному — и при этом отдаёт `v_open` ВЫШЕ, чем на
зелёном (0.565 против 0.304, и то же внутри одинаковых полос скорости). Педаль читает `v_open`, а
`block == "semantic"` не читает НИКТО: у него два потребителя, и оба спрашивают `== "geometry"`
ради реверса.

⚠ Первая версия строила поле ХОЛОДНЫМ на одном кадре и выдала `v_open = 0.000` при любом темпе —
артефакт постановки: у поля есть удерживаемая картина, которая копится от кадра к кадру, и живёт оно
с движителями и собственным сдвигом. Поэтому здесь ДВА поля кормятся ОДНИМ живым потоком, тик в тик,
с одинаковыми аргументами — отличается только то, подаётся ли учительская краска. Всё прочее
(геометрия, глубина, темп, удержанная картина) у них общее по построению.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/red_wall_field_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2200
SEED = int(os.environ.get("RW_SEED", 1))


def main():
    import inspect

    from api.runtime import Runtime
    from process.eye_field import EyeField
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=None, seed=SEED)
    f_paint, f_blind = EyeField(), EyeField()   # с краской · без краски
    rows = []
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        # ⚠⚠ ИСТИНУ СНИМАТЬ ДО ПРАВОГО ГЛАЗА. `render_right()` ПЕРЕЗАПИСЫВАЕТ `world.depth`, а два
        # своих поля ниже строятся именно из неё — без этой копии они получили бы карту ПРАВОГО
        # глаза, сдвинутую на целую базу, и разошлись бы с живым трактом молча.
        # ⊙ Субстрату глубина теперь ЗАРАБАТЫВАЕТСЯ (`depth=None` ⊕ пара), а сравнение двух полей
        # «с семантикой / без» ведётся на ОДНОЙ карте — вопрос пробы про семантику, не про глубину.
        depth_true = np.asarray(world.depth, dtype=float).copy()
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        # …и ТЕМИ ЖЕ аргументами, что взял живой тракт, кормим два своих поля — тик в тик,
        # чтобы у обоих накапливалась своя удержанная картина
        vs = getattr(rt, "_video_stream", None)
        # ⊗⊗ И ЗДЕСЬ БЫЛ ДЕФЕКТ, вскрытый снятием `_last_speed` (08-10): в `speed_frac` шла ЗАКОДИРОВАННАЯ
        # шкала [1.0..1.04], то есть поле строилось при «проектном темпе» ВСЕГДА, какой бы ни была
        # настоящая скорость. Величина, считанная в одних единицах, применялась в других.
        spd = float(getattr(vs, "_pace_abs", 0.0) or 0.0)
        args = dict(speed_frac=spd, nav=float(world.nav_hint()), law=world.depth_law(), dt_s=0.06)
        try:
            f_paint.build(depth_true, semantic=world.semantic, **args)
            f_blind.build(depth_true, semantic=None, **args)
        except Exception:
            continue
        rows.append((1.0 if str(world.light_color) == "red" else 0.0,
                     float(world.light_dist),
                     float(f_paint.v_open or 0.0), float(f_blind.v_open or 0.0),
                     float((np.asarray(f_paint.state) == 2).mean()),
                     float((np.asarray(f_blind.state) == 2).mean()),
                     1.0 if str(f_paint.block) == "semantic" else 0.0,
                     float(world.speed)))

    a = np.array(rows, dtype=float)
    red, dist, vo_p, vo_b, occ_p, occ_b, sem_blk, spd = (a[:, i] for i in range(8))
    near = dist <= 2.5
    R, G = near & (red > 0.5), near & (red < 0.5)
    if R.sum() < 20 or G.sum() < 20:
        print(f"подъездов мало (красных {int(R.sum())}, зелёных {int(G.sum())})")
        return 1
    print(f"кадров {len(a)} · подъезды: красных {int(R.sum())} · зелёных {int(G.sum())}\n")
    print(f"{'':<26}{'у КРАСНОГО':>13}{'у зелёного':>13}")
    for name, v in (("state==2 С краской", occ_p), ("state==2 БЕЗ краски", occ_b),
                    ("v_open С краской", vo_p), ("v_open БЕЗ краски", vo_b),
                    ("block == semantic", sem_blk), ("скорость", spd)):
        print(f"{name:<26}{v[R].mean():>13.3f}{v[G].mean():>13.3f}")
    d = vo_p[R] - vo_b[R]
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    print(f"\n  ЧТО ДАЁТ КРАСКА у красного: v_open {vo_p[R].mean():.3f} против {vo_b[R].mean():.3f} "
          f"без неё · разница {d.mean():+.3f} ± {2 * se:.3f}")
    print(f"  {'СТЕНА НЕ ЧУВСТВУЕТСЯ ГОНКОЙ' if abs(d.mean()) <= 2 * se else 'стена гонкой ощущается'}"
          f" — краска меняет state на {occ_p[R].mean() - occ_b[R].mean():+.3f} доли клеток")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
