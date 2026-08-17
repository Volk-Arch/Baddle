"""field_corner_probe — давится ли поле именно на УГЛАХ, и хватает ли ему окна.

Городской клинч (школа 07-27): газ схлопывается до 1-8%, скорость залипает на 0.551, круг 36 с
вместо 22. Реверс тут ни при чём — он входит только при |speed| < 0.12, а машина ехала. Значит
педаль держит сам кап поля: `cap = 2·v_open − 1`.

Гипотеза Игоря: поле строится коробкой ВПЕРЁД (NZ×NX = 32×64 клеток на Z_MAX=8.0 мировых u и
X_MAX=±3.2 полуширины). У поворота на 90° продолжение дороги уходит вбок почти сразу — за боковую
границу окна, — а вперёд стоит внешняя стена угла. Тогда спуску некуда течь, и v_open падает не
потому, что ехать нельзя, а потому что ПРОДОЛЖЕНИЕ НЕ ПОМЕЩАЕТСЯ В ОКНО.

Проба меряет профиль: v_open · доля тумана/занятого · блок · газ — против |кривизны| впереди.
Сравниваются ДВА мира с одинаковым сидом: `city=True` (резкие 90°) и обычное кольцо. Если гипотеза
верна, у города v_open проваливается там, где кривизна велика, а на кольце — нет.

⚠ Что метрика наказывает: если v_open одинаково низок и на прямых, дело не в углах, а в чём-то
общем для города (плотность масс, семантика) — и это другой ответ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_corner_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("FC_FRAMES", 900))
SEED = int(os.environ.get("FC_SEED", 2))


def run(city: bool):
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=city, seed=SEED)
    rows, steer, throttle = [], 0.0, 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        if fld is None or getattr(fld, "state", None) is None:
            continue
        st = np.asarray(fld.state)
        # ⊙ Кривизна ВПЕРЕДИ — тем же органом, что её объявляет миру (`nav_hint`). Прежде здесь
        # стоял `curvature_at(s + 2.0)`, то есть «2 аркадных единицы вперёд» — в метрическом мире
        # это два МЕТРА, и вопрос молча стал бы другим. Псевдоним не заводится: спрашиваем то, что
        # мир и отвечает.
        # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО `getattr(fld, "v_open", 1.0) or 1.0`, И ПРИБОР ПЕЧАТАЛ НОЛЬ КАК ЕДИНИЦУ.
        # `0.0 or 1.0` есть 1.0 — то есть ровно в том случае, ради которого прибор и заводился
        # («поле схлопнулось»), он показывал ЗДОРОВЬЕ. Мерено 08-17: v_open был 0.000 во всех
        # кадрах, а проба выводила «1.000 и на прямых, и на углах». Величина берётся ЯВНО: у поля
        # она объявлена в конструкторе и всегда есть, а умолчание неотличимо от поломки органа.
        rows.append((abs(float(world.nav_hint())),
                     float(fld.v_open),
                     float((st == 0).mean()), float((st == 2).mean()),
                     throttle, float(world.speed),
                     1.0 if str(getattr(fld, "block", "none")) != "none" else 0.0))
    return np.array(rows, dtype=float)


def report(label, a):
    if not len(a):
        print(f"{label}: пусто")
        return
    curv, vopen, fog, occ, thr, spd, blk = (a[:, i] for i in range(7))
    hi = curv >= np.percentile(curv, 75)          # четверть кадров с самой сильной кривизной
    lo = curv <= np.percentile(curv, 25)          # …и самой слабой
    print(f"\n=== {label} · кадров {len(a)} ===")
    print(f"  v_open:  на ПРЯМЫХ {vopen[lo].mean():.3f}   на УГЛАХ {vopen[hi].mean():.3f}"
          f"   разница {vopen[hi].mean() - vopen[lo].mean():+.3f}")
    print(f"  туман:   прямые {fog[lo].mean():.0%}  углы {fog[hi].mean():.0%}"
          f"    ·  занято: прямые {occ[lo].mean():.0%}  углы {occ[hi].mean():.0%}")
    print(f"  газ:     прямые {thr[lo].mean():+.3f}  углы {thr[hi].mean():+.3f}"
          f"    ·  блок стоит {blk.mean():.0%} кадров")
    print(f"  скорость {spd.mean():.3f} · v_open общий {vopen.mean():.3f} "
          f"(кап педали = 2·v_open−1 = {2 * vopen.mean() - 1:+.3f})")


def main():
    for label, city in (("кольцо", False), ("ГОРОД (90°)", True)):
        report(label, run(city))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
