"""stretch_succession_probe — на каком ЭТАЖЕ живёт «что будет дальше».

Рамка Игоря 07-28: «есть работа визуала строить что течёт, что видишь, ПЕРЕГОНЫ — это влияет на
предикт что будет дальше, не в метрах, мышление перегонами».

Этажей два, и оба построены:

    виды ──► МЕСТА (`_route_places`, узнаются резонансом) ──► `next_after` ──► `_route_expect`
    виды ──► ПЕРЕГОНЫ (`_stretch_views` ⊕ `_stretch_edges`) ──► НИКТО НЕ ЧИТАЕТ

Замер 07-28 сказал про нижний этаж жёстко: `_route_familiarity` = **0.000** за весь заезд, мест 1
на кольце и 4 в городе. А перегон, по замеру 07-26, узнаётся на 94-100% и почти ортогонален
соседям (вид — 79% и путается с соседом). Значит спрашивать надо, возможно, не тот этаж.

Проба меряет ОБА на одном прогоне:
  · сколько узлов родилось и сколько рёбер преемственности;
  · ПОПАДАНИЕ предсказания: argmax следующего против того, что реально пришло;
  · ⚠ и КОНТРОЛЬ, без которого попадание ничего не значит: «всегда самый частый» — если узлов два,
    argmax угадывает даром. Утверждение несёт только РАЗНИЦА с контролем.

⚠ Метрика наказывает ровно то, ради чего проба: если перегонов рождается 1-2, «мышление
перегонами» упрётся в то же, во что упёрлись места, — и это надо знать ДО стройки.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/stretch_succession_probe.py [кадров]
     SS_CITY=1 — город
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
SEED = int(os.environ.get("SS_SEED", 2))
CITY = os.environ.get("SS_CITY", "0") == "1"

from utils.determinism import pin  # noqa: E402

pin()


def _hit_rate(seq, edges):
    """Доля попаданий argmax-преемника ⊕ контроль «всегда самый частый узел»."""
    from collections import Counter
    hits = tries = 0
    for a, b in zip(seq, seq[1:]):
        succ = edges.get(a) or {}
        if not succ:
            continue
        tries += 1
        if max(succ, key=succ.get) == b:
            hits += 1
    freq = Counter(seq[1:])
    base = (freq.most_common(1)[0][1] / max(1, len(seq) - 1)) if freq else 0.0
    return hits, tries, (hits / tries if tries else 0.0), base


def main():
    import inspect

    from api.runtime import Runtime
    from process.drive_world import DriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = DriveWorld(w=256, h=144, lights=[], city=CITY, seed=SEED)
    steer = throttle = 0.0
    seq_stretch, seq_place = [], []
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
        st = getattr(rt, "_stretch_last", None)
        if st is not None and (not seq_stretch or seq_stretch[-1] != st):
            seq_stretch.append(st)
        pl = getattr(rt, "_route_prev_place", None)
        if pl is not None and (not seq_place or seq_place[-1] != pl):
            seq_place.append(pl)

    print(f"кадров {FRAMES} · {'ГОРОД' if CITY else 'кольцо'} · сид {SEED} · "
          f"кругов {world.lap + 1:.0f}\n")

    st_edges = getattr(rt, "_stretch_edges", None) or {}
    st_nodes = getattr(rt, "_stretch_views", None)
    st_n = len(st_nodes._durable_chunks) if st_nodes is not None else 0
    print(f"  ПЕРЕГОНЫ: узлов {st_n} · рёбер {sum(len(v) for v in st_edges.values())} · "
          f"пройдено переходов {max(0, len(seq_stretch) - 1)}")
    h, t, r, b = _hit_rate(seq_stretch, st_edges)
    print(f"    попадание «что дальше»: {h}/{t} = {r:.0%}   против контроля «самый частый» {b:.0%}"
          f"   → {'НЕСЁТ' if t >= 5 and r > b + 0.15 else 'не разрешается (мало данных или = контроль)'}")

    pl_places = getattr(rt, "_route_places", None)
    pl_n = len(pl_places.concepts()) if pl_places is not None else 0
    pl_edges = {}
    if pl_places is not None:
        for a in pl_places.concepts():
            nx = pl_places.next_after(a)
            if nx and nx[0]:
                pl_edges[a] = {nx[0]: 1.0}
    print(f"\n  МЕСТА: узлов {pl_n} · пройдено переходов {max(0, len(seq_place) - 1)} · "
          f"familiarity {float(getattr(rt, '_route_familiarity', 0.0)):.3f}")
    h2, t2, r2, b2 = _hit_rate(seq_place, pl_edges)
    print(f"    попадание «что дальше»: {h2}/{t2} = {r2:.0%}   против контроля {b2:.0%}"
          f"   → {'НЕСЁТ' if t2 >= 5 and r2 > b2 + 0.15 else 'не разрешается (мало данных или = контроль)'}")

    # ⚠ ГРАНИЦА ПЕРЕГОНА — не ХРАПОВИК ли она. Бар = median(spans) + 1.4826·MAD, то есть 84-й
    # перцентиль СОБСТВЕННЫХ прошлых длин, а сработавшая длина ложится в ту же выборку. Значит
    # каждый следующий перегон обязан быть ДЛИННЕЕ предыдущих, чтобы граница вообще случилась —
    # положительная обратная связь того же семейства, что зеркало на педали и интеграл вигора.
    spans = list(getattr(rt, "_stretch_spans", None) or [])
    if spans:
        med = float(np.median(spans))
        bar = med + 1.4826 * float(np.median(np.abs(np.asarray(spans) - med)))
        print(f"\n  ДЛИНЫ ПЕРЕГОНОВ (сколько мира сменилось внутри): "
              f"{' · '.join(f'{s:.2f}' for s in spans)}")
        print(f"    первая {spans[0]:.2f} → последняя {spans[-1]:.2f} · медиана {med:.2f} · "
              f"бар сейчас {bar:.2f}"
              f"   → {'РАСТУТ (храповик)' if len(spans) >= 3 and spans[-1] > spans[0] * 1.3 else 'держатся'}")
    print(f"\n  ⊙ места:      {' → '.join(str(s) for s in seq_place[:14])}"
          f"{' …' if len(seq_place) > 14 else ''}")
    print(f"  ⊙ перегонов пройдено: {len(seq_stretch)} (имена — конкатенации видов, не печатаю)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
