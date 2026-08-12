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
    from core.vision_concepts import VisionConcepts
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    # ⊙ НАСКОЛЬКО промахивается узнавание МЕСТА: «чуть-чуть не дотянуло до бара» и «мимо» — разные
    # болезни. Перехватываю только вызовы маршрутного органа (у остальных свои).
    rec_log = []
    _orig_rec = VisionConcepts.recognize

    def _rec(self, feature, expect=None, mu=0.0):
        out = _orig_rec(self, feature, expect=expect, mu=mu)
        if self is getattr(rt, "_route_places", None):
            rec_log.append((float(out[1] or 0.0), expect is not None, float(mu)))
        return out
    VisionConcepts.recognize = _rec
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=[], city=CITY, seed=SEED)
    steer = throttle = 0.0
    seq_stretch, seq_place = [], []
    curve, curve_lap = [], -1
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
        st = getattr(rt, "_stretch_last", None)
        if st is not None and (not seq_stretch or seq_stretch[-1] != st):
            seq_stretch.append(st)
        pl = getattr(rt, "_route_prev_place", None)
        if pl is not None and (not seq_place or seq_place[-1] != pl):
            seq_place.append(pl)
        # КРИВАЯ ПО КРУГАМ — Igor 07-28: «маршрут запоминается далеко не с первого раза». Значит
        # судить надо не «узнал ли за 7 кругов», а РАСТЁТ ли число узлов ЛИНЕЙНО (штамповка без
        # конца) или выходит на ПЛАТО (карта сложилась), и подтягивается ли familiarity следом.
        _lap = int(world.lap)
        if _lap != curve_lap:
            curve_lap = _lap
            _stn = getattr(rt, "_stretch_views", None)
            curve.append((_lap,
                          len(getattr(rt, "_route_places", None).concepts())
                          if getattr(rt, "_route_places", None) is not None else 0,
                          len(_stn._durable_chunks) if _stn is not None else 0,
                          float(getattr(rt, "_route_familiarity", 0.0) or 0.0)))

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

    # ⚠ ГРАНИЦА ПЕРЕГОНА — ХРАПОВИК, и он в дереве СОЗНАТЕЛЬНО. Бар = median(spans) + 1.4826·MAD по
    # собственным прошлым длинам, а сработавшая длина ложится в ту же выборку ⇒ каждый следующий
    # перегон обязан быть длиннее. Дрейф печатается, чтобы его не забыли.
    # ⊗ Лечение «граница = СОБЫТИЕ» построено и ОТКАЧЕНО 07-28: в песочнице выглядело победой
    # (узлов 3-4 → 10-16), а `ahead_probe` на записи CARLA упал с PASS (100% против 16%) в FAIL —
    # перегон 55 looks стал 32, и ни один не пережил повторный проезд. Карту нельзя судить по
    # песочнице: там дробление читается как улучшение, потому что различать всё равно нечем.
    spans = list(getattr(rt, "_stretch_spans", None) or [])
    if spans:
        med = float(np.median(spans))
        print(f"\n  ДЛИНЫ ПЕРЕГОНОВ: {' · '.join(f'{s:.2f}' for s in spans)}")
        print(f"    первая {spans[0]:.2f} → последняя {spans[-1]:.2f} · медиана {med:.2f}"
              f"   → {'РАСТУТ (храповик)' if len(spans) >= 3 and spans[-1] > spans[0] * 1.3 else 'держатся'}")

    # ⊙⊙ КРИВАЯ ПО КРУГАМ — Igor 07-28: «маршрут запоминается далеко не с первого раза, надо
    # поездить немало». Значит вопрос не «узнал ли за 7 кругов», а: число узлов растёт ЛИНЕЙНО
    # (штамповка без конца — узнавания не будет никогда) или выходит на ПЛАТО (карта складывается,
    # просто медленно)? Это единственный способ отличить «медленно» от «никогда».
    print("\n  КРИВАЯ ПО КРУГАМ:")
    print(f"{'круг':>6}{'мест':>7}{'перегонов':>11}{'familiarity':>13}")
    for L, npl, nst, fam in curve:
        print(f"{L:>6}{npl:>7}{nst:>11}{fam:>13.3f}")
    if len(curve) >= 4:
        half = len(curve) // 2
        d1, d2 = curve[half][1] - curve[0][1], curve[-1][1] - curve[half][1]
        print(f"    мест за первую половину +{d1} · за вторую +{d2}"
              f"   → {'ПЛАТО (складывается)' if d2 < d1 * 0.6 else 'ЛИНЕЙНО (штампует)'}")

    # ⊙ И ЧЕМ именно промахивается узнавание: «чуть-чуть не дотянул до бара» лечится баром,
    # «мимо» — значит признак места не тот, и бар тут ни при чём.
    if rec_log:
        sc = np.array([r[0] for r in rec_log])
        bar = float(getattr(rt, "_ROUTE_SAME_BAR", 0.88))
        near = float(((sc >= bar - 0.05) & (sc < bar)).mean())
        with_exp = [r for r in rec_log if r[1]]
        print(f"\n  УЗНАВАНИЕ МЕСТА: score медиана {np.median(sc):.3f} · "
              f"90-й {np.percentile(sc, 90):.3f} · бар {bar:.2f} · "
              f"выше бара {float((sc >= bar).mean()):.0%}")
        print(f"    «чуть-чуть не дотянул» (0.05 под баром): {near:.0%}"
              f"   → {'бар чуть высок' if near > 0.15 else 'промах НЕ у бара — признак не тот'}")
        print(f"    с ожиданием спрошено {len(with_exp)}/{len(rec_log)} · средний вес гипотезы "
              f"{float(np.mean([r[2] for r in with_exp])) if with_exp else 0.0:.3f}")

    print(f"\n  ⊙ места: {' → '.join(str(s) for s in seq_place[:14])}"
          f"{' …' if len(seq_place) > 14 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
