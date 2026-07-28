"""route_by_things_probe — предсказывает ли маршрут, проложенный по МЕСТАМ-ПО-ВЕЩАМ.

Место теперь — чанк скользящего окна объектов (Igor 07-28: «место по вещам это не координаты, а
относительный адрес относительно других объектов; при езде chunk постепенно меняется — часть уходит,
часть новая»). На одном проходе записи оно узнаёт себя (5 чанков из 13 крепнут повторами), тогда как
старый этаж мест — «сторона поворота ⊕ резкость ⊕ два числа» — даёт 0% узнаваний за 23 круга.

Но узнавать себя и ПРЕДСКАЗЫВАТЬ — разные вещи, и одного прохода мало: `familiarity` вышла 0.000
просто потому, что повторных проездов почти не было. Поэтому гейт устроен как у `ahead_probe`:
**ранние круги учат, последний спрашивает** — иначе «узнал» значит «помню кадр, который только что
положил».

Печатает:
  · сколько мест родилось и сколько узнаётся повторно;
  · ПОПАДАНИЕ «что дальше» на последнем круге — argmax преемника против того, что реально пришло;
  · ⚠ КОНТРОЛЬ, без которого попадание пусто: СЛУЧАЙНОЕ место из известных. Маршрут, пройденный в
    одну сторону, вознаграждает любую догадку вперёд, и половина утренних «90%» была ровно этим —
    у каждого узла был единственный преемник, и argmax называл его даром;
  · сколько узлов имеют БОЛЕЕ ОДНОГО преемника — если ни одного, предсказание тривиально по
    построению, и никакой процент не считается.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/route_by_things_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_route"))

from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime

    fp = os.path.join(DATA, "frames.npy")
    pp = os.path.join(DATA, "poses.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        print(f"  [SKIP] нет записи с позами в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    poses = np.load(pp)
    dpath = os.path.join(DATA, "depths.npy")
    depths = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    n = min(len(frames), len(lap))
    print(f"кадров {n} · кругов {len(laps)} {laps}\n")
    if len(laps) < 2:
        print("  [SKIP] запись в ОДИН круг — предсказанию негде сбыться, гейт не применим")
        return 1

    from collections import defaultdict
    rt = Runtime(auto_load=False)
    walk = []                                  # (круг, место) по мере смены
    obj_laps = defaultdict(set)                # предмет → на каких кругах виден
    place_laps = defaultdict(set)              # место → на каких кругах активно
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = np.asarray(depths[i], dtype=float) if depths is not None else None
        rt.see_object(fr, depth=dp)
        rt.see_place(fr)
        for o in (getattr(rt, "_object_held", None) or ()):
            obj_laps[o].add(int(lap[i]))
        cur = getattr(rt, "_place_things_last", None)
        if cur is not None:
            place_laps[cur].add(int(lap[i]))
        if cur is not None and (not walk or walk[-1][1] != cur):
            walk.append((int(lap[i]), cur))

    pbt = getattr(rt, "_place_by_things", None)
    dur = getattr(pbt, "_durable_chunks", None) or {}
    wts = [float(v[1]) for v in dur.values()]
    deep = sum(1 for w in wts if w > 1.0)
    edges = getattr(rt, "_place_things_edges", None) or {}
    multi = sum(1 for v in edges.values() if len(v) > 1)
    print(f"  МЕСТ (чанков окна вещей): {len(dur)} · узнаны повторно {deep}")
    print(f"  граф: узлов с переходами {len(edges)} · рёбер {sum(len(v) for v in edges.values())}"
          f" · с НЕСКОЛЬКИМИ преемниками {multi}")
    if not multi:
        print("  ⚠ у каждого узла ОДИН преемник — предсказание тривиально, процент не считается")

    # ── попадание на ПОСЛЕДНЕМ круге, с графом, выученным до него ──
    last = laps[-1]
    early = [(l, p) for l, p in walk if l < last]
    tail = [(l, p) for l, p in walk if l == last]
    learned: dict = {}
    for (_, a), (_, b) in zip(early, early[1:]):
        learned.setdefault(a, {})[b] = learned.setdefault(a, {}).get(b, 0.0) + 1.0
    keys = list(dur) or [None]
    rng = np.random.default_rng(0)
    hit = tot = 0
    rnd = 0.0
    for (_, a), (_, b) in zip(tail, tail[1:]):
        succ = learned.get(a) or {}
        if not succ:
            continue
        tot += 1
        hit += int(max(succ, key=succ.get) == b)
        rnd += float(np.mean([rng.choice(keys) == b for _ in range(200)]))
    print(f"\n  ПОСЛЕДНИЙ КРУГ: переходов с выученным преемником {tot} из {max(0, len(tail) - 1)}")
    if tot:
        print(f"    попадание «что дальше»: {hit}/{tot} = {hit / tot:.0%}"
              f"   против СЛУЧАЙНОГО места {rnd / tot:.0%}")
        print(f"    → {'НЕСЁТ' if hit / tot > max(0.3, 3 * rnd / tot) else 'не отличается от случайного'}")
    else:
        print("    [SKIP] на последнем круге не встретилось ни одного выученного места")

    # ⊙⊙⊙ ПЕРЕЖИВАЕТ ЛИ УЗНАВАНИЕ КРУГ — вопрос, который решает всё. Место собрано из oid; если сами
    # ПРЕДМЕТЫ не узнаются на следующем проезде, окно будет другим, и место родится новым, сколько
    # его ни строй. «Узнан повторно» ВНУТРИ круга (подряд идущие похожие окна) и «узнан ЧЕРЕЗ круг» —
    # разные утверждения, и первое ничего не обещает про второе.
    # ⊙⊙⊙ А ПОВТОРЯЕТСЯ ЛИ САМ ПОРЯДОК — вопрос, который решает, чей это провал. Узнавание места и
    # предсказуемость маршрута — РАЗНЫЕ способности: оба грубых гейта подняли узнавание (60% через
    # круг) и не сдвинули предсказание (0 из 6). Если один и тот же переход почти не встречается на
    # РАЗНЫХ кругах, предсказывать нечего в самих данных — это свойство ЗАПИСИ, а не носителя.
    from collections import Counter as _C
    tr_laps: dict = {}
    for (la, a), (_lb, b) in zip(walk, walk[1:]):
        tr_laps.setdefault((a, b), set()).add(la)
    rep = sum(1 for v in tr_laps.values() if len(v) > 1)
    print(f"\n  ⊙ ПОВТОРЯЕТСЯ ЛИ ПОРЯДОК: переходов всего {len(tr_laps)} · "
          f"встречены более чем на ОДНОМ круге {rep} ({rep / max(1, len(tr_laps)):.0%})")
    per_lap = _C(l for l, _p in walk)
    print(f"      мест пройдено по кругам: {dict(sorted(per_lap.items()))}")
    print(f"      → {'ПОРЯДОК ПОВТОРЯЕТСЯ — предсказывать есть что' if rep >= 3 else 'ПОРЯДОК НЕ ПОВТОРЯЕТСЯ — предсказание невозможно В ДАННЫХ, носитель ни при чём'}")

    o_multi = sum(1 for v in obj_laps.values() if len(v) > 1)
    p_multi = sum(1 for v in place_laps.values() if len(v) > 1)
    print(f"\n  ⊙ ПЕРЕНОС ЧЕРЕЗ КРУГ:")
    print(f"      предметов, виденных более чем на ОДНОМ круге: {o_multi} из {len(obj_laps)}"
          f"   ({o_multi / max(1, len(obj_laps)):.0%})")
    print(f"      мест, активных более чем на ОДНОМ круге:      {p_multi} из {len(place_laps)}"
          f"   ({p_multi / max(1, len(place_laps)):.0%})")
    print(f"      → {'узнавание ПЕРЕЖИВАЕТ круг' if o_multi >= max(3, 0.2 * len(obj_laps)) else 'узнавание НЕ переживает круг — корень ниже, в объектах'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
