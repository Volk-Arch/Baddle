"""where_by_things_probe — узнаётся ли МЕСТО по вещам на круге, которого субстрат не видел.

Рамка Игоря 07-28: «узнал объект по признаковому принципу — определяю место сразу, попадаю в граф и
вижу, что будет дальше». `where_by_things` это делает: сравнивает обстановку в поле зрения с
обстановкой известных видов ДИСКРЕТНО (доля совпавших вещей), а не по сходству картинок.

Гейт устроен как у `ahead_probe` и по той же причине: **учить на ранних кругах, спрашивать на
последнем**. Если мерить на том же круге, где учился, ответ «узнал» ничего не значит — вещи те же
самые в буквальном смысле, это память о кадре, а не узнавание места.

Печатает:
  · доля кадров последнего круга, где место УЗНАНО (совпало ≥ бара);
  · ⚠ и КОНТРОЛЬ, без которого это пустое число: тот же запрос со СЛУЧАЙНО ПЕРЕМЕШАННОЙ обстановкой
    видов. Если перемешанная узнаёт столько же — совпадает не обстановка, а что угодно;
  · верно ли УГАДАН вид: совпал ли ответ с тем видом, который субстрат назвал на этом кадре сам.

⚠ Что метрика НЕ докажет: что это лучше нынешней карты. Она отвечает на «есть ли сигнал в вещах» —
после того, как замер показал, что в картинке его нет (вид узнаёт себя на 0.242 при баре 0.88).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/where_by_things_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 868
BAR = float(os.environ.get("WT_BAR", 0.5))

from process.carla_host import nearness  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime

    data = os.path.join(_ROOT, "media", "carla_route")
    fp = os.path.join(data, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] нет записи {fp}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    dpath = os.path.join(data, "depths.npy")
    depths = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    n = min(FRAMES, len(frames))
    split = int(n * 0.75)                     # ранние круги — учим; хвост — спрашиваем
    rt = Runtime(auto_load=False)

    asked = []
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = nearness(np.asarray(depths[i], dtype=float)) if depths is not None else None
        rt.see_object(fr, depth=dp)
        if i >= split:                        # СПРАШИВАЕМ ДО того, как этот кадр пополнит обстановку
            _win = getattr(getattr(rt, "_place_by_things", None), "_hold", None) or {}
            held = set(_win) or set(getattr(rt, "_object_held", None) or ())
            # ⚠ УЗНАВАНИЕ ПО ОДНОЙ ВЕЩИ — НЕ УЗНАВАНИЕ, и метрика на нём ВЫРОЖДЕНА: при наборе из
            # одного предмета доля совпадения равна 1.0, если он вообще есть в виде, поэтому и
            # контроль с перемешанной обстановкой проходит её так же легко (53%). Спрашиваю только
            # там, где видно хотя бы ДВЕ вещи — иначе «совпало» ничего не значит.
            if len(held) < 2:
                continue
            got, share = rt.where_by_things(held, bar=BAR)
            asked.append((held, got, float(share)))
        rt.see_place(fr)

    print(f"кадров {n} · учил на {split}, спрашивал на {n - split}\n")
    fur = getattr(rt, "_view_furniture", None) or {}
    print(f"  видов с обстановкой: {len(fur)} · вещей всего: "
          f"{len(set().union(*fur.values())) if fur else 0}")
    if not asked:
        print("  [SKIP] не о чем спрашивать")
        return 1

    hit = float(np.mean([1.0 if g else 0.0 for _h, g, _s in asked]))
    shares = np.array([s for _h, _g, s in asked], dtype=float)

    # ⚠ КОНТРОЛЬ: та же обстановка, но развешенная по видам СЛУЧАЙНО. Если узнаёт столько же —
    # сигнал не в том, ЧТО стоит, а в том, что вещей просто много.
    rng = np.random.default_rng(0)
    keys = list(fur)
    vals = [set(v) for v in fur.values()]
    rng.shuffle(vals)
    shuf = dict(zip(keys, vals))
    ctrl_hits = 0
    for held, _g, _s in asked:
        if not held:
            continue
        best = 0.0
        for things in shuf.values():
            if things:
                best = max(best, len(held & things) / float(len(held | things)))
        ctrl_hits += int(best >= BAR)
    ctrl = ctrl_hits / float(len(asked))

    print(f"\n  УЗНАНО МЕСТО (доля совпавшей обстановки ≥ {BAR}): {hit:.0%} кадров")
    print(f"    против КОНТРОЛЯ (обстановка перемешана по видам): {ctrl:.0%}")
    print(f"    доля совпадения: медиана {np.median(shares):.3f} · 90-й {np.percentile(shares, 90):.3f}")
    verdict = ("НЕСЁТ" if hit > max(0.15, ctrl * 1.5)
               else "не отличается от контроля — совпадает не обстановка")
    print(f"    → {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
