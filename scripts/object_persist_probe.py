"""object_persist_probe — «что это» и «что с этим делать» переживают перезапуск.

Карта мест выживает с 07-23, чанки с 07-24, а объектная половина сбрасывалась КАЖДЫЙ запуск: субстрату
можно было весь вечер говорить «красное → тормозить», и наутро он не знал, что такое красное. А так как
важность здесь ВЫУЧИВАЕТСЯ (следствие — единственный провод объектной половины в акт), сброс этой
таблицы был сбросом всего, что мир успел назвать важным.

Три вопроса, и третий — настоящий:

  1 · пережили ли перезагрузку сами личности, имя и следствие (таблицы);
  2 · УЗНАЁТСЯ ли та же вещь после загрузки, а не заводится заново — адрес должен быть сравним с тем,
      что глаз считает дальше;
  3 · и обязан ли ФОН ехать вместе с ними. С 07-26 адрес — это ОСТАТОК против бегущего среднего
      («вещь — то, что выделяется»), поэтому третья ветка грузит всё то же самое, но фон обнуляет:
      если узнавание там рушится, значит фон — часть адреса, а не оптимизация.

Needs media/carla_route (frames + depths). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_persist_probe.py
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import nearness  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")
N = int(os.environ.get("PERSIST_N", 300))


def _drive(rt, frames, depths, lo, hi):
    """Прогнать участок через продакшеновский путь и вернуть, сколько личностей УЗНАНО, а сколько заведено."""
    known = fresh = 0
    for i in range(lo, hi):
        im = np.asarray(frames[i], dtype=float)
        rt.see_place(im)
        for o in (rt.see_object(im, nearness(depths[i])) or {}).get("objects") or []:
            if o.get("known"):
                known += 1
            else:
                fresh += 1
    return known, fresh


def main():
    fp, dp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy"))
    if not all(os.path.exists(f) for f in (fp, dp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    half = min(N, len(frames)) // 2

    rt = Runtime(auto_load=False)
    _drive(rt, frames, depths, 0, half)
    protos = getattr(rt, "_object_protos", {}) or {}
    if len(protos) < 3:
        print(f"  INCONCLUSIVE — заведено {len(protos)} личностей, нечего проверять")
        return 1
    taught = max(protos, key=lambda k: rt._object_weight.get(k, 0.0))
    rt._object_named[taught] = "столб"
    rt.learn_object_consequence(taught, "объехать")
    print(f"проехал {half} кадров → {len(protos)} личностей; научил «{taught}» = столб / объехать")

    bundle = os.path.join(tempfile.mkdtemp(prefix="objorgan_"), "soul.json")
    rt.save(bundle)

    print("\n=== 1 · таблицы после загрузки в ЧИСТЫЙ рантайм ===")
    rt2 = Runtime(auto_load=False)
    print(f"   до загрузки личностей: {len(getattr(rt2, '_object_protos', {}) or {})}")
    rt2.load(bundle)
    p2 = getattr(rt2, "_object_protos", {}) or {}
    nm = (getattr(rt2, "_object_named", {}) or {}).get(taught)
    cs = sorted((getattr(rt2, "_object_cons", {}) or {}).get(taught, []))
    got_cons = rt2.object_consequence(taught)
    print(f"   личностей {len(p2)} · имя «{nm}» · следствие {cs} · читается как «{got_cons}»")
    ok1 = len(p2) == len(protos) and nm == "столб" and cs == ["объехать"]
    print(f"   {'PASS' if ok1 else 'FAIL'} — выученное про предмет пережило перезапуск")

    print("\n=== 2 · та же вещь УЗНАЁТСЯ дальше по дороге, а не заводится заново ===")
    k_load, f_load = _drive(rt2, frames, depths, half, min(N, len(frames)))
    rt3 = Runtime(auto_load=False)                       # контроль: без загрузки — всё чужое
    k_cold, f_cold = _drive(rt3, frames, depths, half, min(N, len(frames)))
    print(f"   после загрузки: узнано {k_load}, заведено новых {f_load}")
    print(f"   без загрузки  : узнано {k_cold}, заведено новых {f_cold}")
    share_load = k_load / max(1, k_load + f_load)
    share_cold = k_cold / max(1, k_cold + f_cold)
    ok2 = share_load > share_cold
    print(f"   доля узнанного {share_load:.0%} против {share_cold:.0%} — "
          f"{'PASS' if ok2 else 'FAIL'}")

    print("\n=== 3 · обязан ли ФОН ехать вместе с адресами ===")
    # ⚠ Мерить это на всём остатке заезда бессмысленно: бегущее среднее сходится за десятки встреч,
    # а их тут сотни — разница утонет (первый замер дал 2 новых против 3 и чуть не был прочитан как
    # «фон часть адреса»). Эффект, если он есть, живёт в ОКНЕ сразу после загрузки, пока фон холодный.
    W = 20
    rt4 = Runtime(auto_load=False)
    rt4.load(bundle)
    rt4._object_facet_weather = None                     # всё то же, но фон начинается с нуля
    k_nw, f_nw = _drive(rt4, frames, depths, half, half + W)
    rt5 = Runtime(auto_load=False)
    rt5.load(bundle)
    k_w, f_w = _drive(rt5, frames, depths, half, half + W)
    print(f"   первые {W} кадров, фон СОХРАНЁН: узнано {k_w}, заведено новых {f_w}")
    print(f"   первые {W} кадров, фон обнулён : узнано {k_nw}, заведено новых {f_nw}")
    ok3 = f_w <= f_nw
    print(f"   {'PASS' if ok3 else 'FAIL'} — с сохранённым фоном лишних личностей не больше")
    if f_nw - f_w >= 2:
        print("   ⊙ фон — ЧАСТЬ адреса: тот же протип против другого среднего читается как другой адрес")
    else:
        print("   ⊘ разница в пределах пары личностей — на этом заезде фон сходится быстрее, чем")
        print("     успевает навредить. Везти его всё равно правильно (он В определении адреса),")
        print("     но как ЦЕНА это здесь не мерено: нужен короткий заезд сразу после загрузки.")

    print("\n=== вердикт ===")
    print(f"  таблицы {'✓' if ok1 else '✗'} · узнавание после загрузки {'✓' if ok2 else '✗'} · "
          f"фон не хуже {'✓' if ok3 else '✗'}")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
