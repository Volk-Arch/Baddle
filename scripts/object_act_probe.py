"""object_act_probe — доходит ли объектная половина ДО РУЛЯ, и какая доля её работы уходит вхолостую.

Рамка Игоря (07-26): «есть объекты, они мало важны при езде — тебе скорее КАТЕГОРИЯ важна: строение
за дорогой вообще не важно. Но если идёшь пешком именно в это здание — другое. Здесь про то, что в
каждый момент считать важным».

Отсюда поправка к тому, чем мерили раньше: «узнал ли тот же предмет на другом круге» (кросс-круговая
ИДЕНТИЧНОСТЬ) — величина без потребителя у едущего субстрата. Валюта с потребителем одна: **трогает
ли предмет АКТ.** Тракт ровно один и он не гипотетический — `_consequence_outcome_bias`: держимый
предмет, чьё следствие резонирует с осью «стоп ↔ ехать», смещает исход active inference. Предмет без
следствия (своего или унаследованного резонансом от похожего) до руля не доходит НИКАК.

Меряется на настоящем заезде (media/carla_route, канал близости — не метры):

  1 · сколько личностей орган завёл за заезд, и сколько из них хоть раз сместили исход;
  2 · доля кадров, где предмет держится, но акт от него не меняется — это и есть работа вхолостую;
  3 · РАЗМЕР смещения, когда оно есть (у слова «стоп» своя семантическая величина, не константа);
  4 · то же ПОСЛЕ обучения одному следствию — сколько заезда следствие покрывает через резонанс
      («красный сигнал ≈ красный светофор» обобщается, поэтому одно обучение — не одна вещь).

⊘ Мерить дроссель напрямую здесь нельзя честно: газ правит и поле аффордансов, и вестибуляр, и
предвидение места — вклад объектной половины из общей суммы не вычленить. `_consequence_outcome_bias`
— это ЕЁ единственный провод в акт, поэтому меряется он.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_act_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата

DATA = os.path.join(_ROOT, "media", "carla_route")


def _q(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return "—"
    return f"{np.median(a):+.3f} [{np.percentile(a, 25):+.3f}…{np.percentile(a, 75):+.3f}]"


def drive(frames, depths, teach_at=None, word="тормозить"):
    """Один заезд. `teach_at` — кадр, на котором учителю сказали следствие про держимый предмет."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    held_frames = 0            # кадров, где объектная половина что-то держит
    touch_frames = 0           # …из них тех, где это сместило исход
    biases, movers, taught = [], set(), None
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        d = nearness(depths[i])
        rt.see_place(im)
        objs = (rt.see_object(im, d) or {}).get("objects") or []
        if teach_at is not None and i == teach_at and objs:
            taught = objs[0]["id"]
            rt.learn_object_consequence(taught, word)
        if not objs:
            continue
        held_frames += 1
        b = rt._consequence_outcome_bias()
        if b is None or abs(b) < 1e-9:
            continue
        touch_frames += 1
        biases.append(float(b))
        # ⚠ именно ТЕ предметы, у кого следствие есть — `_consequence_outcome_bias` усредняет по
        # держимым, и записывать в «дошедшие до руля» весь кадр значит приписать органу чужую работу
        # (первая версия так и делала: 8 из 9 вместо 3 из 9).
        movers.update(o["id"] for o in objs if rt.object_consequence(o["id"]))
    out = {"protos": len(getattr(rt, "_object_protos", {}) or {}), "held": held_frames,
           "touch": touch_frames, "biases": biases, "movers": movers, "taught": taught}
    if taught is not None:
        out["inherit"] = inheritance(rt, taught)
    return out


def inheritance(rt, taught):
    """Кто наследует следствие и по какому бару.

    `object_consequence` спрашивает «выделяется ли этот предмет среди НОСИТЕЛЕЙ следствия» — но при
    одном выученном носителе выделяться не среди чего, и бар падает на константу 0.45. Здесь печатается
    само распределение похожестей и то, что дал бы бар, считанный против ВСЕХ заведённых личностей
    («похож на выученное сильнее, чем предметы похожи друг на друга вообще») — без константы."""
    protos = getattr(rt, "_object_protos", {}) or {}
    if taught not in protos:
        return None
    tp = np.asarray(protos[taught], dtype=float)
    sims = {k: float(np.cos(np.asarray(v, dtype=float) - tp).mean())
            for k, v in protos.items() if k != taught}
    if not sims:
        return None
    v = np.array(list(sims.values()))
    own = float(v.mean() + v.std())        # «сильнее, чем похожи вообще» — своё распределение сцены
    return {"sims": v, "n_const": int((v >= 0.45).sum()), "n_own": int((v >= own).sum()),
            "own_bar": own, "total": len(v)}


def report(tag, r):
    held, touch = r["held"], r["touch"]
    print(f"\n=== {tag} ===")
    print(f"   личностей заведено ......... {r['protos']}")
    print(f"   кадров с держимым предметом  {held}")
    print(f"   …из них трогают акт ........ {touch} ({touch / max(1, held):.0%})")
    print(f"   личностей, дошедших до руля  {len(r['movers'])} из {r['protos']}")
    print(f"   размер смещения ............ {_q(r['biases'])}")
    return touch / max(1, held)


def main():
    fp, dp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy"))
    if not all(os.path.exists(f) for f in (fp, dp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    n = int(os.environ.get("ACT_N", len(frames)))
    frames, depths = frames[:n], depths[:n]
    print(f"{os.path.basename(DATA)} — {len(frames)} кадров")

    cold = drive(frames, depths)
    share_cold = report("КАК ЕСТЬ — никто ничему не учил", cold)

    warm = drive(frames, depths, teach_at=len(frames) // 4)
    share_warm = report(f"ПОСЛЕ одного обучения («тормозить» на кадре {len(frames) // 4})", warm)

    inh = warm.get("inherit")
    if inh:
        print("\n=== кто НАСЛЕДУЕТ следствие ===")
        print(f"   похожесть на выученный предмет: медиана {np.median(inh['sims']):.3f} "
              f"[{np.percentile(inh['sims'], 25):.3f}…{np.percentile(inh['sims'], 75):.3f}]")
        print(f"   бар как СЕЙЧАС (константа 0.45, потому что носитель один): "
              f"наследуют {inh['n_const']} из {inh['total']}")
        print(f"   бар против ВСЕХ предметов ({inh['own_bar']:.3f}, своё распределение): "
              f"наследуют {inh['n_own']} из {inh['total']}")

    print("\n=== вердикт ===")
    print(f"  без учителя объектная половина трогает акт в {share_cold:.0%} кадров, где она")
    print(f"  что-то держит; после ОДНОГО выученного следствия — в {share_warm:.0%}.")
    if share_cold == 0.0:
        print("  ⊙ Ноль — не поломка, а КОНСТРУКЦИЯ: единственный провод в акт требует следствия,")
        print("    а следствие берётся от учителя. Пока никто ничего не сказал, всё, что орган")
        print("    узнаёт на дороге, для руля не существует — что и есть «строение за дорогой")
        print("    вообще не важно», только числом.")
    if warm["movers"]:
        print(f"  ⊙ Одно обучение достаёт до {len(warm['movers'])} личностей — следствие идёт РЕЗОНАНСОМ,")
        print("    не таблицей: похожая вещь наследует «тормозить» без второго урока.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
