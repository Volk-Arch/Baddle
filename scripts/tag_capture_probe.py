"""tag_capture_probe — держится ли то, что было живо РЯДОМ с сильным событием, а не только оно само.

Behavioral tagging (Frey & Morris 1997 → Moncada 2015): слабый след сам по себе даёт только короткую
память, но становится долговременным, если рядом ВО ВРЕМЕНИ случилось сильное событие — слабый ставит
«тег», сильное производит пластичность, тег её захватывает. Симметрично: сильное может быть и ДО, и
ПОСЛЕ. По-человечески это «ехал, ничего не запоминалось, потом чуть не влетел — и помнишь всю минуту до».

У субстрата сильное событие уже есть и не выдумано: `_err = |ждал − вышло|` по СОБСТВЕННОМУ моторному
акту, тот самый сигнал, что заземляет слово о предмете (`_ground_consequence`). Вопрос распадается надвое,
и половины разной судьбы:

  ВПЕРЁД — после сильного момента кодируется больше? Частично должно: `_frame_memorable` («из ряда вон»)
    гейтит, ляжет ли эпизод вообще. Это НЕ захват, это обычный порог кодирования.
  НАЗАД — то, что легло ДО, получает хоть что-то? По коду — ничего: ни одна строка не пишет удержание
    задним числом.

⊙⊙⊙ НО ПЕРВОЕ, ЧТО МЕРЯЕТ ПРОБА, ОТМЕНЯЕТ ПОСТАНОВКУ ВОПРОСА. Захват предполагает СЛАБЫЙ след: он
существует, сам по себе угас бы, и его спасает сильное рядом. У субстрата таких следов НЕТ — кодирование
всё-или-ничего: на 200 кадрах честного заезда `_lay_episodes` зовут 200 раз и кладёт он 9 (127 раз места
нет вовсе, 64 раза закрыт гейт «из ряда вон»); остальное не «слабо записано», а НЕ ЗАПИСАНО. Поэтому
проба сперва печатает бюджет укладки, и только потом окна — иначе окна меряли бы пустоту.

⚠ И разрывов АКТА на записи не бывает вовсе (мерено: 0). Мир не отвечает на руль, поэтому «ждал X, вышло
Y» не расходится — тракт `_ground_consequence` живой только на живом заезде. Сильным событием здесь
берётся собственный вердикт субстрата «из ряда вон», а не выдуманный порог.

Needs media/carla_drive_route (честный заезд рулём). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/tag_capture_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import nearness  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_drive_route")
N = int(os.environ.get("TAG_N", 400))
W = int(os.environ.get("TAG_W", 8))          # окно «рядом», в кадрах (≈1.5 с на 5.5 Гц)


def _episodes(rt):
    """Снимок эпизодов памяти: (индекс снапшота → вес). Эпизод = место⊗предмет, source='episode'."""
    out = {}
    try:
        for k, snap in enumerate(rt.substrate.phase_memory._snapshots):
            if (snap.context or {}).get("source") == "episode":
                out[k] = float(snap.weight)
    except Exception:
        pass
    return out


def main():
    fp, dp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy"))
    if not all(os.path.exists(f) for f in (fp, dp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    n = min(N, len(frames))

    rt = Runtime(auto_load=False)
    breaks, laid, budget = [], {}, {"нет места": 0, "не «из ряда вон»": 0, "легло": 0}
    orig_gc, orig_le = rt._ground_consequence, rt._lay_episodes

    def _spy_break(excess):                  # разрыв АКТА — на записи не случается, но пусть будет видно
        breaks.append((_spy_break.i, float(excess)))
        return orig_gc(excess)
    _spy_break.i = 0
    rt._ground_consequence = _spy_break

    def _spy_lay(place, attended):           # БЮДЖЕТ УКЛАДКИ: сколько раз спросили и что помешало
        view = (place or {}).get("view")
        bc = getattr(rt, "_scene_views", None)
        if not view or bc is None or view not in bc._durable_chunks:
            budget["нет места"] += 1
        elif not getattr(rt, "_frame_memorable", True):
            budget["не «из ряда вон»"] += 1
        else:
            budget["легло"] += 1
        return orig_le(place, attended)
    rt._lay_episodes = _spy_lay

    prev, strong = 0, []
    for i in range(n):
        _spy_break.i = i
        rt.feed_video_frame(np.asarray(frames[i], dtype=float), depth=nearness(depths[i]))
        if getattr(rt, "_frame_memorable", False):
            strong.append(i)                 # собственный вердикт субстрата «из ряда вон»
        now = len(_episodes(rt))
        laid[i] = now - prev
        prev = now

    eps = _episodes(rt)
    total = sum(budget.values())
    print(f"{os.path.basename(DATA)} — {n} кадров · разрывов АКТА {len(breaks)} · эпизодов легло {sum(laid.values())}")
    print("\n=== 0 · БЮДЖЕТ УКЛАДКИ: есть ли вообще СЛАБЫЕ следы, которые можно захватить ===")
    for k, v in budget.items():
        print(f"   {k:20} {v:4}  ({v / max(1, total):.0%})")
    print("   ⊙ Незаписанное — это НЕ слабый след: захватывать нечего, кодирование всё-или-ничего.")
    if not breaks:
        print("   ⚠ Разрывов акта ноль — на ЗАПИСИ мир не отвечает на руль, «ждал X, вышло Y» не")
        print("     расходится. Сильным событием дальше берётся собственное «из ряда вон».")
    if len(strong) < 4:
        print("\n  INCONCLUSIVE — сильных моментов меньше четырёх, окна мерить не на чем")
        return 1

    bidx = sorted(set(strong))
    near = set()
    for t in bidx:
        near.update(range(max(0, t - W), min(n, t + W + 1)))
    before = {i for t in bidx for i in range(max(0, t - W), t)}
    after = {i for t in bidx for i in range(t + 1, min(n, t + W + 1))}
    far = [i for i in range(n) if i not in near]

    def rate(idxs):
        idxs = [i for i in idxs if i in laid]
        return (float(np.mean([laid[i] for i in idxs])), len(idxs)) if idxs else (0.0, 0)

    r_b, n_b = rate(before)
    r_a, n_a = rate(after)
    r_f, n_f = rate(far)
    print(f"=== сколько эпизодов ложится на кадр (окно {W}) ===")
    print(f"   ДО разрыва   : {r_b:.3f}  (кадров {n_b})")
    print(f"   ПОСЛЕ разрыва: {r_a:.3f}  (кадров {n_a})")
    print(f"   вдали        : {r_f:.3f}  (кадров {n_f})")
    print(f"   вперёд: {'больше' if r_a > r_f * 1.2 else 'не больше'} · "
          f"назад: {'больше' if r_b > r_f * 1.2 else 'НЕ БОЛЬШЕ'} вдали")

    print("\n=== и с каким ВЕСОМ эти эпизоды дожили до конца заезда ===")
    # вес снапшота — то, чем память решает, что переживёт ночь; читаем по порядку укладки
    order = sorted(eps)
    marks = {}
    k = 0
    for i in range(n):
        for _ in range(max(0, laid.get(i, 0))):
            if k < len(order):
                marks[order[k]] = i
                k += 1
    wb = [eps[s] for s, i in marks.items() if i in before]
    wa = [eps[s] for s, i in marks.items() if i in after]
    wf = [eps[s] for s, i in marks.items() if i not in near]
    q = lambda a: f"{np.median(a):.3f} (n={len(a)})" if a else "—"
    print(f"   ДО разрыва   : {q(wb)}")
    print(f"   ПОСЛЕ разрыва: {q(wa)}")
    print(f"   вдали        : {q(wf)}")

    print("\n=== вердикт ===")
    weights = sorted(eps.values())
    if weights:
        once = sum(1 for w in weights if w <= 1.0)
        print(f"  вес эпизодов: от {weights[0]:.3f} до {weights[-1]:.3f}, "
              f"медиана {np.median(weights):.3f}; ровно один раз пережито у {once} из {len(weights)}")
        print("  ⊙⊙ Градация ЕСТЬ, но она про ПОВТОР: вес поднимает слияние, когда та же пара")
        print("     место⊗предмет встретилась снова. А градации «насколько сильно записалось с")
        print("     первого раза» нет вовсе — след либо лёг единицей, либо не лёг. Значит захвату")
        print("     нечего спасать: под порогом НЕТ следа, который сам по себе угас бы. Сперва такой")
        print("     след должен появиться, а это правка ГЕЙТА «смотришь ≠ запоминаешь», не механизм")
        print("     рядом с ним.")
    print("  ⚠ Окна выше ЦИКЛИЧНЫ и ничего не доказывают: «сильным моментом» здесь работает тот же")
    print("    `_frame_memorable`, который решает, ляжет ли эпизод, поэтому уложенное лежит рядом с")
    print("    сильным ПО ПОСТРОЕНИЮ, а «вдали» пусто. Независимое сильное событие — это разрыв АКТА,")
    print("    а он требует мира, отвечающего на руль. ⇒ вопрос захвата закрывается ЖИВЫМ заездом,")
    print("    и только после того, как у следов появится градация.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
