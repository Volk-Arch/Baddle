"""temporal_context_probe — «где я» как ВРЕМЯ, а не как порядок.

Рамка Игоря 07-29: «а что если нет никаких А-Б… есть только объекты, а остальное различается например
ВРЕМЕНЕМ, а не порядком между ними. Что если мы смотрим не туда».

Данные скорее за неё. Объекты — единственное, что держится (узнаются 88-95%, переживают круг 75-79%),
а всё построенное на их ПОРЯДКЕ лежит на уровне перестановки: пять правил границы перегона провалились,
порядок мест 43% против контроля 36%. Возможно, порядок не сломан — просто носитель не он.

Основание: в гиппокампе клеток времени не меньше, чем клеток места, а модели временнóго контекста
(Howard & Kahana) держат состояние как ЗАТУХАЮЩИЙ СЛЕД недавно активных элементов, который плавно
дрейфует; узнавание — по сходству контекста, без цепочки A→B. ⊙⊙⊙ И у субстрата этот след УЖЕ ЕСТЬ:
`_hold` в окне вещей — вес, умножаемый на decay каждый кадр. Мы его чанкуем (режем на места, ищем
границу, строим рёбра). Если профиль сам и есть место, то исчезают разом точка нарезки, граница,
храповик и граф — кода становится МЕНЬШЕ.

Три соперника на ОДНИХ парах, печатаются рядом (⚠ бейзлайн себе не выбираю — тут и работающий орган):
  · **профиль удержания** — какие вещи ⊕ КАК ДАВНО (гипотеза Игоря);
  · **набор БЕЗ времени** — те же вещи, вес 1/0 (контроль, разводящий «время» и «состав»);
  · **чанк-код места** — то, что стоит в продакшене сейчас.
Эталон — позы: то же место = РАЗНЫЕ круги ближе 3 м, разные = дальше 40 м. Эталон судит ЗАПИСЬ.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/temporal_context_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from process.carla_host import nearness  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def _cos_sparse(a: dict, b: dict) -> "float | None":
    if not a or not b:
        return None
    na = np.sqrt(sum(v * v for v in a.values()))
    nb = np.sqrt(sum(v * v for v in b.values()))
    if na < 1e-12 or nb < 1e-12:
        return None
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return float(dot / (na * nb))


def main():
    from api.runtime import Runtime

    fp = os.path.join(DATA, "frames.npy")
    dpath = os.path.join(DATA, "depths.npy")
    pp = os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(p) for p in (fp, dpath, pp)):
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dpath, mmap_mode="r")
    poses = np.load(pp)
    n = min(int(os.environ.get("N_FRAMES", len(frames))), len(frames), len(poses))
    lap, xy = poses[:n, 3].astype(int), poses[:n, :2]
    print(f"кадров {n} · кругов {len(set(lap.tolist()))}\n")

    rt = Runtime(auto_load=False)
    hold_v, seen_v = [], []
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = nearness(np.asarray(depths[i], dtype=float))
        rt.see_object(fr, depth=dp)
        pbt = getattr(rt, "_place_by_things", None)
        # ① ПРОФИЛЬ УДЕРЖАНИЯ — след, который окно и так ведёт. Только КОНКРЕТЫ: чанки сюда не берём,
        # иначе меряли бы гипотезу вместе с тем, что она предлагает заменить.
        h = {}
        if pbt is not None:
            h = {k: float(w) for k, w in (pbt._hold or {}).items()
                 if w > 0.0 and not str(k).startswith("chunk:")}
        hold_v.append(h)
        # ② ТОТ ЖЕ СОСТАВ БЕЗ ВРЕМЕНИ — вес 1/0. Разводит «различает ВРЕМЯ» и «различает СОСТАВ».
        seen_v.append({k: 1.0 for k in h})
        # ⊗ ТРЕТЬЯ КОЛОНКА УДАЛЕНА — она читала `_place_things_last`, ИМЕНОВАННЫЙ чанк-код места,
        # а этого этажа больше нет в продакшене (07-29: различал 0.000, снесён вместе с границей
        # перегона и графом A→B). Проба продолжала его опрашивать и получать None каждый кадр —
        # колонка «мало пар» была трактом, питающимся нулём, а не измерением.
        # ⚠ И оговорка, которую надо держать при себе: тот замер «0.000» сделан ЧЕРЕЗ МОЛЧАЛИВЫЙ
        # СТЫК (пробе шли метры, и крупнейшая маска была на 91% небом), то есть переспросить его
        # уже нечем — орган удалён. Косвенный ответ, впрочем, однозначен: на верном канале
        # объектное представление места различает ХУЖЕ (0.212 против 0.353), а чанки строятся
        # из тех же вещей ⇒ ожить чанк-коду было не с чего.

    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    rng = np.random.default_rng(0)
    same, diff = [], []
    for _ in range(40000):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if lap[i] == lap[j]:
            continue
        d = float(np.sqrt(d2[i, j]))
        if d < 3.0:
            same.append((i, j))
        elif d > 40.0 and len(diff) < 4000:
            diff.append((i, j))
    print(f"пар: то же место {len(same)} · разные места {len(diff)}\n")
    if len(same) < 20:
        print("  [SKIP] мало пар")
        return 1

    print(f"{'представление':<26}{'то же место':>13}{'разные':>10}{'РАЗЛИЧАЕТ':>12}")
    out = {}
    for nm, src in (("профиль удержания ⭐", hold_v),
                    ("тот же состав БЕЗ времени", seen_v)):
        s = [c for i, j in same if (c := _cos_sparse(src[i], src[j])) is not None]
        d = [c for i, j in diff if (c := _cos_sparse(src[i], src[j])) is not None]
        if len(s) < 10 or len(d) < 10:
            print(f"{nm:<26}{'—':>13}{'—':>10}{'мало пар':>12}")
            continue
        ms, md = float(np.median(s)), float(np.median(d))
        out[nm] = ms - md
        print(f"{nm:<26}{ms:>13.3f}{md:>10.3f}{ms - md:>12.3f}")

    a = out.get("профиль удержания ⭐")
    b = out.get("тот же состав БЕЗ времени")
    c = out.get("чанк-код места (сейчас)")
    print()
    if a is not None and b is not None:
        print(f"→ ВРЕМЯ {'ДОБАВЛЯЕТ' if a > 1.15 * b else 'НЕ добавляет'} к составу"
              f"  ({a:.3f} против {b:.3f})")
    if a is not None and c is not None:
        print(f"→ профиль {'ОБГОНЯЕТ' if a > 1.15 * c else 'НЕ обгоняет'} нынешний чанк-код места"
              f"  ({a:.3f} против {c:.3f})")
    # ⊙⊙⊙ ДРЕЙФУЕТ ЛИ ОН ПЛАВНО — вот что отличает НОСИТЕЛЬ ПОЛОЖЕНИЯ от просто хорошего хэша, и это
    # же «гуляние по полю» вместо поиска аттрактора заново. У хэша сходство падает СРАЗУ (соседняя
    # точка уже чужая); у носителя оно убывает ПЛАВНО с расстоянием, и тогда состояние можно вести
    # непрерывно, а не пере-решать каждый кадр. Меряется на ПАРАХ РАЗНЫХ КРУГОВ, чтобы плавность не
    # объяснялась тем, что соседние кадры одного проезда и так почти одинаковы.
    print("\n⊙ ПЛАВНОСТЬ: сходство профиля против РАССТОЯНИЯ (пары РАЗНЫХ кругов)")
    buckets = [(0.0, 3.0), (3.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 1e9)]
    got = {b: [] for b in buckets}
    for _ in range(60000):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if lap[i] == lap[j]:
            continue
        d = float(np.sqrt(d2[i, j]))
        for b in buckets:
            if b[0] <= d < b[1] and len(got[b]) < 800:
                c = _cos_sparse(hold_v[i], hold_v[j])
                if c is not None:
                    got[b].append(c)
                break
    prev, mono = None, True
    for b in buckets:
        v = got[b]
        if len(v) < 20:
            continue
        m = float(np.median(v))
        bar = "█" * max(0, int(round(m * 40)))
        print(f"   {b[0]:>5.0f}-{b[1] if b[1] < 1e8 else 999:>3.0f} м  n={len(v):>4}  {m:.3f}  {bar}")
        if prev is not None and m > prev + 0.02:
            mono = False
        prev = m
    print(f"   → {'ПЛАВНЫЙ СПАД — это носитель положения, состояние можно ВЕСТИ' if mono else 'спад НЕ монотонный — ведёт себя как хэш, не как положение'}")
    print("\n⊙ Что это НЕ говорит: различимость и плавность ≠ предсказуемость маршрута.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
