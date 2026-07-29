"""carrier_localise_probe — носитель БЕЗ мест: профиль → гиппокамп → «где я» в метрах.

Найдено 07-29 (`temporal_context_probe`): профиль удержания «что ⊕ как давно» различает место 0.353,
дрейфует плавно (0.406 → 0.048 на 0-3 … 80+ м), а именованный чанк-код места различает **0.000** — одна
физическая точка на другом круге получает другое имя чаще чем в половине случаев. Рамка Игоря: «нет
никаких А-Б, есть только объекты, а остальное различается ВРЕМЕНЕМ» · «чанкование — деление непрерывного».

Полумеры через чанковый слой деградируют — мерено: подать в суперпозицию веса удержания (то есть время)
ухудшает запас 1.19× → 1.10×, потому что взвешенное сравнивается с чанками из невзвешенного. Значит
проверять надо носитель ЦЕЛИКОМ, без имён.

Конструкция без нарезки: профиль каждого кадра кладётся в ГИППОКАМП (`PhaseMemory.add` сливает похожие
на лету по порогу — накопление по сходству, а не резка), «где я» = `retrieve` ближайшего снимка.
Границы нет нигде.

⚠ ГЕЙТ ЧЕСТНЕЕ НЫНЕШНЕГО: не «повторяется ли порядок имён», а ОШИБКА ЛОКАЛИЗАЦИИ В МЕТРАХ на последнем
круге — учим на ранних кругах, спрашиваем на последнем, эталон = позы (они судят ЗАПИСЬ). Та же мерка,
которой `see_place` отчитывается о медиане 1.2 м. Контроль — СЛУЧАЙНЫЙ снимок из памяти.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/carrier_localise_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime
    from core.phase_memory import PhaseMemory

    fp, dpath, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(p) for p in (fp, dpath, pp)):
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    frames, depths, poses = np.load(fp, mmap_mode="r"), np.load(dpath, mmap_mode="r"), np.load(pp)
    n = min(int(os.environ.get("N_FRAMES", len(frames))), len(frames), len(poses))
    lap, xy = poses[:n, 3].astype(int), poses[:n, :2]
    laps = sorted(set(lap.tolist()))
    last = laps[-1]
    print(f"кадров {n} · кругов {len(laps)} · учим на {laps[:-1]}, спрашиваем на {last}\n")

    # ⚠⚠ ЧИТАЕМ ПРОДАКШЕН, А НЕ СВОЮ КОПИЮ. Первая версия строила PhaseMemory сама и мерила СВОЙ
    # вариант органа — молчаливый стык, на котором этот проект уже горел. Теперь носитель живёт в
    # `see_object` (`_place_trace` ⊕ `_place_here`), и проба лишь сопоставляет его ответ с позами.
    rt = Runtime(auto_load=False)
    step_frame: dict = {}         # шаг носителя → кадр, на котором он лёг
    asked = err = 0
    errs, ctl = [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        rt.see_object(np.asarray(frames[i], dtype=float),
                      depth=np.asarray(depths[i], dtype=float))
        st = int(getattr(rt, "_place_step", 0))
        here = getattr(rt, "_place_here", None)
        if st and st not in step_frame:
            step_frame[st] = i
        if lap[i] != last or here is None:
            continue
        asked += 1
        f = step_frame.get(int(round(here[0])))
        if f is None:
            err += 1
            continue
        errs.append(float(np.hypot(*(xy[f] - xy[i]))))
        ks = [xy[v] for v in step_frame.values()]
        ctl.append(float(np.hypot(*(ks[int(rng.integers(len(ks)))] - xy[i]))))

    _tr = getattr(rt, "_place_trace", None)
    print(f"снимков в следе: {len(getattr(_tr, '_snapshots', []) or [])} за {n} кадров"
          f" · шагов носителя {int(getattr(rt, '_place_step', 0))}")
    print(f"спрошено на последнем круге: {asked} · не разобрано: {err}")
    if len(errs) < 20:
        print("  [SKIP] мало ответов — конструкция не отвечает")
        return 1
    e, c = np.asarray(errs), np.asarray(ctl)
    print(f"\n{'':<22}{'медиана':>10}{'90-й':>10}{'<10 м':>9}")
    print(f"{'ОШИБКА «где я»':<22}{np.median(e):>10.1f}{np.percentile(e, 90):>10.1f}{(e < 10).mean():>9.0%}")
    print(f"{'случайный снимок':<22}{np.median(c):>10.1f}{np.percentile(c, 90):>10.1f}{(c < 10).mean():>9.0%}")
    print(f"\n→ {'НОСИТЕЛЬ ЛОКАЛИЗУЕТ' if np.median(e) < 0.3 * np.median(c) else 'носитель НЕ локализует — не отличается от случайного снимка'}"
          f"  ({np.median(e):.1f} м против {np.median(c):.1f} м)")
    print("⊙ Без имён, без границ, без графа: память сливает похожее сама, «где я» = ближайший снимок.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
