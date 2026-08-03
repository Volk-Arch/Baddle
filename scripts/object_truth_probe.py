"""object_truth — ДРОБИТ ЛИ СУБСТРАТ ВЕЩИ И СЛИПАЕТ ЛИ РАЗНЫЕ, судимо ЭТАЛОНОМ ПО ПИКСЕЛЯМ.

⊙⊙ Зачем понадобился. Два вопроса объектного этажа — «перестали дробить или потеряли» и «слиплись ли
разные вещи» — не имели СВОЕЙ мерки: доживаемость и различимость адреса на них не отвечают, а
синтетические сцены для этого органа негодны по устройству (порог границы СУБСТРАТ-ОТНОСИТЕЛЕН, он
калибруется статистикой входа, а у синтетики она произвольна — `occlusion_probe` ошибся пять раз).
Эталон даёт живая CARLA: камера сегментации стоит НА ТОМ ЖЕ ГЛАЗУ, что RGB и глубина, значит разметка
сопоставима попиксельно.

⚠ Глубина подаётся КАНАЛОМ СУБСТРАТА (`carla_host.nearness`), а не метрами: `depths.npy` лежат в
МЕТРАХ с небом 1000, и шесть проб уже подавали орган вывернутым.
⚠ Сегментация зовётся ПРОДАКШЕНОМ (`_segment_objects` с КАДРОМ — граница инвариантна к признаку
только когда кадр передан). Своей копии тракта здесь нет.

## ПРЕ-РЕГИСТРАЦИЯ

  ① НАЙДЕНО — доля эталонных вещей, накрытых хоть одной маской. Отвечает на «потеряли ли».
  ② ДРОБЛЕНИЕ — сколько РАЗНЫХ масок заметно накрывают одну эталонную вещь. 1 = цело.
  ③ СЛИПАНИЕ — чистота маски: доля её пикселей в ЕЁ ЖЕ преобладающем классе. Пулом по пикселям,
     не медианой долей (у долей при 1-3 масках решётка).
  ⊙ Эталонной вещью считается связная область одного класса РАЗМЕРОМ ОТ `min_frac` кадра ДО четверти
    кадра: снизу отсекается пыль, сверху — дорога и небо, которые вещами не являются. Таблицы имён
    классов не заводится: она у каждой версии CARLA своя и разъедется молча.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/object_truth_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import label  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

from adapters.phase_visual import set_retina  # noqa: E402
from process.carla_host import nearness  # noqa: E402
from process.video import _segment_objects  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("TR_N", 60))
MIN_FRAC = 0.006          # тот же пол, что у сегментатора — не своя величина
MAX_FRAC = 0.25           # выше — дорога и небо, они не вещи


def main() -> int:
    fp = os.path.join(DATA, "frames.npy")
    sp = os.path.join(DATA, "semantic.npy")
    dp = os.path.join(DATA, "depths.npy")
    if not all(os.path.exists(x) for x in (fp, sp, dp)):
        print(f"  [SKIP] нужен захват с семантикой в {DATA} "
              f"(CAP_SEMANTIC=1 у `carla_drive_route_capture`)")
        return 1
    frames = np.load(fp, mmap_mode="r")
    sems = np.load(sp, mmap_mode="r")
    deps = np.load(dp, mmap_mode="r")
    n = min(N, len(frames))

    found = gt_total = 0
    frag: list = []
    pure_hit = pure_tot = 0
    masks_per = []
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        set_retina(fr.shape[1])
        d = nearness(np.asarray(deps[i], dtype=float))
        sem = np.asarray(sems[i])
        ms = [np.asarray(m, dtype=bool) for m in (_segment_objects(fr, d) or [])]
        masks_per.append(len(ms))
        lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
        for cl in np.unique(sem):
            lb, k = label(sem == cl)
            if k == 0:
                continue
            sz = np.bincount(lb.ravel())
            for j in range(1, k + 1):
                if not (lo <= sz[j] <= hi):
                    continue
                reg = lb == j
                gt_total += 1
                touch = [m for m in ms if int((m & reg).sum()) > 0.25 * sz[j]]
                if touch:
                    found += 1
                frag.append(len(touch))
        for m in ms:
            if not m.any():
                continue
            v = sem[m].ravel()
            pure_hit += int(np.bincount(v).max())
            pure_tot += int(v.size)

    print()
    print(f"{os.path.basename(DATA)} · кадров {n} · {frames.shape[2]}×{frames.shape[1]} · "
          f"масок на кадр медиана {int(np.median(masks_per))}")
    print()
    print(f"① НАЙДЕНО: {found}/{gt_total} эталонных вещей = {found/max(gt_total,1):.1%}")
    if frag:
        f = np.asarray(frag)
        print(f"② ДРОБЛЕНИЕ: не найдено {int((f == 0).sum())} · одной маской {int((f == 1).sum())} · "
              f"двумя+ {int((f >= 2).sum())}  (из {len(f)})")
        seen_f = f[f >= 1]
        if seen_f.size:
            print(f"   из НАЙДЕННЫХ цело {int((seen_f == 1).sum())}/{seen_f.size} = "
                  f"{(seen_f == 1).mean():.1%}")
    print(f"③ ЧИСТОТА МАСКИ (пулом по пикселям): {pure_hit}/{pure_tot} = "
          f"{pure_hit/max(pure_tot,1):.3f}   ⇐ 1.000 = маски не слипают классы")
    print()
    print("⊙ ① и ③ читать ВМЕСТЕ: найти всё можно одной маской во весь кадр, и чистота это поймает.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
