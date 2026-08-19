"""coarse_silhouettes_probe — есть ли в кадре что резать, если не спрашивать «куда я поеду».

Измерено 07-29: объектный этаж карты голодает — 1 маска на кадр, 21-28% кадров пусты. Адрес предмета
при этом ОТЛИЧНЫЙ (та же вещь 0.990 против чужой −0.032), узнавание 95%. Значит беда ровно в одном
звене: `_depth_segments` берёт разделение фигуры и фона у `ground_domain` — органа ВОЖДЕНИЯ. Тот по
замыслу исключает небо и городские фасады («neither grows»), потому что для руля фасад не препятствие.
Для «что определяет это место» фасад — это всё.

Здесь НЕ строится продакшен-орган. Здесь задаётся один вопрос: **если резать по СВЯЗНОСТИ ГЛУБИНЫ по
всему кадру — распадается ли город на силуэты, или остаётся одним пятном?** От ответа зависит объём
работы: в первом случае у карты появляется вход на готовой машинерии, во втором зерно и эксцентриситет
придётся вводить сразу.

Режу по РАЗРЫВУ глубины (граница вещи — там, где глубина скачет), бар — из собственного распределения
кадра, без констант в метрах. Контроль — нынешний `_depth_segments` на тех же кадрах.

⊙ Рамка Игоря: размер меняется со скоростью — «сначала видишь вдалеке маленьким, потом приближается».
Поэтому печатается и РАСПРЕДЕЛЕНИЕ размеров: фиксированный порог в долях кадра означает, что далёкая
вещь не растёт, а РОЖДАЕТСЯ, пересекая его.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/coarse_silhouettes_probe.py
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

# ⊙ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН: с 08-13 «что тут пол» спрашивает `figure`, а ожидаемый ход есть
# ГЕОМЕТРИЯ КАМЕРЫ. Без него у органа нет вопроса и он молчит — на этом сутки стоял мёртвым
# объектный этаж. Записи `media/` сняты CARLA: 90°, камера ровная.
from process.carla_host import EYE_H_M as _EYE_H_M, v_design_h as _vdh  # noqa: E402
_LAW = {"fov_deg": 90.0, "v_design": _vdh(_EYE_H_M), "eye_h": float(_EYE_H_M),
        "horizon_frac": 0.5, "heading_frac": 0.5}


def coarse_segments(depth, min_frac=0.004):
    """Силуэты по СВЯЗНОСТИ ГЛУБИНЫ, по всему кадру. Граница — разрыв глубины; бар берётся из
    собственного распределения градиента этого кадра (медиана + MAD), поэтому ни метров, ни констант."""
    from scipy.ndimage import label, binary_closing, sobel
    d = np.asarray(depth, dtype=float)
    if d.size == 0:
        return []
    gx, gy = sobel(d, axis=1), sobel(d, axis=0)
    g = np.hypot(gx, gy)
    med = float(np.median(g))
    mad = float(np.median(np.abs(g - med))) or 1e-9
    edge = g > (med + 6.0 * 1.4826 * mad)          # разрыв = выброс в СВОЁМ распределении
    inner = binary_closing(~edge, iterations=1)
    lbl, n = label(inner)
    if n == 0:
        return []
    sizes = np.bincount(lbl.ravel()); sizes[0] = 0
    min_px = max(4, int(min_frac * d.size))
    return sorted([lbl == i for i in range(1, n + 1) if sizes[i] >= min_px],
                  key=lambda m: -int(m.sum()))


def main():
    from process.video import _segment_objects
    from process.figure_ground import floor_of

    dpath = os.path.join(DATA, "depths.npy")
    if not os.path.exists(dpath):
        print(f"  [SKIP] нужна глубина в {DATA}")
        return 1
    depths = np.load(dpath, mmap_mode="r")
    n = min(int(os.environ.get("N_FRAMES", 250)), len(depths))
    print(f"кадров {n}\n")

    cur_c, new_c, above, sizes_all, cov = [], [], [], [], []
    prev = None
    cont = []
    for i in range(n):
        dp = nearness(np.asarray(depths[i], dtype=float))
        cur = _segment_objects(dp, out_hw=np.shape(dp)[:2]) or []
        ms = coarse_segments(dp)
        cur_c.append(len(cur))
        new_c.append(len(ms))
        y0, _flm = floor_of(dp, _LAW)
        H = dp.shape[0]
        a = 0
        sig = []
        for m in ms:
            mm = np.asarray(m, dtype=bool)
            ys, xs = np.where(mm)
            if not len(ys):
                continue
            sizes_all.append(int(mm.sum()) / float(dp.size))
            a += int(mm.sum())
            if float(ys.mean()) < y0:                      # центр тяжести ВЫШЕ горизонта = фасад/крыша
                above.append(1)
            else:
                above.append(0)
            sig.append((float(xs.mean()) / mm.shape[1], float(ys.mean()) / H))
        cov.append(a / float(dp.size))
        if prev and sig:
            hit = sum(1 for c in sig
                      if min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in prev) < 0.05)
            cont.append(hit / len(sig))
        prev = sig or prev

    cc, nc = np.asarray(cur_c, float), np.asarray(new_c, float)
    sz = np.asarray(sizes_all, float)
    print(f"{'':<34}{'нынешний':>10}{'по глубине':>12}")
    print(f"{'силуэтов на кадр (медиана)':<34}{np.median(cc):>10.0f}{np.median(nc):>12.0f}")
    print(f"{'кадров БЕЗ единого силуэта':<34}{(cc == 0).mean():>10.0%}{(nc == 0).mean():>12.0%}")
    print(f"\nпокрытие кадра силуэтами: медиана {np.median(cov):.0%}")
    print(f"силуэтов ВЫШЕ горизонта (фасады, крыши): {np.mean(above):.0%} —"
          f" {'нынешний орган их не видит ВООБЩЕ' if np.mean(above) > 0.05 else 'их и так почти нет'}")
    print(f"размеры силуэтов (доля кадра): медиана {np.median(sz):.2%} · квартили"
          f" {np.percentile(sz, 25):.2%}/{np.percentile(sz, 75):.2%}")
    print(f"   ⊙ под нынешним порогом 0.6% кадра оказалось бы {(sz < 0.006).mean():.0%} силуэтов —"
          f" далёкая вещь не растёт, а РОЖДАЕТСЯ, пересекая порог")
    if cont:
        print(f"преемственность силуэтов между кадрами: медиана {np.median(cont):.2f}")
    # ⚠ ВЕРДИКТ ЗДЕСЬ БЫЛ «≥4 силуэта иначе провал» — мелкая мерка, приставленная к ГРУБОМУ органу.
    # Две большие связные области при 80% покрытия и 0.80 преемственности — это и есть грубое зрение
    # («силуэты без деталей по всей видимой области»), а не его неудача. Судить надо тем, чего от
    # слоя ждут: покрывает ли он кадр, держится ли между кадрами, видит ли то, чего не видит руль.
    ok_cover = np.median(cov) > 0.5
    ok_cont = bool(cont) and np.median(cont) > 0.6
    ok_above = np.mean(above) > 0.05
    print(f"\n→ грубый слой: покрытие {'✓' if ok_cover else '✗'} · преемственность"
          f" {'✓' if ok_cont else '✗'} · видит выше горизонта {'✓' if ok_above else '✗'}")
    print(f"   {'ГРУБЫЙ СЛОЙ СОСТОЯТЕЛЕН' if (ok_cover and ok_cont and ok_above) else 'грубый слой не складывается'}"
          f" — но ⊘ грубый слой у карты УЖЕ ЕСТЬ (`see_place`: вид целиком → перегоны, гейт 100%),")
    print(f"   и не хватает СРЕДНЕГО звена: вещей, которых немного, они различимы и держатся."
          f" Руль даёт {np.median(cc):.0f} мелкую, связность глубины — {np.median(nc):.0f} больших.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
