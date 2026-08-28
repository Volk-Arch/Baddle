"""place_z_probe — ЧТО ИМЕННО ПОЛУЧАЕТ ОСЬ Z КАРТЫ МЕСТ, И НЕСЁТ ЛИ ОНО БИТ О ДАЛЬНОСТИ.

⭐ ПОВОД (08-28). У оси z карты мест не было судьи вовсе. `place_name_probe` судит РАСКЛАДКУ
(«ближе/дальше» между двумя вещами), но кормит её ГЛУБИНОЙ ЗАПИСИ, а не тем числом, которое
получает `SpatialMap.place` в проде, — то есть боевой путь не трогает. А путь этот был таким:

    d_at = depth_px / 24.0        «предельный диспаритет», ЗАШИТЫЙ ЧИСЛОМ

Число органу не принадлежит (его предел есть σ КЛЕТКИ, `Sight.verge_max`, и она у каждого кольца
своя), а величина АБСОЛЮТНА, значит несёт масштабный перекос биения (мерено: пол 0.989 против
биения 1.179) целиком — ровно то, о чём `docs/vision-laws.md` §9bis.

⇒ ВОПРОС ПРОБЫ: ранжирует ли то, что уходит в карту, истинную близость — и какая из двух форм
делает это лучше:

    АБСОЛЮТ     depth_px / 24                     (как было)
    ОТНОШЕНИЕ   depth_px / (depth_px + scene_px)  (как стало) — обе медианы ОДНОГО оценщика,
                                                   значит масштабный перекос сокращается

⚠ МИР ПРЕДЪЯВЛЯЕТСЯ ТАК, КАК ОН СЕБЯ ПРЕДЪЯВЛЯЕТ: берётся `carla_full` — единственная запись с
ПАРОЙ и ШИРОКОЙ камерой, то есть тот вход, на котором глаз и живёт. Взгляд не подсказан ниоткуда:
куда смотреть, выбирает саккадное поле, истина только СУДИТ.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_z_probe.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from api.runtime_sensors import SensorsMixin                     # noqa: E402
from process.saccade import saccade_field, gaze_of_cell, fovea_radius           # noqa: E402
from utils.recording import Recording                            # noqa: E402

REC, N_FRAMES, N_FIX, STEP = "carla_full", 60, 3, 6


class _Eye:
    """Ровно те два метода, которыми живёт боевой путь, и ни одного своего."""
    _eye_frame = SensorsMixin._eye_frame
    _visual_features = SensorsMixin._visual_features


def _rank_corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 4:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    rec = Recording(REC)
    dep = np.load(os.path.join(rec.dir, "depths.npy"), mmap_mode="r")   # МЕТРЫ мира — только СУДЬЯ
    eye = _Eye()
    rows = []
    for i in range(0, min(N_FRAMES * STEP, rec.n), STEP):
        a = np.asarray(rec.frames[i], dtype=float)
        rt = rec.right(i)
        wd = rec.wide(i) if rec.has_wide else None
        H, W = a.shape[:2]
        prio = np.asarray(saccade_field(a), dtype=float)
        r = int(round(fovea_radius(a.shape, None)))
        d_true = np.asarray(dep[i], dtype=float)
        for _ in range(N_FIX):
            if not np.any(prio > 0):
                break
            py, px = np.unravel_index(int(np.argmax(prio)), prio.shape)
            gz = (2.0 * px / W - 1.0, -(2.0 * py / H - 1.0))
            try:
                f = eye._visual_features(a, gaze=gz, right=rt, wide=wd)
            except Exception:
                prio[max(0, py - r):py + r, max(0, px - r):px + r] = 0.0
                continue
            dpx, dsc, dsg = f.get("depth_px"), f.get("depth_scene_px"), f.get("depth_sigma_px")
            yy = min(max(int(py * d_true.shape[0] / H), 0), d_true.shape[0] - 1)
            xx = min(max(int(px * d_true.shape[1] / W), 0), d_true.shape[1] - 1)
            z_true = float(d_true[yy, xx])
            if None not in (dpx, dsc, dsg) and np.isfinite(z_true) and z_true > 0.5:
                rows.append((float(dpx), float(dsc), z_true, float(dsg)))
            prio[max(0, py - r):py + r, max(0, px - r):px + r] = 0.0
    if len(rows) < 8:
        print(f"  [SKIP] фиксаций с ответом: {len(rows)} — судить нечем")
        return 1
    dpx = np.array([r[0] for r in rows])
    dsc = np.array([r[1] for r in rows])
    dsg = np.array([r[3] for r in rows])
    near = 1.0 / np.array([r[2] for r in rows])          # истинная БЛИЗОСТЬ, 1/Z

    absolute = dpx / 24.0                                # как было
    ratio = dpx / np.maximum(dpx + dsc, 1e-9)            # как стало
    own = dpx / np.maximum(dpx + dsg, 1e-9)              # зажат СВОЕЙ σ полосы — монотонен в d
    raw = dpx                                            # сам диспаритет, без всякой нормировки

    print("=" * 78)
    print(f"ОСЬ Z КАРТЫ МЕСТ — {len(rows)} фиксаций на {REC}, взгляд выбирает саккадное поле")
    print(f"  истинная дальность: медиана {np.median([r[2] for r in rows]):.1f} м")
    print("-" * 78)
    print(f"{'форма':<34}{'ранг-corr с 1/Z':>18}{'вне [0,1]':>12}")
    for name, v in (("АБСОЛЮТ  depth_px / 24", absolute),
                    ("ОТНОШЕНИЕ  d/(d+scene)", ratio),
                    ("СВОЯ σ    d/(d+σ полосы)", own),
                    ("⊙ сам диспаритет (опора)", raw)):
        out = float(np.mean((v < 0.0) | (v > 1.0)))
        print(f"  {name:<32}{_rank_corr(v, near):>18.4f}{out:>11.0%}")
    print("-" * 78)
    best = max((("АБСОЛЮТ", absolute), ("ОТНОШЕНИЕ", ratio), ("СВОЯ σ", own)),
               key=lambda kv: abs(_rank_corr(kv[1], near)))
    print(f"ВЕРДИКТ: лучшая форма — {best[0]} ({_rank_corr(best[1], near):+.4f}); "
          f"ранг слеп к общему множителю, поэтому он судит НЕСЁТ ЛИ, а не ЧЕСТНА ЛИ ШКАЛА")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
