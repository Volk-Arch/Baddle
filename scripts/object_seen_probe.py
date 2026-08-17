"""object_seen — ЭТАЛОН СПРАШИВАЕТ ТОЛЬКО ТО, ЧТО ГЛАЗ МОЖЕТ ВИДЕТЬ, и глубина СВОЯ.

⊙⊙⊙⊙ Две поправки прибора, обе названы Игорем 08-03 и обе меняют, что вообще считается промахом.

  ① ДАРОВАЯ ГЛУБИНА — ЭТО НЕЧЕСТНО. «Это как дать полную чёткую картинку всему глазу». Рендер отдаёт
     идеальную дальность в каждом пикселе кадра; настоящий глаз добывает её САМ из пары, и добывает
     тем хуже, чем дальше. Все сегодняшние числа объектного этажа сняты на даровой — то есть про мир,
     а не про глаз. Здесь глубина ЗАРАБОТАННАЯ (`_earned_disparity`), и это умолчание, а не ручка.
  ② ЭТАЛОН НЕ ДОЛЖЕН ТРЕБОВАТЬ НЕВИДИМОГО. «Меньше зрения = выборочность = нет необходимости считать
     весь кадр чётко». У глаза есть полукруг: вещь ВХОДИТ в восприятие, когда её угловой размер
     превышает зерно на её эксцентриситете (`grain = min_frac·((1+e)/2)²`, тот же закон, что стоит в
     сегментаторе). Прежний эталон требовал найти ВСЕ связные области ≥ min_frac, где бы они ни
     лежали, — и штрафовал глаз за то, чего он видеть не может. Здесь вещи делятся на ВИДИМЫЕ и
     остальные ТЕМ ЖЕ законом, и счёт ведётся по видимым.

⚠ Кадры идут через `feed_visual_field` — там глаз реально движется, и эксцентриситет считается от
ТОЙ ЖЕ точки взгляда, которой жил субстрат на этом кадре. Прямой `see_object` глаза не двигает.
⚠ Пары кадров нужны для стерео: запись обязана иметь `frames_right.npy`.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth_epic .venv/Scripts/python.exe scripts/object_seen_probe.py
     SEEN_N=…  кадров (умолчание 40) · SEEN_DEPTH=free  для сверки с ДАРОВОЙ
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

from adapters.phase_visual import set_retina, set_optics  # noqa: E402
from api.runtime import Runtime  # noqa: E402
from process.carla_host import nearness  # noqa: E402
from process.saccade import fovea_radius  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth_epic"))
N = int(os.environ.get("SEEN_N", 40))
FREE = os.environ.get("SEEN_DEPTH", "").strip().lower() == "free"
MIN_FRAC, MAX_FRAC = 0.006, 0.25


def main() -> int:
    fp, sp, dp = (os.path.join(DATA, x) for x in ("frames.npy", "semantic.npy", "depths.npy"))
    rp = os.path.join(DATA, "frames_right.npy")
    if not all(os.path.exists(x) for x in (fp, sp, dp)) or (not FREE and not os.path.exists(rp)):
        print(f"  [SKIP] нужен захват с семантикой и парой в {DATA}")
        return 1
    F = np.load(fp, mmap_mode="r"); S = np.load(sp, mmap_mode="r"); D = np.load(dp, mmap_mode="r")
    R = None if FREE else np.load(rp, mmap_mode="r")
    from utils.recording import open_set as _open_set
    _REC = _open_set()          # ⊙ подачу решает запись; None ⇒ падаем на прямую пару
    n = min(N, len(F))
    rt = Runtime(auto_load=False)

    seen_found = seen_tot = blind_found = blind_tot = 0
    ious, ratios = [], []
    for i in range(n):
        fr = np.asarray(F[i], dtype=float)
        set_retina(fr.shape[1]); set_optics(fov_deg=90.0, eye_h=1.5, baseline=0.12)
        sem = np.asarray(S[i])
        # ⭐⭐ ЧЕМ КОРМИТЬ — РЕШАЕТ ЗАПИСЬ, А НЕ ПРОБА (`Recording.feed_kwargs`). Здесь стоял СВОЙ
        # вызов `_earned_disparity` — второе место зарабатывания, то есть второй набор допущений о
        # шуме и уверенности. Теперь пара уходит входу, и он зовёт единственное место
        # (`Runtime._earn_depth`); нет пары — даровая, и это ОБЪЯВЛЕНО в возврате, а не спрятано.
        # ⊙ Ветка `FREE` остаётся КОНТРОЛЕМ: сравнить орган с даровой можно только подав ей даровую.
        if FREE:
            rt.feed_visual_field(fr, depth=nearness(np.asarray(D[i], dtype=float)))
        else:
            _kw = _REC.feed_kwargs(i) if _REC is not None else {
                "frame_right": np.asarray(R[i], dtype=float), "depth": None}
            rt.feed_visual_field(fr, **{k: v for k, v in _kw.items()
                                        if k in ("frame_right", "depth", "law")})
        # маски субстрата ЭТОГО кадра — по опубликованным личностям
        pos = dict(getattr(rt, "_object_pos", {}) or {})
        held = {s["id"] for s in (getattr(rt, "_object_last_seen", None) or [])}
        boxes = [pv["bbox"] for k, pv in pos.items() if k in held and pv.get("bbox")]
        gz = (getattr(rt, "_gaze_hold", None) or {}).get("gaze")
        H, W = sem.shape
        gx, gy = ((float(gz[0]) * W, float(gz[1]) * H) if gz else (W * 0.5, H * 0.5))
        r_fov = fovea_radius(sem.shape)
        lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
        for cl in np.unique(sem):
            lb, k = label(sem == cl)
            if not k:
                continue
            sz = np.bincount(lb.ravel())
            for j in range(1, k + 1):
                if not (lo <= sz[j] <= hi):
                    continue
                reg = lb == j
                ys, xs = np.where(reg)
                e = float(np.hypot(xs.mean() - gx, ys.mean() - gy)) / max(r_fov, 1e-6)
                grain = MIN_FRAC * ((1.0 + e) * 0.5) ** 2          # ТОТ ЖЕ закон, что в сегментаторе
                visible = sz[j] >= grain * sem.size
                best = 0.0
                for x0, y0, x1, y1 in boxes:
                    bm = np.zeros(sem.shape, bool)
                    bm[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = True
                    v = int((bm & reg).sum()) / max(int((bm | reg).sum()), 1)
                    if v > best:
                        best = v
                hit = 1 if best > 0.1 else 0
                if visible:
                    seen_tot += 1; seen_found += hit
                    ious.append(best)
                else:
                    blind_tot += 1; blind_found += hit

    print()
    print(f"{os.path.basename(DATA)} · кадров {n} · глубина "
          f"{'ДАРОВАЯ (сверка)' if FREE else 'ЗАРАБОТАННАЯ органом'}")
    print()
    print("① ЧТО ГЛАЗ МОЖЕТ ВИДЕТЬ (по закону зерна от эксцентриситета)")
    print(f"   вещей ВИДИМЫХ {seen_tot} · за пределом разрешимости {blind_tot} "
          f"({blind_tot / max(seen_tot + blind_tot, 1):.0%} эталона прежде требовалось ЗРЯ)")
    print()
    print("② НАЙДЕНО СРЕДИ ВИДИМЫХ")
    print(f"   {seen_found}/{seen_tot} = {seen_found / max(seen_tot, 1):.1%}"
          f"   (среди невидимых, для контроля: {blind_found}/{blind_tot} = "
          f"{blind_found / max(blind_tot, 1):.1%})")
    if ious:
        print(f"   IoU по видимым: медиана {np.median(ious):.3f} · своя рамка (>0.5) "
              f"{float(np.mean(np.asarray(ious) > 0.5)):.1%}")
    print()
    print("⊙ Читать ВМЕСТЕ: доля найденного среди видимых и доля, которую прежний эталон требовал зря.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
