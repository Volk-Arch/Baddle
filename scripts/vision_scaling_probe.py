"""vision_scaling — ПОЧЕМУ вчетверо больше пикселей стоит вчетверо дороже, когда не должно ВОВСЕ.

⊙⊙⊙⊙ РАМКА (Игорь 08-01). Не искать выигрыш в 50 мс. Спросить, почему при росте стороны вчетверо
(пикселей в 16 раз) время растёт всюду — и в тонком тике, и в ТОЛСТОМ, который про узнавание и
который вообще не должен был заметить смены источника.

**По объявленному устройству глаза стоимость субстрата обязана быть ПОЧТИ ИНВАРИАНТНОЙ.** Это не
пожелание, это то, что уже записано в коде и в `docs/vision-channel.md`:
  · фовея объявлена в ПИКСЕЛЯХ (`saccade.FOVEA_PX`) — через банк всегда идут одни и те же ~8 тыс.
    отсчётов, поэтому цена УЗНАВАНИЯ постоянна по построению;
  · банк Gabor считается на ОПОРНОМ шаге (`RETINA_REF_W = 256`), а не на плотности источника;
  · карта внимания получила тот же закон 07-31 (57.5 → 2.5 мс).
⇒ Расти обязана РОВНО одна вещь: сама выборка кадра в опорную сетку — один дешёвый проход.
Всё остальное, что растёт, растёт ПОТОМУ ЧТО ЧИТАЕТ ПЛОТНОСТЬ ИСТОЧНИКА ВМЕСТО СВОЕЙ. Показатель
степени и есть диагноз: место с ×16 читает пиксели, место с ×1 живёт в своей величине.

## ПРЕ-РЕГИСТРАЦИЯ (до чисел)

Гоняются ДВА мира — 256×144 и 1024×576 — одним кодом, одним сидом, порознь тонкий и толстый тик.
Время относится ВВЕРХ до субстратного места (профиль называет функцию, и за день это соврало
трижды). Печатается пара «256 · 1024» и отношение.

  · **Место здорово**, если отношение ≤ ~2 при 16-кратном росте пикселей: оно живёт в своей
    величине (угол, фовея, число объектов), и плотность источника до него не доходит.
  · **Место больно**, если отношение ≥ ~8: оно считает НА ИСТОЧНИКЕ. Диагноз именной, а не общий —
    у каждого такого места надо назвать величину, которой живёт его потребитель.
  · **Ожидание для ТОЛСТОГО тика — отношение ~1.** Он делает узнавание на фовеальном кропе
    постоянного размера. Если он растёт — значит на пути к фовее стоит полнокадровая работа,
    и это ошибка ТОГО ЖЕ рода, но дороже: 160 → 753 мс против 6 → 79.

⚠ Тик шумит ~3%, поэтому судится не он, а ОТНОШЕНИЕ, где сигнал в разы.
⚠ Профиль искажает Python-кадры сильнее C-кадров; отношение от этого страдает мало (искажение
одинаково в обоих прогонах), но абсолютные мс тут читать не надо — для них есть чистый замер выше.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vision_scaling_probe.py
     VS_TICKS — тиков в замере (умолчание 6) · VS_WARM — прогрев (умолчание 8)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cProfile  # noqa: E402
import pstats  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

TICKS = int(os.environ.get("VS_TICKS", 6))
WARM = int(os.environ.get("VS_WARM", 8))
SIZES = [(256, 144), (1024, 576)]

from utils.determinism import pin  # noqa: E402

pin()


def _is_ours(fn) -> bool:
    return (isinstance(fn[0], str) and fn[0].startswith(_ROOT)
            and ".venv" not in fn[0] and "scripts" not in fn[0])


def _place(fn) -> str:
    if not isinstance(fn[0], str):
        return str(fn)
    if _is_ours(fn):
        return f"{os.path.relpath(fn[0], _ROOT).replace(chr(92), '/')}:{fn[2]}"
    return f"«{os.path.basename(fn[0])}:{fn[2]}»"


def blame(st, fn, amount: float, seen=()) -> dict:
    """Своё время библиотечной строки — вверх по вызывающим до СУБСТРАТНОГО места."""
    if _is_ours(fn) or fn in seen:
        return {fn: amount}
    callers = st.stats.get(fn, (0, 0, 0, 0, {}))[4]
    tot = sum(r[3] for r in callers.values())
    if not callers or tot <= 0 or len(seen) > 16:
        return {fn: amount}
    out: dict = defaultdict(float)
    for cfn, rec in callers.items():
        for k, v in blame(st, cfn, amount * rec[3] / tot, seen + (fn,)).items():
            out[k] += v
    return out


def charge(prof, n: int) -> dict:
    st = pstats.Stats(prof)
    out: dict = defaultdict(float)
    for fn, rec in st.stats.items():
        tt = rec[2] / n
        if _is_ours(fn):
            out[fn] += tt
        else:
            for k, v in blame(st, fn, tt).items():
                out[k] += v
    return out


def run_size(W: int, H: int) -> dict:
    """Один мир, один Runtime, порознь тонкий и толстый тик. Возвращает {'thin':…, 'thick':…}."""
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(w=W, h=H, lights=[], city=True, seed=2)
    steer = throttle = 0.0
    prof = {"thin": cProfile.Profile(), "thick": cProfile.Profile()}
    wall = {"thin": [], "thick": []}

    def one(thin: bool, profiled: bool) -> None:
        nonlocal steer, throttle
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        key = "thin" if thin else "thick"
        t0 = time.perf_counter()
        if profiled:
            prof[key].enable()
        tr = rt.feed_video_frame(
            frame, depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
            depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
            skip_recall=True, dt=0.06, thin=thin)
        if profiled:
            prof[key].disable()
        else:
            wall[key].append(time.perf_counter() - t0)
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    for i in range(WARM):
        one(i % 3 != 0, False)
    for _ in range(TICKS):                       # чистое время — БЕЗ профилировщика
        one(True, False); one(False, False)
    for _ in range(TICKS):                       # атрибуция — отдельным прогоном
        one(True, True); one(False, True)

    return {"thin": charge(prof["thin"], TICKS), "thick": charge(prof["thick"], TICKS),
            "wall_thin": float(np.median(wall["thin"])), "wall_thick": float(np.median(wall["thick"]))}


def report(kind: str, a: dict, b: dict, wa: float, wb: float) -> None:
    px = (SIZES[1][0] * SIZES[1][1]) / (SIZES[0][0] * SIZES[0][1])
    print(f"\n{'=' * 92}\n{kind.upper()} ТИК — тик целиком {wa * 1e3:.0f} → {wb * 1e3:.0f} мс "
          f"(×{wb / max(wa, 1e-9):.1f}) при росте пикселей ×{px:.0f}\n")
    keys = set(a) | set(b)
    rows = sorted(((b.get(k, 0.0) - a.get(k, 0.0), k) for k in keys), reverse=True)
    print(f"   {'256×144':>9}{'1024×576':>11}{'×':>7}{'  Δмс':>8}   место")
    for d, k in rows[:14]:
        va, vb = a.get(k, 0.0), b.get(k, 0.0)
        if vb * 1e3 < 0.8 and va * 1e3 < 0.8:
            continue
        r = vb / va if va > 1e-9 else float("inf")
        flag = "  ⚠ ЧИТАЕТ ИСТОЧНИК" if r >= 8 else ("" if r <= 2.5 else "  ·")
        print(f"   {va * 1e3:>8.1f}{vb * 1e3:>10.1f}{r:>7.1f}{d * 1e3:>8.1f}   {_place(k)}{flag}")
    hurt = sum(max(0.0, b.get(k, 0.0) - a.get(k, 0.0)) for k in keys
               if a.get(k, 0.0) > 1e-9 and b.get(k, 0.0) / a[k] >= 8)
    tot_d = sum(b.values()) - sum(a.values())
    print(f"\n   из прироста {tot_d * 1e3:.0f} мс на местах с отношением ≥8 стоит "
          f"{hurt * 1e3:.0f} мс ({hurt / max(tot_d, 1e-9):.0%})")


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    res = {}
    for W, H in SIZES:
        print(f"\n… гоню {W}×{H}", flush=True)
        res[(W, H)] = run_size(W, H)
    a, b = res[SIZES[0]], res[SIZES[1]]
    report("тонкий", a["thin"], b["thin"], a["wall_thin"], b["wall_thin"])
    report("толстый", a["thick"], b["thick"], a["wall_thick"], b["wall_thick"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
