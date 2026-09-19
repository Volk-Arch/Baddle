"""route_memory_probe — ПАМЯТЬ РУЛЯ БЕЗ ДЫР (роадмап 49): несёт ли память руля поворот маршрута и говорит ли она его
на следующем круге — на ВСЕХ тиках, включая переходы между местами.

Поворот на перекрёстке есть переход между местами (событие мира кончает место). Память руля при виде хранит, что тело
чувствовало, идя к виду: поворот каналов на единицу своего пути за отрезок от прошлого вырытого вида ⊕ длину отрезка;
читается она по ПУТИ впереди. Судится на `carla_live20` (три круга квартала): первый круг роет, следующие читают.
  ⓐ ДЫРЫ: доля поворота первого круга, которую несут отрезки памяти, Σ|κ·ℓ| против Σ|Δкурса| по позе мира.
     БАР (пре-регистрация роадмапа): ≥ 90%.
  ⓑ ЧТЕНИЕ на следующих кругах — по всем тикам хода, молчание памяти считается нулём: r против кривизны учителя, знак
     на его поворотах (|κ| ≥ 0.02 1/м), доля тиков, где память говорит, и кривизна, которую она просит в его
     поворотах, против его собственной. БАР: r ≥ 0.5 · знак ≥ 80% · в повороте просит ≥ половины его кривизны.
Судья прежних замеров дыр не видел: тики без памяти в сравнение не входили.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/route_memory_probe.py   [N_FRAMES=3174]
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils import recording as R  # noqa: E402

TURN = 0.02


def main() -> int:
    rec = R.open_set()
    if rec is None:
        print(f"  [SKIP] no recording media/{os.environ['RT_SET']}")
        return 1
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    p = rec.poses
    yaw = np.unwrap(np.radians(p[:, R._POSE_YAW]))
    lap = p[:, R.POSE_COLS.index("lap")].astype(int)
    v = p[:, R._POSE_SPEED]
    k_true = np.where(v > 1.0, p[:, R._POSE_YAW_RATE] / np.maximum(v, 1.0), 0.0)
    asked = np.full(rec.n, np.nan)
    t0 = time.time()
    first_lap_views = None
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = rt._video_stream
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=rec.dt, parvo=True)
        k = rt.place.route_kappa()
        asked[i] = float("nan") if k is None else float(k)
        if first_lap_views is None and lap[i] != lap[0]:
            first_lap_views = int(rt.place._places.n)
        if i % 500 == 0:
            print(f"  f{i}/{rec.n} · {time.time() - t0:.0f} s", flush=True)
    pf = rt.place._places
    n1 = first_lap_views if first_lap_views is not None else int(pf.n)
    pose = np.asarray(pf.pose[:n1], dtype=float)
    lap1 = lap == lap[0]
    turned = float(np.abs(np.diff(yaw[lap1])).sum())
    carried = _carried(pose, rt._source_eye_h())
    share = carried / max(turned, 1e-9)
    print("=" * 100)
    print(f"ⓐ дыры: видов первого круга {n1} · отрезков без прожитой кривизны {int((~np.isfinite(pose[:, 3])).sum())} · "
          f"память несёт {np.degrees(carried):.0f}° из {np.degrees(turned):.0f}° поворота круга = {share * 100:.0f}%  "
          f"(бар ≥ 90%)  {'PASS' if share >= 0.9 else 'FAIL'}")
    nxt = (~lap1) & (v > 1.0)
    a = np.where(np.isfinite(asked), asked, 0.0)[nxt]
    kt = k_true[nxt]
    turn = np.abs(kt) >= TURN
    r = float(np.corrcoef(a, kt)[0, 1]) if np.std(a) > 0 else 0.0
    sign = float((np.sign(a[turn]) == np.sign(kt[turn])).mean()) if turn.any() else float("nan")
    ratio = float(np.median(np.abs(a[turn])) / max(float(np.median(np.abs(kt[turn]))), 1e-9)) if turn.any() else float("nan")
    ok_b = r >= 0.5 and sign >= 0.8 and ratio >= 0.5
    print(f"ⓑ чтение на следующих кругах, все тики хода ({int(nxt.sum())}): память говорит в {np.isfinite(asked[nxt]).mean() * 100:.0f}% "
          f"тиков (в его поворотах — в {np.isfinite(asked[nxt][turn]).mean() * 100:.0f}%) · r {r:+.2f} · знак на поворотах "
          f"{sign * 100:.0f}% · просит в повороте {np.median(np.abs(a[turn])):.3f} при его {np.median(np.abs(kt[turn])):.3f} 1/м "
          f"({ratio * 100:.0f}%)  (бар r ≥ 0.5 · знак ≥ 80% · ≥ 50%)  {'PASS' if ok_b else 'FAIL'}")
    print("=" * 100)
    return 0 if (share >= 0.9 and ok_b) else 1


def _carried(pose: np.ndarray, eye_h: float) -> float:
    """Поворот, который несут отрезки памяти: |κ|·ℓ; у записи вида без длины отрезка (`pose` уже пяти чисел) отрезок —
    высота глаза."""
    k = pose[:, 3]
    ell = pose[:, 4] if pose.shape[1] > 4 else np.full(len(pose), float(eye_h))
    ok = np.isfinite(k) & np.isfinite(ell)
    return float((np.abs(k[ok]) * ell[ok]).sum())


if __name__ == "__main__":
    sys.exit(main())
