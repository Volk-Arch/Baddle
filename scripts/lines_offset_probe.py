"""lines_offset_probe — ЛИНИИ ДОРОГИ ЗНАЮТ, ГДЕ ТЕЛО В ПОЛОСЕ: баланс линий земли поля (левые против правых, `Ground.read`) против
истинного сноса с оси полосы, на прямых — запись учителя со сносом ±1 м (`carla_offset_0922`). Истина — лог позы хоста, сведённый
по времени мира (`media/carla_offset_0922/lane_truth.npy`: t · снос, вправо + · курс полосы · x · y); прямая — курс полосы меняется
меньше 0.004 рад/м на ±10 м пути. Бар (записан 09-25, до прогона, `ground_check`): r ≤ −0.75. Рядом без бара — скачок баланса от
тика к тику (у кадра без поля он был втрое больше).

Мерено 09-27: один взгляд на миг r −0.758 (прямой взгляд прежде −0.737), скачок 0.042 (0.040).

    RT_SET=carla_offset_0922 PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lines_offset_probe.py      (~2 мин)
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_offset_0922")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils.recording import open_set  # noqa: E402

BAR_R = -0.75


def main() -> int:
    from api.runtime import Runtime
    rec = open_set()
    truth = np.load(os.path.join(rec.dir, "lane_truth.npy"))
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    times = rec.t[:rec.n]
    rows = []
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], frame_wide=fk["frame_wide"], depth_law=fk["law"],
                            dt=rec.dt, parvo=True)
        rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        w = rt.vision.world
        if w is None or rt._video_stream._depth_law is None:
            continue
        rows.append([times[i], w["lines"][0], w["lines"][1]])
    a = np.array(rows, dtype=float)
    j = np.clip(np.searchsorted(truth[:, 0], a[:, 0]), 1, len(truth) - 1)
    j = np.where(np.abs(truth[j - 1, 0] - a[:, 0]) < np.abs(truth[j, 0] - a[:, 0]), j - 1, j)
    near = np.abs(truth[j, 0] - a[:, 0]) < 0.06
    side = truth[j, 1]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(truth[:, 3]), np.diff(truth[:, 4])))])
    ly = np.unwrap(np.radians(truth[:, 2]))
    kap = np.zeros(len(s))
    for k in range(len(s)):
        lo, hi = np.searchsorted(s, s[k] - 10.0), np.searchsorted(s, s[k] + 10.0) - 1
        kap[k] = (ly[hi] - ly[lo]) / max(s[hi] - s[lo], 1e-6) if hi > lo else 0.0
    straight = near & (np.abs(kap[j]) < 0.004)
    L, R = a[:, 1], a[:, 2]
    ok = (L > 0) & (R > 0)
    mL, mR = np.median(L[ok]), np.median(R[ok])
    nl, nr = L / mL, R / mR
    u = np.minimum(1.0, nl) * (nl - 1.0) - np.minimum(1.0, nr) * (nr - 1.0)
    bal = np.where(nl + nr > 0, u / np.maximum(nl + nr, 1e-9), 0.0)
    r = float(np.corrcoef(bal[straight], side[straight])[0, 1])
    print("=" * 96)
    print(f"{rec.name}: {len(a)} кадров · прямых {int(straight.sum())} · линии с обеих сторон {ok.mean():.2f}")
    print(f"   [{'PASS' if r <= BAR_R else 'FAIL'}] баланс линий против сноса на прямых r {r:+.3f} (бар ≤ {BAR_R:+.2f}) · "
          f"скачок баланса от тика к тику {np.diff(bal[straight]).std():.3f} (без бара)")
    print("=" * 96)
    return 0 if r <= BAR_R else 1


if __name__ == "__main__":
    sys.exit(main())
