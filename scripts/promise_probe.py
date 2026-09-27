"""promise_probe — ВИД СУЛИТ НОГАМ НАГРУЗКУ ВПЕРЕДИ: посул ног (`Vision._expect_load` → `world["load_far"]`, вид за миг на карте
головы, связь `muscle.Assoc`) против сильнейшей боковой нагрузки, которую тело почувствует за следующие 2 с (сглаженной за 0.5 с),
— на второй половине записи кольца, на ходу (> 1 м/с). Тело живёт запись, и посул учится вдоль неё с нуля (`carla_ring_0919`).
Прибор без бара: r посула против нагрузки впереди и скачок посула от тика к тику.

Мерено 09-27: один взгляд на миг r +0.841, скачок p50 0.024 · p90 0.260 (прямой взгляд прежде +0.703, 0.019 · 0.067).

    RT_SET=carla_ring_0919 PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/promise_probe.py      (~2 мин)
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_ring_0919")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils.recording import open_set  # noqa: E402


def main() -> int:
    from api.runtime import Runtime
    rec = open_set()
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = False                       # тело живёт запись: нормы и посул учатся
    times = rec.t[:rec.n]
    rows = []
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], frame_wide=fk["frame_wide"], depth_law=fk["law"],
                            dt=rec.dt, parvo=False)
        rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        vs = rt._video_stream
        law = vs._depth_law
        w = rt.vision.world
        if w is None or law is None:
            continue
        lf = w["load_far"]
        rows.append([times[i], float(vs.body.v), np.nan if lf is None else float(lf), abs(float(law["g_lat"]))])
    a = np.array(rows, dtype=float)
    k = max(1, int(round(0.5 / rec.dt)))
    sm = np.convolve(a[:, 3], np.ones(k) / k, mode="same")
    hor = int(round(2.0 / rec.dt))
    ahead = np.array([sm[j:j + hor].max() for j in range(len(sm))])
    judged = (a[:, 1] > 1.0) & (np.arange(len(a)) >= len(a) // 2)
    x = a[:, 2]
    ok = judged & np.isfinite(x)
    both = ok[1:] & ok[:-1]
    d = np.abs(np.diff(x))[both]
    print("=" * 96)
    print(f"{rec.name}: {len(a)} кадров · судимых (вторая половина, на ходу) {int(judged.sum())} · уроков посула "
          f"{rt._cerebellum.feet.promise.n} · посул известен {ok.sum() / max(judged.sum(), 1):.2f}")
    if ok.sum() >= 20:
        print(f"   посул против нагрузки впереди r {np.corrcoef(x[ok], ahead[ok])[0, 1]:+.3f} · скачок от тика к тику p50 "
              f"{np.median(d):.4f} · p90 {np.percentile(d, 90):.4f} (прибор без бара)")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    sys.exit(main())
