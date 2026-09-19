"""road_side_probe — ПАМЯТЬ СТОРОН (роадмап 54): возвращает ли сигнал знакомости голову к дороге там, где тело не
возили, — живым трактом, без памяти места, на прямых и ВНУТРИ изгибов.

Изгиб и ошибка курса не вычисляются: мозжечок проживает ВИД. Зернистый слой (редкое случайное расширение раскладки
поверхностей поля, активны сильнейшие) ⊕ две памяти сторон: вид, каким он был бы при голове, повёрнутой влево от дороги,
ослабляет веса своих зернистых клеток в левой памяти, вправо — в правой (`Cerebellum.live_view`; поворачивает вид само
поле, `InnerEye._turned` по своей популяции углов `turns`). Учитель не ошибается — ошибку тело воображает. Сигнал рук —
новизна вида для правой памяти минус для левой (`Cerebellum.side` → `Vision.world["side"]` → `Wheel._road`). Память —
веса фиксированного размера (2 × 20 000 бит), видов она не хранит. Родословная: грибовидное тело муравья (Baddeley et
al. 2012; Ardin et al. 2016), латерализованные памяти (Wystrach et al. 2020), машинка Antcar (Nat. Commun. 2025),
периринальная кора (Bogacz & Brown 2003).

Проба везёт холодное тело записью кольца (`carla_ring_0919`), память живёт первые `LIVE_S` секунд, дальше заморожена —
судится участок, которого она не проживала: вид каждого судимого кадра поворачивается полем на известный δ (углы, которых
память не воображала), и сигнал обязан вернуть голову.
БАР (пре-регистрация): знак сигнала против δ ≥ 90% при |δ| ≥ 3° — на прямых (|κ| < 0.002) и в изгибах (|κ| > 0.01)
порознь; на прямой при δ = 0 медиана |сигнала| не выше трети среднего |сигнала| при |δ| = 9°.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/road_side_probe.py   [RT_SET · LIVE_S]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from api.runtime import Runtime  # noqa: E402
from process.cerebellum import Cerebellum  # noqa: E402
from utils import recording as R  # noqa: E402
from utils.recording import Recording  # noqa: E402

SET = os.environ.get("RT_SET", "carla_ring_0919")
LIVE_S = float(os.environ.get("LIVE_S", 90.0))
TEST = np.radians([-15.0, -9.0, -3.0, 0.0, 3.0, 9.0, 15.0])
BEND, STRAIGHT = 0.01, 0.002


def main() -> int:
    rec = Recording(SET)
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    rt._stream()
    cb = rt._cerebellum
    seen = {}
    _side, _live = Cerebellum.side, Cerebellum.live_view

    def side(self, view):                                    # вид этого шага мира — судье, чтение — как есть
        seen["view"] = view
        return _side(self, view)

    Cerebellum.side = side
    rows = []
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        rec.drive(rt._video_stream.body, i)
        rt.wheel.live_frame(False, 0.0, fk.get("law"), rec.dt, parvo=False)
        if i * rec.dt >= LIVE_S:
            Cerebellum.live_view = lambda self, pairs: None  # память заморожена: дальше — непрожитое
        seen.clear()
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=rec.dt,
                            parvo=True, frame_wide=fk.get("frame_wide"))
        if i * rec.dt >= LIVE_S and "view" in seen and i % 3 == 0:
            fld = rt.vision.field()
            for d in TEST:
                s = _side(cb, fld._turned(seen["view"], float(d), keep=False))
                if s is not None:
                    rows.append((i, float(d), s))
    Cerebellum.side, Cerebellum.live_view = _side, _live
    P = rec.poses
    x, y, v = P[:, 0], P[:, 1], P[:, R._POSE_SPEED]
    yaw = np.unwrap(np.radians(P[:, R._POSE_YAW]))
    path = np.cumsum(np.hypot(np.gradient(x), np.gradient(y)))
    h = max(1, int(round(0.5 / rec.dt)))
    kt = np.full(rec.n, np.nan)
    for i in range(h, rec.n - h):
        d = path[i + h] - path[i - h]
        if d > 1.0:
            kt[i] = (yaw[i + h] - yaw[i - h]) / d
    r = np.array(rows)
    if len(r) < 100:
        print(f"{SET}: судимых чтений {len(r)} — судить нечего")
        return 1
    k = kt[r[:, 0].astype(int)]
    fill = 1.0 - float(cb._ltd.mean())
    print(f"{SET}: память жила {LIVE_S:.0f} с ({cb._views} видов, заполнена на {fill:.0%}, {cb._ltd.size // 8 // 1024} кБ) · судится "
          f"непрожитое: {len(r) // len(TEST)} кадров × {len(TEST)} воображаемых углов")
    ok = True
    for tag, m in (("на прямых", np.abs(k) < STRAIGHT), ("В ИЗГИБАХ", np.abs(k) > BEND)):
        q = r[m & (v[r[:, 0].astype(int)] > 3.0)]
        if len(q) < 50:
            print(f"   {tag}: чтений {len(q)} — мало")
            ok = False
            continue
        nz = np.abs(q[:, 1]) >= np.radians(3.0) - 1e-9
        sign = float((np.sign(q[nz, 2]) == -np.sign(q[nz, 1])).mean())
        rr = float(np.corrcoef(q[:, 2], -q[:, 1])[0, 1])
        curve = " · ".join(f"{np.degrees(d):+.0f}°→{q[np.isclose(q[:, 1], d), 2].mean():+.2f}" for d in TEST)
        at0 = float(np.median(np.abs(q[np.isclose(q[:, 1], 0.0), 2])))
        at9 = float(np.mean(np.abs(q[np.isclose(np.abs(q[:, 1]), np.radians(9.0)), 2])))
        g = sign >= 0.9 and (tag != "на прямых" or at0 <= at9 / 3.0)
        ok = ok and g
        print(f"   {tag}: сигнал возвращает голову в {sign:.0%} воображаемых ошибок · r {rr:+.2f} · при δ = 0 медиана |сигнала| "
              f"{at0:.3f} против {at9:.3f} при |δ| = 9° · {curve} — {'PASS' if g else 'FAIL'}")
    print(f"   мозжечок: обычный |сигнал сторон| {cb.side_usual()} · боковой предел {cb.lateral_limit()} м/с²")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
