"""road_novelty_probe — ЗНАКОМОСТЬ ДОРОГИ (роадмап 54): растёт ли новизна НАСТОЯЩЕГО вида, когда тело НА САМОМ ДЕЛЕ
уходит с прожитой дороги, — предпосылка руля «одна память знакомости ⊕ собственное качание рук лево-право».

Память знакомости мозжечка (`Cerebellum.novelty`: зернистый слой — редкое случайное расширение раскладки поверхностей
поля, активны сильнейшие ⊕ ослабление весов прожитых видов; 20 000 бит, видов не хранит) живёт, пока тело ВЕЗУТ (закон
источника `driven`), своя езда её не пишет. Проба везёт холодное тело записью ноги учителя (`RT_SET`), затем тем же
телом проживает запись СВОЕЙ ноги той же живой цепочки (`<RT_SET>_own`: `CL_DUMP` судьи) — память уже не пишется — и
сверяет новизну вида с ИСТИНОЙ ухода: боковой снос от пути учителя ⊕ ошибка курса против его курса там же, видимая на
8 м вперёд (ближняя точка двухточечной модели руля). Воображаемых видов нет — только настоящие.
БАР (пре-регистрация): корреляция новизны с уходом ≥ 0.7, пока тело в 4 м от пути учителя; на дороге (уход < 0.3 м)
медиана новизны ниже, чем в уходе 1…4 м, не меньше чем вдвое. Мерено 09-19 на черновике: r +0.93 (в 4 м: +0.84).
Родословная: грибовидное тело муравья и знакомость вида (Baddeley et al. 2012; Ardin et al. 2016), внутренний
осциллятор (Clement, Schwarz, Wystrach 2023), периринальная кора (Bogacz & Brown 2003).

usage: PYTHONIOENCODING=utf-8 RT_SET=carla_side_0919 .venv/Scripts/python.exe scripts/road_novelty_probe.py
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
from utils import recording as R  # noqa: E402
from utils.recording import Recording  # noqa: E402

SET = os.environ.get("RT_SET", "carla_side_0919")
NEAR_M, WITHIN_M = 8.0, 4.0


def feed(rt, rec, i, driven: bool) -> None:
    fk = rec.feed_kwargs(i)
    rec.drive(rt._video_stream.body, i)
    fk["law"]["driven"] = driven                              # чьи руки на руле — говорит источник; у записи — проба
    rt.wheel.live_frame(False, 0.0, fk["law"], rec.dt, parvo=False)
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True,
                        frame_wide=fk["frame_wide"])


def main() -> int:
    teach, own = Recording(SET), Recording(SET + "_own")
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    rt._stream()
    for i in range(teach.n):
        feed(rt, teach, i, True)
    cb = rt._cerebellum
    print(f"{SET}: учитель {teach.n * teach.dt:.0f} с — прожито видов {cb._views}, память заполнена на {1.0 - float(cb._ltd.mean()):.0%}, "
          f"обычная новизна на дороге {cb.novel_usual()}")
    T = teach.poses
    tx, ty, tyaw = T[:, 0], T[:, 1], np.radians(T[:, R._POSE_YAW])
    rows = []
    for i in range(own.n):
        feed(rt, own, i, False)
        n = rt.vision.world["novel"]
        x, y, yaw = own.poses[i, 0], own.poses[i, 1], np.radians(own.poses[i, R._POSE_YAW])
        j = int(np.argmin((tx - x) ** 2 + (ty - y) ** 2))
        dh = (yaw - tyaw[j] + np.pi) % (2.0 * np.pi) - np.pi
        lat = -(x - tx[j]) * np.sin(tyaw[j]) + (y - ty[j]) * np.cos(tyaw[j])
        rows.append((np.nan if n is None else n, abs(lat) + abs(dh) * NEAR_M, abs(lat), float(own.poses[i, R._POSE_SPEED])))
    r = np.array(rows)
    ok = np.isfinite(r[:, 0]) & (r[:, 2] < WITHIN_M) & (r[:, 3] > 1.0)
    if int(ok.sum()) < 100:
        print(f"   судимых кадров {int(ok.sum())} — судить нечего")
        return 1
    rr = float(np.corrcoef(r[ok, 0], r[ok, 1])[0, 1])
    on, off = ok & (r[:, 1] < 0.3), ok & (r[:, 1] > 1.0)
    n_on, n_off = float(np.median(r[on, 0])), float(np.median(r[off, 0]))
    g = rr >= 0.7 and n_off >= 2.0 * n_on
    print(f"   своя нога, {int(ok.sum())} кадров в {WITHIN_M:.0f} м от пути учителя: корреляция новизны с уходом {rr:+.2f} · медиана новизны на "
          f"дороге {n_on:.3f} ({int(on.sum())} кадров) против {n_off:.3f} в уходе 1…4 м ({int(off.sum())}) — {'PASS' if g else 'FAIL'} "
          f"(r ≥ 0.7 · вдвое)")
    print("PASS" if g else "FAIL")
    return 0 if g else 1


if __name__ == "__main__":
    sys.exit(main())
