"""road_arcs_probe — СУДЬЯ РУК НА ЗАПИСИ, в единице потребителя: остаётся ли дуга, которую просит поле, на проезжей части.

Руки и глаз идут за одним чтением — ПУТЁМ, который зрение читает из набегания клеток поля (`Vision._way`: куда открыто в мере
прожитой настойчивости; спрос — дуга к хорде этого направления, 1/высота глаза, `world["ask"]`): глаз смотрит туда, руки ведут
к этой дуге колесо; судья переводит её в метры высотой глаза записи — метры знает прибор, не тело. Проба везёт холодное тело записью учителя через ЖИВОЙ тракт (руль говорит свою команду каждый кадр, но мир ему не
подчинён — запись) и на каждом кадре спрашивает ИСТИНУ КАРТЫ МИРА (`media/<запись>/arcs.npz`, пишет `scripts/map_truth.py`):
сколько метров дуга, которую просит поле, идёт по полосам движения — против дуги самого учителя и против прямой. Не
«повторяют ли руки кривизну учителя»: водитель держится в поле безопасной езды (Gibson & Crooks 1938), и судится, вписывается
ли дуга. Первый круг и дальше — порознь: поле от памяти мест не зависит, и круги должны сойтись.
`RA_WARM=<запись>` — тело сперва проживает ДРУГИЕ улицы (учителем той записи), память мест стирается, и первый круг
судимой записи отвечает на главный вопрос: ведёт ли вид там, где тело не возили (Игорь 09-18).

БАРЫ (пре-регистрация 09-20, дуги — до 30 м; кадры вне перекрёстков, ход > 2 м/с):
  ① в изгибах (|κ учителя| > 0.01 1/м) свободный ход по дуге рук не короче хода по ПРЯМОЙ в ≥ 80% кадров, и его медиана
    ≥ 0.8 медианы хода по дуге учителя — порознь для первого круга (ведёт вид) и для остального;
  ② на прямых (|κ учителя| < 0.003) дуга рук держит ≥ 0.9 хода учителя в ≥ 90% кадров — руки не портят прямую.

usage: [RA_WARM=carla_live_0917] — см. выше; сперва истина карты — PYTHONIOENCODING=utf-8 .venv-carla10/Scripts/python.exe scripts/map_truth.py carla_ring_0919
       затем судья      — PYTHONIOENCODING=utf-8 RT_SET=carla_ring_0919 .venv/Scripts/python.exe scripts/road_arcs_probe.py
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

SET = os.environ.get("RT_SET", "carla_ring_0919")
WARM = os.environ.get("RA_WARM", "")
CAP_M = 30.0


def feed(rt, rec, i) -> dict:
    """Кадр записи — через живой тракт, руль говорит свою команду."""
    fk = rec.feed_kwargs(i)
    rec.drive(rt._video_stream.body, i)
    rt.wheel.live_frame(False, 0.0, fk["law"], rec.dt, parvo=False)
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True,
                        frame_wide=fk["frame_wide"])
    tr = {}
    rt.wheel._motor_emit(tr)
    return tr


def main() -> int:
    rec = Recording(SET)
    ap = os.path.join(rec.dir, "arcs.npz")
    if not os.path.exists(ap):
        print(f"[SKIP] нет истины карты {ap} — сперва scripts/map_truth.py {SET} (окружение CARLA)")
        return 0
    arcs = np.load(ap)
    kap, lab, junc, body = arcs["kappas"], arcs["lab"], arcs["junc"], arcs["body"]
    at = {int(i): n for n, i in enumerate(arcs["idx"])}
    bad = (lab != 1) & ~((lab == 0) & junc)                       # «ничего» внутри перекрёстка — неизвестность, не край
    free = np.minimum(np.where(bad.any(axis=2), bad.argmax(axis=2), lab.shape[2]).astype(float), CAP_M)   # кадр × дуга, м

    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    rt._stream()
    if WARM:
        warm = Recording(WARM)
        for i in range(warm.n):
            feed(rt, warm, i)
        from process.place_floor import PlaceFloor
        rt.place = PlaceFloor(rt)                                  # мест тело не помнит; прожитое мышц и нормы мира остаются
        print(f"   тело прожило {WARM} ({warm.n * warm.dt:.0f} с учителя), память мест стёрта — судится {SET}", flush=True)
    lap = rec.poses[:, R.POSE_COLS.index("lap")]
    rows = []
    for i in range(rec.n):
        tr = feed(rt, rec, i)
        v = float(rec.poses[i, R._POSE_SPEED])
        if i not in at or v <= 2.0 or body[at[i], 0] > 0.5:
            continue
        n = at[i]
        kt = float(rec.poses[i, R._POSE_YAW_RATE]) / v
        f = free[n]
        ask = rt.vision.world["ask"] if rt.vision.world is not None else None
        if ask is None:
            continue                                               # поле ещё не прожито — спроса нет, судить нечего
        ask = float(ask) / float(rec.law_at(i)["eye_h"])          # 1/высота глаза → 1/м: метры — у прибора
        rows.append((float(lap[i]), kt, float(np.interp(ask, kap, f)), float(np.interp(kt, kap, f)),
                     float(np.interp(0.0, kap, f))))
    r = np.array(rows)
    if r.shape[0] < 200:
        print(f"   судимых кадров {r.shape[0]} — судить нечего")
        return 1
    first = r[:, 0] == r[:, 0].min()
    ok_all = True
    for name, m in (("первый круг — ведёт вид", first), ("дальше — тело как оно есть", ~first)):
        bd, st = m & (np.abs(r[:, 1]) > 0.01), m & (np.abs(r[:, 1]) < 0.003)
        if bd.sum() < 30 or st.sum() < 30:
            print(f"   {name}: изгибов {int(bd.sum())}, прямых {int(st.sum())} — мало кадров, не судится")
            continue
        b1 = float(np.mean(r[bd, 2] >= r[bd, 4]))
        b2 = float(np.median(r[bd, 2]) / max(np.median(r[bd, 3]), 1e-9))
        s1 = float(np.mean(r[st, 2] >= 0.9 * r[st, 3]))
        g = b1 >= 0.8 and b2 >= 0.8 and s1 >= 0.9
        ok_all &= g
        print(f"   {name}: ① в изгибах ({int(bd.sum())}) дуга поля не короче прямой {b1:.0%}, "
              f"медиана хода {np.median(r[bd, 2]):.0f} м против {np.median(r[bd, 3]):.0f} у учителя и {np.median(r[bd, 4]):.0f} по прямой "
              f"({b2:.2f}) · ② на прямых ({int(st.sum())}) держит ход учителя {s1:.0%} — {'PASS' if g else 'FAIL'}")
    print("PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
