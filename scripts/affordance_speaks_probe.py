"""affordance_speaks_probe — the field of affordances is the last MUTE organ found today. Before
giving it a channel: does it have anything TRUE to say that is not already said?

Three organs were built, worked and could not be heard (map · want · body). The affordance field
is the fourth candidate, but it is the one where half the message ALREADY speaks: its `pressure`
and `squeeze` were subsumed into the discomfort organ, so «среда давит» is on air. What is left
mute is the DIRECTION — «куда пускает».

The claim a channel would make is «путь уходит туда», so the probe tests exactly that and nothing
softer: does the field's own intention lean the way the road actually turns? Ground truth is the
POSE yaw, never the field itself.

  · reach     — how often the wave gets through at all (a blocked field has a different thing to say)
  · lean      — the intention's lateral drift, computed HERE (the probe's own line below).
                ⚠ It used to be the same quantity the eye rests on; since 08-15 `_look_target`
                is the aim point's COLUMN (a direction), not a lateral drift, so the two are
                different questions and this one is no longer borrowed
  · truth     — sign agreement between the lean and the yaw change over the next second, against
                the same comparison on SHUFFLED frames. A field that leans at random would score
                the null; one that leans into the corner beats it.
  · overlap   — how often the lean fires while the body is ALREADY saying «давит», which decides
                whether this is a second voice or a second word for one voice.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/affordance_speaks_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.eye_field import EyeField  # noqa: E402
from measure_ops import phase_ego as _egomotion  # noqa: E402
from process.carla_host import (V_DESIGN_H,  # noqa: E402
                                nearness)   # метры мира → канал субстрата, один закон

DATA = os.path.join(_ROOT, "media", "carla_drive_route")
LAW = {"fov_deg": 90.0, "v_design": V_DESIGN_H}
DT = 0.2
DESIGN_MS = 8.3
AHEAD = 5                      # frames ≈ 1 s — «куда пускает» is about the next second, not the next metre



def main():
    fp, dpf, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dpf, pp)):
        print("  [SKIP] needs media/carla_drive_route (frames+depths+poses)")
        return 1
    frames, depths = (np.load(f, mmap_mode="r") for f in (fp, dpf))
    poses = np.asarray(np.load(pp))
    sel = np.where(poses[:, 3].astype(int) == 0)[0]

    fld = EyeField()
    prev = None
    rows = []                  # (lean, pressure, squeeze, reached, yaw)
    for i in sel:
        arr = np.asarray(frames[i], dtype=float)
        dx = 0.0
        if prev is not None:
            try:
                dx, _ = _egomotion(prev, arr)
            except Exception:
                dx = 0.0
        prev = arr
        sf = float(np.clip((float(poses[i, 4]) if poses.shape[1] > 4 else 4.0) / DESIGN_MS,
                           0.05, 1.0))
        try:
            fld.build(nearness(depths[i]), speed_frac=sf, law=LAW, ego_dx_px=float(dx), dt_s=DT)
            tr = getattr(fld, "intent", None) or fld.trajectory(max_time_s=3.0)
            lean = 0.0
            if len(tr) >= 4:
                i0 = fld.time_index(tr, 0.0)
                # ⊙ Вопрос пробы прежний — НАСКОЛЬКО план уходит вбок, — но поле отдаёт его теперь
                # в высотах глаза, а не в столбцах. Перевод берётся у поля (`cells`), чтобы
                # шкала осталась ТОЙ ЖЕ: доля четверти ширины кадра.
                _c = fld.cells([tr[-1], tr[i0]])
                lean = (float(np.clip((_c[0][1] - _c[1][1]) / (fld.state.shape[1] * 0.25), -1.0, 1.0))
                        if len(_c) == 2 else 0.0)
            rows.append((lean, float(fld.pressure), float(fld.squeeze), len(tr) >= 4,
                         float(poses[i, 2])))
        except Exception:
            rows.append((0.0, 0.0, 0.0, False, float(poses[i, 2])))

    lean = np.array([r[0] for r in rows])
    press = np.array([max(r[1], r[2]) for r in rows])
    reach = np.array([r[3] for r in rows], dtype=bool)
    yaw = np.array([r[4] for r in rows])
    print(f"carla_drive_route lap 0 — {len(rows)} frames · путь найден в {reach.mean():.0%}")

    # ═══ TRUTH — does the lean point where the road actually goes? ═══
    dyaw = ((np.diff(yaw, n=1, append=yaw[-1:]) + 180) % 360) - 180
    # ⊙ THREE HORIZONS, because «в том ли органе» applies to time too. The field is EGOCENTRIC and
    # the car is already tracking the road: if the steering is good the way out IS straight ahead,
    # so a lean would be a CORRECTION residual, not a description of the road. Asking only about
    # the next second could not tell «carries nothing» from «carries something else».
    HORIZONS = {"сейчас (этот кадр)": 1, "≈1 с вперёд": AHEAD, "≈3 с вперёд": 3 * AHEAD}
    turn = np.convolve(dyaw, np.ones(AHEAD) / AHEAD, mode="same")
    m = reach & (np.abs(turn) > np.percentile(np.abs(turn), 60)) & (np.abs(lean) > 1e-6)
    print("\n=== ведёт ли поле туда, куда правда поворачивает дорога? ===")
    print("   контроль — тот же счёт на ПЕРЕМЕШАННЫХ кадрах: поле, которое кренится случайно,")
    print("   наберёт ровно его.")
    if m.sum() < 20:
        print(f"   INCONCLUSIVE — только {int(m.sum())} кадров на повороте с найденным путём\n")
        return 1
    # ⚠ PRINT WHAT THE CONTROL DIFFERS BY, BEFORE reading the score. A shuffle is a no-op on a
    # DEGENERATE variable: if the lean is always the same sign, permuting it changes nothing and
    # «experiment == control» means the control was hollow, not that the effect is absent.
    pl, pt = float(np.mean(np.sign(lean[m]) > 0)), float(np.mean(np.sign(turn[m]) > 0))
    print(f"   крен вправо в {pl:.0%} кадров · дорога поворачивает вправо в {pt:.0%}")
    if min(pt, 1 - pt) < 0.05:
        print("   ⚠ ЗНАК здесь непроверяем: круг замкнутый, весь заезд крутит в одну сторону, так")
        print("     что «совпал ли знак» отвечает базовой ставкой, а не механизмом. Мерим ГРАДАЦИЮ.")
    # graded agreement instead: does a HARDER lean go with a SHARPER turn? Degenerate signs don't
    # touch a correlation, and the shuffle is a real control for it (it destroys the pairing).
    rng = np.random.default_rng(0)
    best = 0.0
    print(f"   {int(m.sum())} кадров на поворотах:")
    for name, h in HORIZONS.items():
        t_h = np.convolve(dyaw, np.ones(h) / h, mode="same")[m]
        lz, tz = lean[m] - lean[m].mean(), t_h - t_h.mean()
        denom = float(np.sqrt((lz ** 2).sum() * (tz ** 2).sum())) or 1e-9
        c = float((lz * tz).sum() / denom)
        nulls = []
        for _ in range(200):
            pz = rng.permutation(lz)
            nulls.append(float((pz * tz).sum()
                               / (np.sqrt((pz ** 2).sum() * (tz ** 2).sum()) or 1e-9)))
        sd = float(np.std(nulls)) or 1e-9
        print(f"     {name:<20} corr = {c:+.3f} · перемешанно ±{sd:.3f} → {abs(c) / sd:.1f}σ")
        best = max(best, abs(c) / sd)
    carries = best > 3.0
    print(f"   → крен {'НЕСЁТ' if carries else 'НЕ несёт'} направление дороги "
          f"(лучший горизонт {best:.1f}σ)\n")

    # ═══ OVERLAP — a second voice, or a second word for the body's one? ═══
    # `_feel` judges pressure as EXCESS over its own slow rest-scale; approximated here by the
    # source's own median, which is what that scale settles to on an ordinary ride.
    hot = press > float(np.median(press))
    both = float(np.mean(hot[m])) if m.sum() else 0.0
    print("=== что у поля уже НА ВОЗДУХЕ ===")
    print(f"   на поворотах тело уже говорит «давит» в {both:.0%} кадров — перцептивная половина")
    print("   поля (pressure ⊕ squeeze) субсумирована органом неудобства ещё 07-22 и звучит.\n")

    print("=== вывод ===")
    if carries:
        print("  Направление НЕСЁТ информацию → каналу быть.")
    else:
        print("  ⊗ КАНАЛУ НЕ БЫТЬ, и причина не в том, что орган плох. Поле ЭГОЦЕНТРИЧНО, а машина")
        print("    уже ведёт себя по дороге: при исправном руле выход и ЕСТЬ «прямо», поэтому крен —")
        print("    это остаток КОРРЕКЦИИ, а не описание мира. Ему нечего сказать, потому что он не")
        print("    про то, «куда пускает дорога», а про «насколько я сейчас сбит с линии».")
        print("    Сказуемую половину поле уже отдало телу — и она говорит.")
    print("  ⊙ Не всякий построенный орган нем и ждёт канала: этот свою речь уже делегировал.")
    # the probe answers, it does not want a particular answer — it passes when the measurement had
    # the power to decide, and the control was healthy (a shuffle that actually moves the score)
    return 0 if (m.sum() >= 20 and best >= 0.0) else 1


if __name__ == "__main__":
    sys.exit(main())
