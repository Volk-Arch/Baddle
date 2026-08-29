"""ПОРЯДОК РУЛЕНИЯ: КОМАНДА ЗАДАЁТ КРИВИЗНУ ИЛИ ЕЁ ПРОИЗВОДНУЮ?

⊙ ВОПРОС УЗЛА D. Кривизна однострочной формы не имеет (мерено), и стои́т гипотеза: если руление есть
УГЛОВАЯ ДИНАМИКА ВТОРОГО ПОРЯДКА (Fajen & Warren), то кривизна — ИНЕРЦИЯ этой динамики, а не
свойство среды, и отдельный механизм для неё не нужен вовсе.

## ЧТО У НАС ЕСТЬ

`aim` — потребная кривизна В ДОЛЯХ максимально достижимой (`-(2·x_mid/d²)/k_max`), то есть поле
отдаёт рулю СРАЗУ КРИВИЗНУ. Мир отвечает угловой скоростью `yaw_rate`, а кривизна пути есть
`κ = yaw_rate / v`.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ① ПЕРВЫЙ ПОРЯДОК — если команда ЗАДАЁТ кривизну, то `κ ≈ c·aim` в тот же миг, и остаток мал.
    Признак: доля объяснённой дисперсии κ одной командой велика, а задержка ~0.
  ② ВТОРОЙ ПОРЯДОК — если у руления есть ИНЕРЦИЯ, то команда правит ПРОИЗВОДНОЙ: `κ̇ ≈ b·(aim − κ̂)`.
    Признак: `κ̇` объясняется рассогласованием лучше, чем `κ` объясняется командой, и у отклика
    есть ЗАДЕРЖКА (лучшая корреляция при сдвиге на 1-3 тика, а не на 0).
  ③ РАЗВОД: печатается корреляция при сдвигах 0…4 тика для обеих форм. Побеждает та, у которой
    выше пик; если пик у ② и он на ненулевом сдвиге — кривизна ЕСТЬ инерция, и узел закрывается
    без стройки.
  ⚠ ЧЕСТНАЯ ГРАНИЦА: это НЕ подгонка модели Fajen-Warren целиком (там ещё член препятствий). Здесь
    проверяется ровно то, что решает узел: ПОРЯДОК системы. Подгонка с высоким R² ничего бы не
    доказала — она умеет описать и то, и другое.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/steering_order_gate.py
     SO_FRAMES (400) · SO_SEED (0) · SO_TRAFFIC (0.4)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("SO_FRAMES", 400))
SEED = int(os.environ.get("SO_SEED", 0))
TRAFFIC = float(os.environ.get("SO_TRAFFIC", 0.4))


def corr_at(a, b, lag):
    """corr(a[t], b[t+lag]) — отклик ПОЗЖЕ команды при lag > 0."""
    if lag > 0:
        a, b = a[:-lag], b[lag:]
    elif lag < 0:
        a, b = a[-lag:], b[:lag]
    if a.size < 20 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=TRAFFIC)
    aim, kap, spd = [], [], []
    try:
        for i in range(FRAMES):
            tr = rt.feed_video_frame(w.render(), frame_right=w.render_right(),
                                     depth_law=w.depth_law(), dt=0.06)
            m = tr.get("motor") or {}
            # ⊗ Стойка головы (`sway`) снесена не за отсутствие слота, а за отсутствие ЧИТАТЕЛЯ
            #   БАЗЫ: базу давала та же пара глаз, а стойку не читал ни один этаж. Кривизна руля
            #   к ней отношения не имеет — этот гейт спрашивает ПОРЯДОК команды, а не разнос пары.
            st = float(m.get("steer", 0.0))
            w.step(0.06, steer=st, throttle=float(m.get("throttle", 0.0)))
            f = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
            a = getattr(f, "aim", None) if f is not None else None
            v = max(float(w.speed), 0.5)
            if a is None or i < 20:
                continue
            aim.append(float(a))
            kap.append(float(w.yaw_rate) / v)          # кривизна пути, 1/м
            spd.append(v)
    finally:
        try:
            w.close()
        except Exception:
            pass

    a = np.asarray(aim); k = np.asarray(kap)
    if a.size < 60:
        print("МАЛО ТИКОВ — читать нечего"); return 1
    kd = np.diff(k, prepend=k[0]) / 0.06                # κ̇

    print("=" * 88)
    print(f"ПОРЯДОК РУЛЕНИЯ · сид {SEED} · трафик {TRAFFIC} · тиков {a.size} · "
          f"скорость медиана {np.median(spd):.1f} м/с")
    print(f"  размах команды |aim| медиана {np.median(np.abs(a)):.3f} · "
          f"кривизна |κ| медиана {np.median(np.abs(k)):.4f} 1/м")
    print("\n  сдвиг   ① команда → КРИВИЗНА    ② команда → ПРОИЗВОДНАЯ кривизны")
    best = {"1": (-9, 0.0), "2": (-9, 0.0)}
    for lag in range(0, 5):
        c1, c2 = corr_at(a, k, lag), corr_at(a, kd, lag)
        for nm, c in (("1", c1), ("2", c2)):
            if np.isfinite(c) and abs(c) > abs(best[nm][1]):
                best[nm] = (lag, c)
        print(f"   {lag:3} тика      {c1:+.3f}                  {c2:+.3f}")
    l1, c1 = best["1"]; l2, c2 = best["2"]
    print(f"\n  ① пик {c1:+.3f} на сдвиге {l1}   ② пик {c2:+.3f} на сдвиге {l2}")
    if abs(c1) >= abs(c2):
        print("  ⇒ ПЕРВЫЙ ПОРЯДОК: команда задаёт саму КРИВИЗНУ, инерции в контуре нет.")
        print("    Кривизна как ИНЕРЦИЯ угловой динамики нашим рулением НЕ подтверждается —")
        print("    у нас она приходит командой, и Fajen-Warren описывал бы другой контур.")
    else:
        print("  ⇒ ВТОРОЙ ПОРЯДОК: команда правит ПРОИЗВОДНОЙ кривизны ⇒ кривизна ЕСТЬ инерция,")
        print("    отдельный механизм для неё не нужен (узел D закрывается без стройки).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
