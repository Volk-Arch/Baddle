"""head_bench — голова-тело и семь операций звена на известном теле: держит ли закон звена то, что обещает (секунды, без мира).

Стенд — не судья органа на мире: он спрашивает, делают ли закон мышцы (`process/muscle`) и законы звеньев руля
(`process/wheel`: `posture` · `release` · `_trial` · `_try` · `_feel_joint` · `_posture_lessons` · `_load_ctx` ·
`_live_start`) то, что обещают, на теле, чьи числа известны. Голова — та же физика, что у живого хоста
(`process/carla_host.Head`); ноги — простая продольная модель (разгон K·газ·(1 − v/V) минус качение). Звенья — настоящие
(`Cerebellum`, `Wheel` на заглушке дома: у заглушки есть только тело, ход и взгляд). Бары названы ДО прогона (09-23):

  ⓐ физика: расслабленная шея (тяг нет), боковой бросок 1.9 м/с² → через 2 с голова наклонена наружу на −TILT_LOAD·1.9
     (≈ −4.0°) ±10%; поворот не тронут.
  ⓑ ⑦ проба: свежие шея и наклон, тело стоит, никто не везёт → ответ прожит (`gain()`) не позже 10 с мира; усиление шеи
     0.75…1.1 × NECK_RATE, наклона 0.3…1.1 × NECK_RATE (упругость шеи тянет его вниз), лаг ≤ 0.3 с.
  ⓒ ⑥ ③ держит: пять изгибов (бросок 0 → 1.9 → 0 м/с², ~6 с каждый; дуга рук ведёт бросок на 0.3 с) → на пятом наклон
     во всём изгибе не больше половины пассивного (≤ 2.0°), и через 1 с после выхода голова в 0.5° от оси туловища.
  ⓓ ④ упор: покой поворота за упором (1.5 рад при упоре 1.2) → голова в упоре, тяга в упор гаснет до ≤ 0.1 не позже 2 с
     упора; покой повернул на −0.5 рад → голова приходит к −0.5 ±0.05 рад не позже пяти петель звена (5·e²·лаг шеи).
  ⓔ ⑦ проба ног: свежие ноги, впереди свободно → ответ газу прожит не позже 10 с; усиление 0.6…1.2 × K; тело прокатилось
     не дальше 15 м.

Код выхода — вердикт.
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/head_bench_probe.py
"""
import math
import os
import sys
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import NECK_MAX_RAD, NECK_RATE_RAD_S, TILT_LOAD, Head  # noqa: E402
from process.cerebellum import Cerebellum  # noqa: E402
from process.wheel import Wheel  # noqa: E402

DT = 0.05                  # тик мира живого судьи, с
V_BODY = 8.0               # ход тела в изгибах стенда, м/с — ход учителя на кольце
LEAD_S = 0.3               # насколько дуга, которую просят руки, опережает бросок, что тело почувствует
K_FEET, V_FEET, ROLL = 3.0, 20.0, 0.15    # ноги стенда: разгон на единицу газа, м/с²; предел хода, м/с; качение, м/с²

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def body(going=None, cb=None):
    """Заглушка дома: мозжечок и руль настоящие; у дома есть тело (ход), взгляд (куда уходит путь) и мир глаза (свободно).
    `cb` — прожитый мозжечок того же тела (одни часы); без него — свежий, с прожитым привычным диапазоном глаза."""
    fresh = cb is None
    rt = SimpleNamespace(_cerebellum=Cerebellum() if fresh else cb,
                         _video_stream=SimpleNamespace(body=SimpleNamespace(v=float(V_BODY))),
                         gaze=SimpleNamespace(_going=going if going is not None else (lambda: None)),
                         vision=SimpleNamespace(world={"free": float("inf")}))
    if fresh:
        for _ in range(40):
            rt._cerebellum.feel_eye(0.26, False)              # у живого тела привычный диапазон глаза прожит (~15°)
    wheel = Wheel(rt)
    return rt, wheel


def law_of(head):
    return {"neck": head.yaw, "tilt": head.tilt, "neck_rate": NECK_RATE_RAD_S, "tilt_rate": NECK_RATE_RAD_S,
            "eye_h": 1.5, "nose": 1.0}


def tick(rt, wheel, head, a_lat, a_ahead, gas_asked=0.0, driven=False):
    """Один тонкий тик порядком живого: тело прожило кадр (пары и долг звеньев позы, уроки нагрузки) → акт звеньев позы и
    чья проба → голова сделала шаг мира."""
    cb = rt._cerebellum
    cb.tick(DT)
    wheel._dt = DT
    wheel._neck_was = wheel._feel_joint(cb.neck, head.yaw, wheel._neck_was, wheel._motor_neck, wheel._neck_intent, False, DT)
    wheel._tilt_was = wheel._feel_joint(cb.tilt, head.tilt, wheel._tilt_was, wheel._motor_tilt, wheel._tilt_intent, False, DT)
    wheel._posture_lessons(cb, DT)
    law = {**law_of(head), "g_lat": float(a_lat), "driven": bool(driven)}
    ctx = wheel._load_ctx(law, float(a_ahead) / (V_BODY * V_BODY))
    wheel._motor_neck = wheel._neck(law, ctx, DT)
    wheel._motor_tilt = wheel._tilt(law, ctx, DT)
    wheel._try(wheel._trial(law, gas_asked), 0.0, gas_asked, 0.0)
    head.step(wheel._motor_neck, wheel._motor_tilt, a_lat, DT)


def bend(t0, t):
    """Бросок одного изгиба стенда: подъём за 1 с, 4 с держится, спуск за 1 с."""
    u = t - t0
    if u < 0.0 or u > 6.0:
        return 0.0
    return 1.9 * min(1.0, u, max(0.0, 6.0 - u))


def main() -> int:
    print("ⓐ физика головы — расслабленная шея под боковым броском")
    h = Head()
    for _ in range(int(2.0 / DT)):
        h.step(0.0, 0.0, 1.9, DT)
    want = -TILT_LOAD * 1.9
    check("наклон наружу через 2 с = −TILT_LOAD·1.9 ±10%", abs(h.tilt - want) <= 0.1 * abs(want),
          f"{math.degrees(h.tilt):+.2f}° при {math.degrees(want):+.2f}°")
    check("поворот головы не тронут", h.yaw == 0.0, f"{h.yaw:+.4f}")

    print("ⓑ ⑦ проба шеи и наклона — стоя, никто не везёт")
    rt, wheel = body()
    head = Head()
    cb = rt._cerebellum
    lived = {"neck": None, "tilt": None}
    t = 0.0
    while t < 20.0 and None in lived.values():
        tick(rt, wheel, head, 0.0, 0.0)
        t += DT
        for k in lived:
            if lived[k] is None and getattr(cb, k).gain() is not None:
                lived[k] = t
    g_n, g_t = cb.neck.gain(), cb.tilt.gain()
    check("шея прожила ответ пробой ≤ 10 с", lived["neck"] is not None and lived["neck"] <= 10.0, f"за {lived['neck']} с")
    check("наклон прожил ответ пробой ≤ 10 с", lived["tilt"] is not None and lived["tilt"] <= 10.0, f"за {lived['tilt']} с")
    check("усиление шеи 0.75…1.1 × NECK_RATE", g_n is not None and 0.75 <= g_n / NECK_RATE_RAD_S <= 1.1,
          f"{g_n} (лаг {cb.neck.lag:.2f} с)")
    check("усиление наклона 0.3…1.1 × NECK_RATE", g_t is not None and 0.3 <= g_t / NECK_RATE_RAD_S <= 1.1,
          f"{g_t} (лаг {cb.tilt.lag:.2f} с)")
    check("лаги ≤ 0.3 с", cb.neck.lag <= 0.3 and cb.tilt.lag <= 0.3, f"шея {cb.neck.lag:.2f} · наклон {cb.tilt.lag:.2f}")
    print(f"   ⊙ проба кончилась: пробует {wheel._trying}; голова {math.degrees(head.yaw):+.1f}° · {math.degrees(head.tilt):+.1f}°")

    print("ⓒ ⑥ ③ держит голову в изгибах — пять изгибов подряд")
    peaks, after = [], []
    for b in range(5):
        t0 = t + 1.0
        seen, rel = 0.0, None
        while t < t0 + 8.0:
            tick(rt, wheel, head, bend(t0, t), bend(t0, t + LEAD_S), gas_asked=1.0)   # тело едет: ноги просят газ
            t += DT
            if t0 <= t <= t0 + 6.0:
                seen = max(seen, abs(head.tilt))
            if rel is None and t >= t0 + 7.0:
                rel = abs(head.tilt)
        peaks.append(math.degrees(seen))
        after.append(math.degrees(rel))
        print(f"   изгиб {b + 1}: наклон в изгибе до {peaks[-1]:.2f}°, через 1 с после выхода {after[-1]:.2f}° "
              f"(ждёт нагрузку: {cb.tilt.expect(np.array([1.9, 1.9]))})")
    passive = abs(math.degrees(TILT_LOAD * 1.9))
    check("на пятом изгибе наклон ≤ половины пассивного", peaks[-1] <= 0.5 * passive,
          f"{peaks[-1]:.2f}° при пассивном {passive:.2f}°")
    check("через 1 с после выхода голова в 0.5° от оси", after[-1] <= 0.5, f"{after[-1]:.2f}°")

    print("ⓓ ④ упор шеи — долг отпускает тягу в упор, в другую сторону шея тянет свободно")
    target = {"body": 1.5}
    rt2, wheel2 = body(going=lambda: (target["body"] - head2.yaw, -0.1, 1.0), cb=cb)   # то же тело, прожитые пробой звенья
    head2 = Head()
    cb2 = rt2._cerebellum
    t2, at_stop, released = 0.0, None, None
    while t2 < 12.0:
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        t2 += DT
        if at_stop is None and abs(head2.yaw) >= NECK_MAX_RAD:
            at_stop = t2
        if at_stop is not None and released is None and abs(wheel2._motor_neck) <= 0.1:
            released = t2 - at_stop
        if released is not None and t2 - at_stop > released + 1.0:
            break
    check("голова дошла до упора", at_stop is not None, f"за {at_stop} с")
    check("тяга в упор гаснет ≤ 2 с упора", released is not None and released <= 2.0,
          f"за {released} с, долг {cb2.neck.debt:.2f} рад")
    target["body"] = -0.5
    back = None
    for i in range(int(6.0 / DT)):
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        if back is None and abs(head2.yaw + 0.5) <= 0.05:
            back = (i + 1) * DT
    loops = 5.0 * math.e * math.e * max(cb2.neck.lag, DT)
    check("путь повернул — голова пришла к −0.5 рад не позже пяти петель звена", back is not None and back <= loops,
          f"за {back} с при {loops:.1f} с, голова {head2.yaw:+.3f}")

    print("ⓔ ⑦ проба ног — толчки газа из покоя, впереди свободно")
    rt3, wheel3 = body()
    cb3 = rt3._cerebellum
    v = x = 0.0
    pedal, lived_f, t3 = 0.0, None, 0.0
    while t3 < 20.0 and lived_f is None:
        a = K_FEET * max(0.0, pedal) * (1.0 - v / V_FEET) - (ROLL if v > 0.0 else 0.0) + (8.0 * min(0.0, pedal) if v > 0.0 else 0.0)
        cb3.tick(DT)
        rt3._video_stream.body.v = v
        wheel3._live_start(cb3, {"throttle": pedal, "g_lon": a, "eye_h": 1.5, "nose": 1.0}, DT, False)
        wheel3._try(wheel3._trial({"eye_h": 1.5, "nose": 1.0}, 0.0), 0.0, 0.0, 0.0)
        pedal = wheel3._motor_throttle
        v = max(0.0, v + a * DT)
        x += v * DT
        t3 += DT
        if cb3.feet.gain() is not None:
            lived_f = t3
    g_f = cb3.feet.gain()
    check("ноги прожили ответ газу пробой ≤ 10 с", lived_f is not None and lived_f <= 10.0, f"за {lived_f} с")
    check("усиление ног 0.6…1.2 × K", g_f is not None and 0.6 <= g_f / K_FEET <= 1.2, f"{g_f} (лаг {cb3.feet.lag:.2f} с)")
    check("тело прокатилось ≤ 15 м", x <= 15.0, f"{x:.1f} м, ход {v:.1f} м/с")

    ok = all(OK)
    print(f"\nВЕРДИКТ: {'PASS' if ok else 'FAIL'} ({sum(OK)}/{len(OK)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
