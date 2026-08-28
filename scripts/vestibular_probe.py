"""СУДЬЯ ВЕСТИБУЛЯРНОГО ВХОДА — несёт ли он ЖИВУЮ величину, которой в поле ещё нет.

Вопрос НЕ «найдёт ли он пол»: пол субстрат обязан вывести сам из всего входа сразу, и ставить
здесь разметку «дорога/не дорога» значило бы вернуть детектор пола, только в шкуре судьи.
Вопрос органа к самому себе — двухчастный, и оба ответа без бара:

  ЖИВОЙ ЛИ      сколько КАЖДОЕ чтение вектора ходит на записи. Чтение, которое стои́т, — константа,
                и это надо сказать вслух, а не выдать за вход.
  СВОЙ ЛИ       есть ли эта величина у кого-нибудь ещё в поле. Если её уже несёт другой слот,
                новый слот — избыточность, а не орган.

⚠ ПЕРВАЯ РЕДАКЦИЯ ЭТОЙ ПРОБЫ СПРОСИЛА НЕ ТУ КОМПОНЕНТУ. Она мерила только МЕРИДИАН ощущаемого
низа и объявила канал мёртвым (уход 1.1° медианы). Между тем продольное ускорение на той же
записи ±7.9 м/с² — это 0.8 g, — и оно по построению лежит ВДОЛЬ ВЗГЛЯДА, то есть меридиан не
двигает вовсе. Величина была большая, а прибор смотрел в перпендикулярную ось.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vestibular_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402

from adapters.vestibular import felt_down, encode, VESTIBULAR_CHANNELS    # noqa: E402
from utils.recording import POSE_COLS                                     # noqa: E402

REC = "media/carla_full"
DT = 0.3                       # с между сохранёнными кадрами (FPS 10, CAPTURE_EVERY 3)

# Чем ЭТА величина уже представлена в поле. Пусто ⇒ слот несёт то, чего у субстрата не было.
ALREADY = {
    "down":  "ничем: тангаж и крен считались (`carla_host.horizon_frac`) и уходили в СДВИГ КАДРА",
    "surge": "ничем: `throttle` — это КОМАНДА, а не то, что вышло; их разность и есть невязка акта",
    "load":  "ничем: вес покоя, кочка и падение в поле не входили никогда",
    "turn":  "ничем: `body.yaw` живёт внутри тракта, своего слота у него нет",
}


def body(poses):
    """Тангаж · крен · ускорения · скорость поворота — всё из записанной позы, ничего не выдумано."""
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    pitch = np.radians(-poses[:, ci["pitch"]])
    roll = np.radians(poses[:, ci["roll"]])
    v = poses[:, ci["speed"]]
    yaw = np.unwrap(np.radians(poses[:, ci["yaw"]]))
    turn = np.gradient(yaw) / DT
    return pitch, roll, np.gradient(v) / DT, v * turn, turn


def main():
    P = np.load(f"{REC}/poses.npy")
    pitch, roll, a_fwd, a_lat, turn = body(P)
    ph = np.zeros((len(P), len(VESTIBULAR_CHANNELS)))
    gn = np.zeros_like(ph)
    for i in range(len(P)):
        ph[i], gn[i] = encode(pitch[i], roll[i], 0.0, a_fwd[i], a_lat[i], 0.0, turn[i])

    print("=" * 96)
    print(f"ЖИВОЙ ЛИ — {len(P)} кадров записи {REC}")
    print(f"  тело: тангаж ±{np.degrees(np.abs(pitch)).max():.1f}°  "
          f"крен ±{np.degrees(np.abs(roll)).max():.1f}°  "
          f"продольное ±{np.abs(a_fwd).max():.1f} м/с² ({np.abs(a_fwd).max()/9.81:.2f} g)  "
          f"боковое ±{np.abs(a_lat).max():.1f} м/с² ({np.abs(a_lat).max()/9.81:.2f} g)")
    print(f"{'канал':<8}{'размах фазы':>14}{'σ фазы':>10}{'доля тика':>12}   что несёт эту величину сегодня")
    for j, c in enumerate(VESTIBULAR_CHANNELS):
        a = np.unwrap(ph[:, j]) if c == "down" else ph[:, j]
        span = float(a.max() - a.min())
        moved = float((np.abs(np.diff(a)) > 0.02).mean())
        print(f"{c:<8}{span:>13.2f}р{a.std():>10.3f}{moved:>11.0%}   {ALREADY[c]}")
    print("-" * 96)
    d = np.degrees([abs(((np.angle(felt_down(pitch[i], roll[i], 0.0, a_fwd[i], a_lat[i], 0.0)[0])
                          + np.pi / 2) + np.pi) % (2 * np.pi) - np.pi) for i in range(len(P))])
    print(f"⊗ НАПРАВЛЕНИЕ на этой записи почти стои́т: уход низа от низа кадра медиана {np.median(d):.1f}°,"
          f" максимум {d.max():.1f}°.")
    print("  Причина не в органе: мир плоский, машина ползёт (боковое всего "
          f"{np.abs(a_lat).max()/9.81:.2f} g), а уклон, вираж и клевок при торможении в этой media "
          "не сняты. Живая величина здесь — `surge` и `load`, и они ходят на весь размах.")
    print("=" * 96)


if __name__ == "__main__":
    main()
