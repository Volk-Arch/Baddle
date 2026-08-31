"""drive_truth_probe — ЧЕСТНАЯ ИСТИНА «КУДА ЕХАТЬ», И СУДЬЯ ЗДЕСЬ САМ ЕСТЬ ПРЕДМЕТ.

⭐ ПОВОД. Три прогона подряд разбились о ВЫДУМАННЫХ судей: соперник, который ехал прямо по прямой ·
разброс дороги −44° у съехавшей машины · центр дорожных пикселей, гулявший на −31° при `offroad`
False. Общее у всех трёх — судья строился ИЗ КАРТИНКИ, то есть из того же, чем живёт подсудимый.
⇒ истина берётся у ПОЗЫ: куда кузов реально приехал через `horizon_s` (`Recording.course_at`).
Картинка на этот факт не влияет никак.

Четыре чтения, и ни одно не про зрение — судится ТОЛЬКО судья:

  ⓐ НЕ ГУЛЯЕТ НА ПРЯМОЙ   на отрезках с малым |yaw_rate| курс обязан быть мал И УЗОК. Это
                          требование роадмапа дословно: «его число НЕ ГУЛЯЕТ на прямой».
  ⓑ ОТВЕЧАЕТ НА ПОВОРОТ   на отрезках с большим |yaw_rate| — велик. Мера обязана уметь ответить:
                          судья, ровный везде, не судья, а константа.
  ⓒ ЗНАК СВЕРЕН С МИРОМ   корреляция с ЗАПИСАННЫМ рулём — против СВОЕГО ЖЕ перемешанного нуля,
                          а не против выбранного мною бара. Знак поворота дом уже путал целым
                          днём, и объявлять его от себя нельзя — только спрашивать у мира.
  ⓓ ЗАДЕРЖКА ТЕЛА         рулят раньше, кузов отвечает позже. ⚠ Разрешение записи есть `FRAME_DT`
                          (0.3 с), и ответ быстрее него ею НЕ РАЗРЕШАЕТСЯ — это «мера не может
                          ответить», а не «задержки нет».

⚠⚠ ГОРИЗОНТ ПРИНАДЛЕЖИТ ВОПРОСУ, А НЕ СУДЬЕ, и выбирать его здесь НЕЛЬЗЯ. Первая редакция брала
тот, где отношение «поворот / прямая» наибольшее, — и это вырожденный критерий: отношение монотонно
падает с горизонтом, значит побеждает всегда КРАТЧАЙШИЙ, а на нём курс есть просто мгновенная
скорость поворота. Печатается ТАБЛИЦА, а величину называет потребитель (⑤) вместе с тем, зачем она
ему.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_truth_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from utils.recording import FRAME_DT, Recording                           # noqa: E402

HORIZONS = (0.6, 0.9, 1.2, 1.5, 2.1, 3.0, 4.5)


def main():
    rec = Recording("carla_full")
    p = np.asarray(rec.poses, dtype=float)
    yr = np.abs(p[:, 12])
    steer = p[:, 8]
    straight = yr < np.percentile(yr, 25)
    turning = yr > np.percentile(yr, 85)
    print("=" * 88)
    print(f"ЧЕСТНАЯ ИСТИНА «КУДА ЕХАТЬ» — запись carla_full, {len(p)} кадров по {FRAME_DT} с")
    print(f"{'горизонт':>9}{'м':>7}{'ПРЯМАЯ |курс| мед':>19}{'разброс':>10}"
          f"{'ПОВОРОТ |курс|':>16}{'во сколько':>12}{'corr с рулём':>14}")
    rows = []
    for hs in HORIZONS:
        c = np.array([rec.course_at(i, hs) if rec.course_at(i, hs) is not None else np.nan
                      for i in range(len(p))])
        ok = np.isfinite(c)
        s_, t_ = c[ok & straight], c[ok & turning]
        if s_.size < 20 or t_.size < 20:
            continue
        med_s, sp_s = float(np.median(np.abs(s_))), float(np.std(s_))
        med_t = float(np.median(np.abs(t_)))
        ratio = med_t / max(med_s, 1e-9)
        r = float(np.corrcoef(c[ok], steer[ok])[0, 1])
        dist = float(np.median(p[ok, 4])) * hs
        print(f"{hs:>8.1f}с{dist:>7.1f}{np.degrees(med_s):>16.2f}°{np.degrees(sp_s):>9.2f}°"
              f"{np.degrees(med_t):>15.2f}°{ratio:>11.1f}×{r:>14.3f}")
        rows.append((hs, ratio, med_s, sp_s, med_t, r))
    print("-" * 88)
    # ⊙ ДЛЯ ЧТЕНИЙ ⓒ ⓓ берётся СЕРЕДИНА таблицы, и это объявляется: горизонт судье не принадлежит.
    hs, ratio, med_s, sp_s, med_t, r = rows[len(rows) // 2]
    # ⓓ ЗАДЕРЖКА: рулят РАНЬШЕ, кузов отвечает ПОЗЖЕ. Соперник — «курс есть копия руля» (лаг 0).
    c = np.array([rec.course_at(i, hs) if rec.course_at(i, hs) is not None else np.nan
                  for i in range(len(p))])
    ok = np.isfinite(c)
    cc, ss = c[ok] - np.mean(c[ok]), steer[ok] - np.mean(steer[ok])
    lags = range(-6, 7)
    xc = [float(np.mean(cc[max(0, L):len(cc) + min(0, L)] * ss[max(0, -L):len(ss) + min(0, -L)]))
          / (np.std(cc) * np.std(ss)) for L in lags]
    lag = list(lags)[int(np.argmax(xc))]
    # ⊙ НОЛЬ КОРРЕЛЯЦИИ БЕРЁТСЯ У СВОИХ ЖЕ ДАННЫХ: та же пара, руль ПЕРЕМЕШАН. Бар, выбранный
    #   мною, был бы моим числом; перемешивание есть число записи.
    rng = np.random.default_rng(7)
    null = np.array([float(np.corrcoef(c[ok], rng.permutation(steer[ok]))[0, 1]) for _ in range(50)])
    print(f"ЧТЕНИЯ ⓒ ⓓ СНЯТЫ НА ГОРИЗОНТЕ {hs:.1f} с (середина таблицы; величина принадлежит ⑤)")
    print(f"  corr с рулём {r:+.3f} против перемешанного {null.mean():+.3f} ±{null.std():.3f}")
    print(f"  ЗАДЕРЖКА кузова: {lag:+d} кадров = {lag * FRAME_DT:+.2f} с (пик {max(xc):.3f}), "
          f"разрешение записи {FRAME_DT} с")
    print("-" * 88)
    print("ВЕРДИКТ ⓐ:", f"НЕ ГУЛЯЕТ — на прямой {np.degrees(med_s):.2f}° ±{np.degrees(sp_s):.2f}°"
          if np.degrees(sp_s) < 5.0 else f"⊗ ГУЛЯЕТ на прямой: ±{np.degrees(sp_s):.2f}°")
    print("ВЕРДИКТ ⓑ:", f"ОТВЕЧАЕТ — поворот против прямой {ratio:.1f}×"
          if ratio > 2.0 else f"⊗ мера ответить не может: {ratio:.1f}×")
    _n = 3.0 * float(null.std())
    print("ВЕРДИКТ ⓒ:", f"ЗНАК СВЕРЕН С МИРОМ — corr {r:+.3f} против перемешанного "
          f"{null.mean():+.3f} ±{null.std():.3f}" if r > _n else
          (f"⊗ ЗНАК ПЕРЕВЁРНУТ — corr {r:+.3f}" if r < -_n else
           f"⊗ с рулём не связан: {r:+.3f} в пределах перемешанного"))
    print("ВЕРДИКТ ⓓ:", f"КУЗОВ ОТВЕЧАЕТ ПОЗЖЕ на {lag * FRAME_DT:+.2f} с" if lag > 0 else
          (f"⊘ НЕ РАЗРЕШАЕТСЯ ЗАПИСЬЮ: пик на нуле, а её шаг {FRAME_DT} с — ответ тела быстрее "
           f"кадра" if lag == 0 else f"⊗ курс ОПЕРЕЖАЕТ руль на {-lag * FRAME_DT:.2f} с"))
    print("=" * 88)


if __name__ == "__main__":
    main()
