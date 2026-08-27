"""ЭФФЕРЕНТНАЯ КОПИЯ — предсказание вместо подавления.

Сегодня собственное движение глаза ГЛУШИТСЯ: `_saccading` роняет точность зрительного канала на
время скана, чтобы скачок фиксации не читался как «мир изменился». Это выключатель, а не механизм.
Настоящий ответ известен биологии и не требует обучения:

    ⭐ ЧТОБЫ ПРЕДСКАЗАТЬ СЛЕДСТВИЕ СВОЕЙ САККАДЫ, НАДО ПОСМОТРЕТЬ НА ТЕКУЩИЙ КАДР НОВЫМ ВЗГЛЯДОМ.

Для неподвижного мира это предсказание ТОЧНО, и стои́т оно один взгляд (кадр уже разложен). Остаток
против настоящего следующего кадра есть ровно то, что стои́т удивления: «что изменилось в мире, пока
я двигал глазами».

Меры (все — фазовая близость слота, 1.0 = совпало):
  ЗАСТЫВШИЙ МИР   тот же кадр, глаз двинулся. Предсказание обязано быть ТОЧНЫМ.
  ЖИВОЙ МИР       кадр сменился И глаз двинулся. Предсказание обязано быть ЛУЧШЕ прежнего.
  СОПЕРНИК        нынешний предиктор — прошлый слот КАК ЕСТЬ, без учёта акта.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/efference_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye, gaze_px                                     # noqa: E402
from core.phase_memory import phase_proximity                             # noqa: E402

REC = "media/carla_wide"
H, W = 576, 1024


def main():
    F = np.load(f"{REC}/frames.npy", mmap_mode="r")
    eye = Eye()
    rng = np.random.default_rng(7)
    rows = {"застывший мир": {"акт учтён": [], "соперник (прошлый слот)": []},
            "живой мир": {"акт учтён": [], "соперник (прошлый слот)": []}}
    for k in range(180):
        i = int(rng.integers(0, len(F) - 2))
        fr0 = eye.frames(np.asarray(F[i]))
        g0 = (rng.uniform(-.45, .45) * W * .5, rng.uniform(-.35, .35) * H * .5)
        g1 = (g0[0] + rng.uniform(-.3, .3) * W * .5, g0[1] + rng.uniform(-.25, .25) * H * .5)
        r0, r1 = gaze_px(g0[0], -g0[1], (H, W)), gaze_px(g1[0], -g1[1], (H, W))
        was, _ = eye.look(fr0, gaze=r0).slot                 # что видел ДО скачка
        # ⭐ ПРЕДСКАЗАНИЕ: тот же кадр, НОВЫЙ взгляд. Ни обучения, ни модели — своя же геометрия.
        pred, _ = eye.look(fr0, gaze=r1).slot
        for tag, j in (("застывший мир", i), ("живой мир", i + 1)):
            fr1 = fr0 if j == i else eye.frames(np.asarray(F[j]))
            got, _ = eye.look(fr1, gaze=r1).slot
            rows[tag]["акт учтён"].append(float(phase_proximity(got, pred)))
            rows[tag]["соперник (прошлый слот)"].append(float(phase_proximity(got, was)))
    print("=" * 76)
    print(f"ЭФФЕРЕНТНАЯ КОПИЯ — {180} саккад на живых кадрах, близость слота (1.0 = совпало)")
    print(f"{'':<18}{'акт УЧТЁН':>22}{'соперник: прошлый слот':>26}")
    for tag, d in rows.items():
        a = np.asarray(d["акт учтён"])
        b = np.asarray(d["соперник (прошлый слот)"])
        print(f"  {tag:<16}{a.mean():>14.4f} ±{a.std():.3f}{b.mean():>18.4f} ±{b.std():.3f}")
    a = np.asarray(rows["застывший мир"]["акт учтён"])
    g = np.asarray(rows["живой мир"]["акт учтён"])
    print("-" * 76)
    print(f"  ОСТАТОК, которым стои́т удивляться: застывший {1 - a.mean():.4f} · живой {1 - g.mean():.4f}")
    print("  ⇒ соперник даёт ОДНО И ТО ЖЕ в обоих случаях — он не различает «я двинулся» и «мир")
    print("    изменился» вовсе, оттого и понадобился выключатель. Предсказание различает.")
    print("=" * 76)


if __name__ == "__main__":
    main()
