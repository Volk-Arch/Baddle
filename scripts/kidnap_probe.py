"""kidnap_probe — знает ли субстрат, что он НЕ ЗНАЕТ, где он.

Рамка Игоря 07-29: «представим, меня похитили и я очутился в другом месте незнакомом» — и вторая,
про два кода: «если три дают близкое к 100 и геометрия тоже 100, вместе они дают ту самую
УВЕРЕННОСТЬ, которая есть у человека».

⊙ У субстрата этой величины нет: `conf` — буквально константа 0.6, а «насколько я знаю» как вход НЕ
НАЙДЕНА (отвергнуты замером: разброс команд — циркулярен · разброс исходов — одинаков в обоих мирах ·
сходство вспомненного — вырождено 0.993 · знание маршрута — ровно 0.000).
⊙⊙ Кандидат, которого там не было: СОГЛАСИЕ ДВУХ НЕЗАВИСИМЫХ КОДОВ места — геометрия сцены
(`_scene_focus`, PPA-природа) и временнóй контекст вещей («что ⊕ как давно»). Ни один не участвует в
построении другого, значит согласие не циркулярно.

⚠⚠ И ДВА КАПКАНА, в оба из которых первая версия попала (Igor: «а ты уверен, что обе записи не в
одном городе? и поэтому он частично узнал»):
  ① «ЧУЖАЯ» ЗАПИСЬ ОКАЗАЛАСЬ ТЕМ ЖЕ МАРШРУТОМ. `carla_route` лежит в 0.6 м (медиана) от домашних поз,
     100% кадров ближе 3 м — никакого похищения, субстрат узнавал то, что ВИДЕЛ, и правильно. Поэтому
     «чужое» здесь берётся по ПОЗАМ (`carla_wander`: медиана 39.9 м, 45% кадров дальше 50 м), а кадры
     делятся на РЕАЛЬНО далёкие и близкие — эталон судит запись, а не узнавание.
  ② РАСХОЖДЕНИЕ В ШАГАХ МЕРИТ НЕ ТО. Одно место, посещённое на четырёх кругах, даёт снимки в сотнях
     шагов друг от друга, так что «354 шага» могли означать «оба указали на ЭТО место, но на разные
     проезды». Честная мерка — РАССТОЯНИЕ МЕЖДУ ОТВЕТАМИ В МЕТРАХ.

⊙ И почему это нельзя проверить дома: там носитель не ошибается ВООБЩЕ (0.4 м, 0% хвоста), а величину
нельзя валидировать против исхода, который не варьируется.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/kidnap_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

HOME = os.path.join(_ROOT, "media", "carla_drive_route")
AWAY = os.path.join(_ROOT, "media", "carla_wander")


def main():
    from api.runtime import Runtime

    for d in (HOME, AWAY):
        if not os.path.exists(os.path.join(d, "frames.npy")):
            print(f"  [SKIP] нет записи {d}")
            return 1
    hf = np.load(os.path.join(HOME, "frames.npy"), mmap_mode="r")
    hd = np.load(os.path.join(HOME, "depths.npy"), mmap_mode="r")
    hp = np.load(os.path.join(HOME, "poses.npy"))
    af = np.load(os.path.join(AWAY, "frames.npy"), mmap_mode="r")
    ad = np.load(os.path.join(AWAY, "depths.npy"), mmap_mode="r")
    ap = np.load(os.path.join(AWAY, "poses.npy"))
    n_home = min(int(os.environ.get("N_HOME", 900)), len(hf), len(hp))
    n_away = min(int(os.environ.get("N_AWAY", 400)), len(af), len(ap))

    rt = Runtime(auto_load=False)
    step_pose: dict = {}          # шаг носителя → поза, на которой он лёг (обе записи)
    rows = []                     # (далеко ли ПО ПРАВДЕ, сходство, расхождение в МЕТРАХ)

    def feed(fr, dp, pose, truth_far):
        f = np.asarray(fr, dtype=float)
        rt.see_place(f)
        rt.see_object(f, depth=np.asarray(dp, dtype=float))
        st = int(getattr(rt, "_place_step", 0))
        if st and st not in step_pose:
            step_pose[st] = pose
        g, o = getattr(rt, "_place_here", None), getattr(rt, "_place_here_obj", None)
        if g is None or o is None or truth_far is None:
            return
        pg, po = step_pose.get(int(round(g[0]))), step_pose.get(int(round(o[0])))
        if pg is None or po is None:
            return
        rows.append((truth_far, float(g[1]), float(np.hypot(*(pg - po)))))

    print(f"ДОМА: {n_home} кадров {os.path.basename(HOME)}")
    for i in range(n_home):
        feed(hf[i], hd[i], hp[i, :2], 0.0 if i > n_home * 0.6 else None)

    # …и «ПОХИЩЕНИЕ»: кадры делятся по ПРАВДЕ — как далеко эта поза от всего, что субстрат видел.
    home_xy = hp[:n_home, :2]
    far = np.sqrt(((ap[:n_away, None, :2] - home_xy[None, :, :]) ** 2).sum(-1)).min(1)
    print(f"ЧУЖОЕ: {n_away} кадров {os.path.basename(AWAY)} · дальше 50 м от дома: {(far > 50).mean():.0%}")
    for i in range(n_away):
        feed(af[i], ad[i], ap[i, :2], float(far[i]))

    r = np.asarray(rows, dtype=float)
    print("\n" + f"{'':<28}{'сходство':>10}{'расх., м':>11}{'n':>7}")
    out = {}
    for nm, sel in (("дома (знакомое)", r[:, 0] == 0.0),
                    ("чужое, но БЛИЗКО (<50 м)", (r[:, 0] > 0) & (r[:, 0] <= 50)),
                    ("чужое ДАЛЕКО (>50 м)", r[:, 0] > 50)):
        g = r[sel]
        if len(g) >= 20:
            out[nm] = (float(np.median(g[:, 1])), float(np.median(g[:, 2])))
            print(f"{nm:<28}{out[nm][0]:>10.3f}{out[nm][1]:>11.1f}{len(g):>7}")
    print()
    h, fq = out.get("дома (знакомое)"), out.get("чужое ДАЛЕКО (>50 м)")
    if h and fq:
        print(f"→ узнавание {'ЧЕСТНО падает на незнакомом' if fq[0] < 0.85 * h[0] else 'НЕ падает — субстрат «узнаёт» то, чего не видел'}"
              f"  ({h[0]:.3f} → {fq[0]:.3f})")
        print(f"→ расхождение {'РАСТЁТ — согласие двух кодов годится как уверенность' if fq[1] > 2 * h[1] else 'НЕ растёт — согласие уверенностью не работает'}"
              f"  ({h[1]:.1f} м → {fq[1]:.1f} м)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
