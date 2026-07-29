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

⚠ И почему это НЕ проверить на знакомой записи: там носитель не ошибается ВООБЩЕ (0.4 м медианы, 0%
хвоста, 100% в пределах 10 м), а величину нельзя валидировать против исхода, который не варьируется —
на знакомом маршруте расхождение «предсказало» 0.4 против 0.3 м, то есть ничего. Проверять надо ТАМ,
ГДЕ СУБСТРАТ ДОЛЖЕН ПОТЕРЯТЬСЯ.

Проба: наполняем след ОДНОЙ записью, затем подсовываем ДРУГУЮ (другой заезд — «похищение») и смотрим,
падает ли уверенность. Контроль — те же величины на ЗНАКОМЫХ кадрах той же сессии.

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
AWAY = os.path.join(_ROOT, "media", "carla_route")


def main():
    from api.runtime import Runtime

    for d in (HOME, AWAY):
        if not os.path.exists(os.path.join(d, "frames.npy")):
            print(f"  [SKIP] нет записи {d}")
            return 1
    hf = np.load(os.path.join(HOME, "frames.npy"), mmap_mode="r")
    hd = np.load(os.path.join(HOME, "depths.npy"), mmap_mode="r")
    af = np.load(os.path.join(AWAY, "frames.npy"), mmap_mode="r")
    ad = np.load(os.path.join(AWAY, "depths.npy"), mmap_mode="r")
    n_home = min(int(os.environ.get("N_HOME", 900)), len(hf))
    n_away = min(int(os.environ.get("N_AWAY", 200)), len(af))

    rt = Runtime(auto_load=False)

    def feed(fr, dp):
        f = np.asarray(fr, dtype=float)
        rt.see_place(f)
        rt.see_object(f, depth=np.asarray(dp, dtype=float))
        return (getattr(rt, "_place_here", None), getattr(rt, "_place_agree", None))

    print(f"ДОМА: {n_home} кадров записи {os.path.basename(HOME)}")
    home_sim, home_ag = [], []
    for i in range(n_home):
        here, ag = feed(hf[i], hd[i])
        if i > n_home * 0.6:                      # вторая половина — уже знакомая местность
            if here is not None:
                home_sim.append(float(here[1]))
            if ag is not None:
                home_ag.append(float(ag))

    print(f"ПОХИЩЕНИЕ: {n_away} кадров ДРУГОГО заезда ({os.path.basename(AWAY)})")
    away_sim, away_ag = [], []
    for i in range(n_away):
        here, ag = feed(af[i], ad[i])
        if here is not None:
            away_sim.append(float(here[1]))
        if ag is not None:
            away_ag.append(float(ag))

    print(f"\n{'':<26}{'дома':>10}{'похищен':>12}")
    rows = []
    for nm, h, a in (("сходство с вспомненным", home_sim, away_sim),
                     ("расхождение кодов, шагов", home_ag, away_ag)):
        if len(h) >= 20 and len(a) >= 20:
            mh, ma = float(np.median(h)), float(np.median(a))
            rows.append((nm, mh, ma))
            print(f"{nm:<26}{mh:>10.3f}{ma:>12.3f}")
    print()
    # ⚠ Знает ли он, что не знает — это ДВА разных вопроса, и оба нужны:
    #   · упало ли СХОДСТВО (узнавание честно говорит «не похоже ни на что»);
    #   · выросло ли РАСХОЖДЕНИЕ (два кода перестали указывать на один момент).
    for nm, mh, ma in rows:
        if "сходство" in nm:
            print(f"→ узнавание {'ЧЕСТНО падает на незнакомом' if ma < 0.85 * mh else 'НЕ падает — субстрат «узнаёт» то, чего не видел'}")
        else:
            print(f"→ расхождение {'РАСТЁТ на незнакомом — согласие годится как уверенность' if ma > 1.5 * mh else 'НЕ растёт — согласие уверенностью не работает'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
