"""bare_modes_probe — НУЖНЫ ЛИ КОРЕ СЫРЫЕ МОДЫ, И МОЖЕТ ЛИ ЭТОТ ВОПРОС СЕГОДНЯ ПОЛУЧИТЬ ОТВЕТ.

⭐ ПОВОД (Игорь 08-31): «в кортикальные слоты не приходят голые моды?» Приходят: 27 каналов из 191
(форма 24 ⊕ цвет 3) несут `slot_phases` стоячего поля — энергию полосы по секторам азимута, прямым
чтением, без всякого оседания. Это величина этажа НАПРАВЛЕНИЯ, положенная в поле, где единица есть
ПОНЯТИЕ, — ровно тот шов, на котором дом уже ловил себя. И заводились они, когда «что это» до коры
не доходило вовсе; с 08-31 доходит слотом ВЕРЫ, значит вопрос впервые можно ЗАДАТЬ.

⚠⚠⚠ И ОТВЕТ НА НЕГО СЕГОДНЯ — «СПРОСИТЬ НЕЧЕМ», ЧТО НЕ ТО ЖЕ САМОЕ, ЧТО «НЕ НУЖНЫ». Первая
редакция этой пробы судила СОСТОЯНИЕМ КОРЫ (её 64 фазы после тика) и напечатала было, что
заглушение зрения запаса не роняет. Прибор проверен канарейкой — и вердикт был бы записан на
сломанном судье:

    ⓐ базовый запас (разные места против того же места)   +0.0024 ±0.0105 на 16 местах
                                                          +0.0260         на 8   ⇒ гуляет БОЛЬШЕ себя
    ⓑ КАНАРЕЙКА: из ОДНОГО состояния, ОДИН шаг
         тот же вход дважды      0.1578      ⇐ соперник, который обязан быть НУЛ�ём
         два РАЗНЫХ входа        0.1163      ⇐ и он МЕНЬШЕ соперника
         за 5 шагов оба ≈ 0.5, то есть случайны по кругу

⇒ **СОСТОЯНИЕ РЕЗОНАТОРА НЕ ЕСТЬ НОСИТЕЛЬ «ЧТО ПЕРЕДО МНОЙ», И ЭТО НЕ ДЕФЕКТ, А ЕГО УСТРОЙСТВО.**
`belief_core` пишет прямо: резонатор есть ГЛОБАЛЬНАЯ КОГЕРЕНЦИЯ МОМЕНТА (вспышка, «собралось ли
поле»), а «global field ≠ specifics». Содержание живёт в belief. Спрашивать у него, какое место
перед глазом, — та же ошибка уровня, что спрашивать личность у стоячего поля.

⊘ **ЧЕМ ЭТОТ ВОПРОС БУДЕТ ОТВЕЧЕН.** 27 каналов кормят СВЯЗЫВАНИЕ: STDP в `W_in` вяжет «при таком
виде такой акт дал такой исход». Значит судить надо ИСХОДОМ — а его нет: руль есть чистый
Орнштейн-Уленбек, петля восприятие → действие разомкнута (роадмап ⑤), и дом это уже мерил —
собственный акт несёт о следующем виде прибавку R² **+0.0002**. Связывать нечего, поэтому и цену
модов измерить нечем. ⇒ **гейт станет отвечающим, когда закроется ⑤, и не раньше.**

Проба оставлена ровно затем, чтобы этот вопрос не был закрыт ложным отрицанием: она ПЕЧАТАЕТ
канарейку первой и отказывается судить, пока та красна.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/bare_modes_probe.py
        BMP_PLACES=16 — сколько мест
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

N_PLACES = int(os.environ.get("BMP_PLACES", "16"))
GAP = 60          # кадров между местами — чтобы это были РАЗНЫЕ места, а не один вид
START = 300


def spread(x, y) -> float:
    """РАСХОЖДЕНИЕ ДВУХ ФАЗОВЫХ СОСТОЯНИЙ ∈ [0,1]. 0.5 = случайные по кругу."""
    return float((1.0 - np.cos(np.asarray(x) - np.asarray(y))).mean() / 2.0)


def _look(rt, rec, i):
    kw = rec.feed_kwargs(i)
    rt.feed_visual_field(np.asarray(rec.frame(i)), n_fixations=3,
                         frame_right=kw.get("frame_right"), frame_wide=kw.get("frame_wide"))
    rt.tick()


def canary() -> bool:
    """МОЖЕТ ЛИ СУДЬЯ ОТВЕТИТЬ. Из ОДНОГО состояния: тот же вход дважды обязан дать НОЛЬ, и он
    обязан быть МЕНЬШЕ, чем два разных входа. Иначе всё, что напечатано ниже, есть шум."""
    from api.runtime import Runtime
    from utils.recording import Recording
    rt, rec = Runtime(), Recording("carla_full")
    cr = rt.substrate.cortical_resonator
    chans = []
    for i in (START, START + 600):
        _look(rt, rec, i)
        chans.append((np.asarray(rt._cortical_channels, dtype=float).copy(),
                      np.asarray(rt._cortical_gain * rt._channel_precision, dtype=float).copy()))
    base = np.asarray(cr.phases, dtype=float).copy()

    def drive(ch, g, steps):
        cr.phases = base.copy()
        for _ in range(steps):
            cr.step(ch, g)
        return np.asarray(cr.phases, dtype=float).copy()

    (cA, gA), (cB, gB) = chans
    print(f"КАНАРЕЙКА — отвечает ли состояние коры на ВХОД (входы различаются на "
          f"{spread(cA, cB):.4f})")
    print(f"{'шагов':>7}{'два РАЗНЫХ входа':>20}{'тот же вход ДВАЖДЫ':>22}   соперник обязан быть НУЛЁМ")
    ok = True
    for steps in (1, 5, 20):
        ab, aa = spread(drive(cA, gA, steps), drive(cB, gB, steps)), \
                 spread(drive(cA, gA, steps), drive(cA, gA, steps))
        if not (aa < 0.5 * ab):
            ok = False
        print(f"{steps:>7}{ab:>20.5f}{aa:>22.5f}   {'✓' if aa < 0.5 * ab else '⊗'}")
    print(f"⇒ {'судья отвечает' if ok else 'СУДЬЯ ОТВЕТИТЬ НЕ МОЖЕТ: тот же вход расходится не меньше разных'}\n")
    return ok


def run(mute) -> tuple:
    """Один прогон: две черёды по одним и тем же местам. `mute` — какие каналы заглушить."""
    from api.runtime import Runtime
    from utils.recording import Recording
    rt, rec = Runtime(), Recording("carla_full")
    cr = rt.substrate.cortical_resonator
    _orig = cr.step

    def _muted(phases, gain=None):
        g = np.ones(cr.n_channels) if gain is None else np.asarray(gain, dtype=float).copy()
        if mute is not None:
            g[mute] = 0.0
        return _orig(phases, g)
    cr.step = _muted

    states = []
    for _pass in range(2):
        for k in range(N_PLACES):
            _look(rt, rec, START + k * GAP)
            states.append(np.asarray(cr.phases, dtype=float).copy())
    same = np.asarray([spread(states[k], states[N_PLACES + k]) for k in range(N_PLACES)])
    diff = np.asarray([spread(states[a], states[N_PLACES + b])
                       for a in range(N_PLACES) for b in range(N_PLACES) if a != b])
    return same, diff


def main():
    from api.runtime import Runtime
    print("=" * 84)
    alive = canary()

    rt0 = Runtime()
    vis = list(range(*rt0.CORTICAL_VISUAL_SLOTS)) + list(range(*rt0.CORTICAL_CHROMATIC_SLOTS))
    bel = list(range(*rt0.CORTICAL_BELIEF_SLOTS))
    rest = [i for i in range(rt0.substrate.cortical_resonator.n_channels) if i not in set(vis)]
    rnd = list(np.random.default_rng(7).choice(rest, size=len(vis), replace=False))
    del rt0

    print(f"ЗАПАС СОСТОЯНИЯ КОРЫ — {N_PLACES} мест, каждое предъявлено ДВАЖДЫ (время выровнено)")
    print(f"{'заглушено':<34}{'РАЗНЫЕ места':>14}{'ТО ЖЕ место':>14}{'запас':>18}")
    for tag, mute in (("ничего — тракт как есть", None),
                      (f"ЗРЕНИЕ: форма ⊕ цвет ({len(vis)} кан)", vis),
                      (f"ВЕРА ({len(bel)} кан) — контроль ШИРЕ", bel),
                      (f"{len(rnd)} СЛУЧАЙНЫХ незрительных", rnd)):
        same, diff = run(mute)
        gap = float(diff.mean() - same.mean())
        se = float(np.hypot(diff.std() / np.sqrt(diff.size), same.std() / np.sqrt(same.size)))
        print(f"{tag:<34}{diff.mean():>14.4f}{same.mean():>14.4f}{gap:>+11.4f} ±{se:.4f}")
    print("-" * 84)
    print("ВЕРДИКТ:", "МОЖНО СУДИТЬ — читай числа выше" if alive else
          "⊘ ВОПРОС НЕ ОТВЕЧАЕТСЯ СЕГОДНЯ. Состояние резонатора есть ГЛОБАЛЬНАЯ КОГЕРЕНЦИЯ\n"
          "         МОМЕНТА, а не носитель «что передо мной» («global field ≠ specifics»,\n"
          "         `belief_core`). 27 каналов кормят СВЯЗЫВАНИЕ, и судить их надо ИСХОДОМ —\n"
          "         а исхода нет, пока руль есть Орнштейн-Уленбек (роадмап ⑤; акт несёт о\n"
          "         следующем виде +0.0002). Гейт станет отвечающим, когда закроется ⑤.")
    print("=" * 84)


if __name__ == "__main__":
    main()
