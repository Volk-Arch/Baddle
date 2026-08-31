"""priming_reach_probe — доживает ли нисходящее ожидание до зрелого субстрата.

Найдено 07-29 на `BeliefCore`: `mu·sin(target−θ)` делится на `scale` = 1/len(nodes), хотя это ОДИН
член, а не сумма по узлам ⇒ прайор ИСПАРЯЕТСЯ С ОПЫТОМ (при полной тяге поле сдвигается на 0.873 рад
при 5 узлах и на 0.026 при 200). У `BeliefCore` продакшен-потребителей этого члена не было.

⚠⚠ А у ЗРЕНИЯ они есть: `VisionConcepts.recognize(expect=, mu=)` — прайминг «жду увидеть X», через
который завязаны предвидение («вещь за поворотом правит газ ДО контакта»), именование предмета и
чтение. И `VisionConcepts._settle` вызывает ТОТ ЖЕ `BeliefCore._settle`.

⚠⚠⚠ И проба, которая этот прайминг сторожит (`predictive_vision_probe`), тестирует ЗАГЛУШКУ:
`_FakeConcepts` со своим `recognize`, где прайор реализован как `sims[expect] + mu*0.5`. Настоящего
органа она не касается вовсе — то есть охраняется тестом, который НЕ МОЖЕТ ПРОВАЛИТЬСЯ.

Здесь меряется САМ орган и ровно то, что обещает докстринг: «на неоднозначном перцепте тяга склоняет
settle к ожидаемому; на чётком — восходящее побеждает». Оба утверждения проверяются как функция от
ЧИСЛА ВЫУЧЕННЫХ КОНЦЕПТОВ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/priming_reach_probe.py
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

DIM = 64


def build(n_extra: int, rng):
    """Два целевых концепта ⊕ `n_extra` посторонних — растим ЯДРО, не задачу."""
    # ⊙ ОРГАН ЗДЕСЬ БЫЛ ЛИШЬ ПОДСТАВКОЙ «посадить N понятий»: спрашивается ПРАЙОР, который живёт
    #   в самом `belief_core._settle`. `vision_concepts` снесён 08-31, и ядро берётся напрямую —
    #   вопрос пробы от этого не меняется ни на бит.
    from core.belief_core import BeliefCore
    vc = BeliefCore(n_units=256)
    a, b = rng.normal(size=DIM), rng.normal(size=DIM)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    vc.plant_belief("кот", a, weight=1.0 + float(np.log(6)))   # глубина ямы ∝ числу встреч
    vc.plant_belief("пёс", b, weight=1.0 + float(np.log(6)))
    for i in range(n_extra):
        v = rng.normal(size=DIM)
        vc.plant_belief(f"x{i}", v / np.linalg.norm(v), weight=1.0 + float(np.log(6)))
    return vc, a, b


def main():
    print(f"{'концептов':<12}{'неоднозначное':>16}{'с ожиданием':>14}{'чёткое+чужое ожид.':>22}")
    rows = []
    for n_extra in (0, 8, 30, 100):
        rng = np.random.default_rng(7)
        vc, a, b = build(n_extra, rng)
        amb = (a + b)
        amb = amb / np.linalg.norm(amb)          # ровно между двумя — восходящему решить нечем
        bare, _ = vc.recognize(vc._project(amb))
        primed, _ = vc.recognize(vc._project(amb), expect="кот", mu=0.7)
        # …и обратная половина контракта: ЧЁТКИЙ перцепт обязан переспорить ожидание
        clear, _ = vc.recognize(vc._project(b), expect="кот", mu=0.9)
        rows.append((len(vc.concepts()), bare, primed, clear))
        print(f"{len(vc.concepts()):<12}{str(bare):>16}{str(primed):>14}{str(clear):>22}")
    print()
    # ⊙ Прайминг ЖИВ на данном размере ядра, если ожидание меняет ответ на неоднозначном
    # (bare ≠ primed или bare is None) и НЕ ломает чёткий (clear == «пёс»).
    alive = [r[0] for r in rows if r[2] == "кот" and r[1] != "кот"]
    broke = [r[0] for r in rows if r[3] != "пёс"]
    print(f"→ ожидание СКЛОНЯЕТ неоднозначное при размере ядра: {alive or 'НИ ПРИ КАКОМ'}")
    print(f"→ ожидание ЛОМАЕТ чёткое при: {broke or 'ни при каком (контракт цел)'}")
    if alive and max(alive) < rows[-1][0]:
        print(f"⚠ прайминг ГАСНЕТ с ростом ядра: работает до {max(alive)} концептов,"
              f" молчит при {rows[-1][0]} — та же арифметика, что у `BeliefCore` (÷ len(nodes))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
