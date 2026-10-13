"""Сердце — интероцепция (островковая кора; Craig 2002): барорецепторы бьют пачкой на каждой систоле и молчат между ударами
(Critchley & Garfinkel 2015) — удар входит в среду мысли слабым афферентным входом на её полу (`BeliefCore.afferent`), без
зажима и без Хебба к содержимому: мысль, что тянет громче пола, его глушит; в тишине оно слышно — людям в тихой комнате
начинает слышаться сердце (Feinstein et al. 2018; Petzschner et al. 2019; Игорь 10-10: «в пустоте начинает искаться, за
что зацепиться: звук сердца, сама комната»). Ответ мозга на удар связан с «я» спонтанной мысли, не с её содержанием
(Babo-Rebelo, Richter & Tallon-Baudry 2016).
"""
from __future__ import annotations

import numpy as np

#: ритм сердца покоя, Гц (~60 ударов в минуту) и систола, с (~0.3 с) — константы тела
HEART_HZ = 1.0
SYSTOLE_S = 0.3
KEY = "тело:сердце"


class Heart:
    """Удары по часам мира: ключ мира держит дом (`Runtime.at`). Волна тела — своя, по сиду среды (`seed`, `n` фаз); первый
    удар — через период от часа `clock`."""

    def __init__(self, seed: int, n: int, clock: float):
        self.phases = np.random.default_rng(int(seed) + 1).uniform(0.0, 2.0 * np.pi, int(n))
        self.t_next = float(clock) + 1.0 / HEART_HZ

    def beat(self, bc) -> float:
        """Удар в свой час (среда `bc` прожита до него): следующий — через период от часа среды (после сна часы ушли вперёд —
        удары не догоняются). → час этого удара; систолу кладёт `systole`."""
        t0 = max(self.t_next, bc.lived_to)
        self.t_next = t0 + 1.0 / HEART_HZ
        return t0

    def systole(self, bc, t0: float) -> None:
        """Систола тянет подачу среды `bc` с `t0`."""
        bc.afferent(KEY, self.phases, t0, t0 + SYSTOLE_S, 1.0)
