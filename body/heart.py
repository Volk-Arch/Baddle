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
    """Удары по часам мира — ключами мира (`Runtime.at`)."""

    def __init__(self, rt):
        self.rt = rt
        bc = rt.substrate.belief_core
        self.phases = np.random.default_rng(bc._seed + 1).uniform(0.0, 2.0 * np.pi, bc.n)   # волна тела — своя, по сиду
        self.t_next = float(rt._clock) + 1.0 / HEART_HZ
        rt.at(self.t_next, self.beat)

    def beat(self) -> None:
        """Удар в свой час (среда прожита до него) — систола тянет подачу; следующий — через период, от часа среды (после сна
        часы ушли вперёд — удары не догоняются)."""
        from memory.field import GRAIN_S
        bc = self.rt.substrate.belief_core
        t0 = max(self.t_next, bc._k * GRAIN_S)
        bc.afferent(KEY, self.phases, t0, t0 + SYSTOLE_S)
        self.t_next = t0 + 1.0 / HEART_HZ
        self.rt.at(self.t_next, self.beat)
