"""ПРИМИТИВЫ, ОДИН НА ВОПРОС (09-15, Игорь: «найти примитив или переписать проще… белиф одним классом и всё через него»).

Здесь живут законы, которые дом писал по три-четыре раза в разных органах:
  · `Lived` — «то же ли это, что я прожил»: история своих величин ⊕ ширина «из ряда вон» по ней (медиана ± k·MAD или
    среднее ± k·σ, `phase_memory.adaptive_resonance_threshold`) ⊕ перцентиль. Норма шага ямы, невязка глаза и отолитов,
    боковой предел педали, уверенность достройки, неожиданность шага мира — один класс, разные окна.
  · `vertex` — «где вершина ландшафта»: сетка кандидатов → счёт → argmax → уточнение параболой по трём точкам. Ход тела
    (`advance`), лаг мозжечка, окно поворота, диспаритет — одна функция; кому парабола вредна (диспаритет, мерено 09-09),
    тот зовёт без неё.
Ничего нового здесь не выводится: формулы взяты у органов слово в слово (тождество проверено на тех же входах)."""
from __future__ import annotations

from collections import deque

import numpy as np

from core.phase_memory import adaptive_resonance_threshold


class Lived:
    """Прожитая статистика органа. `window` — сколько последних величин помнится (учёт, не физика: окно в секундах
    тела задаёт орган), `min_n` — сколько нужно прожить, прежде чем ширина считается своей (та же мера, что у нормы
    шага места), `k` — во сколько разбросов «из ряда вон», `robust` — медиана ⊕ MAD против среднего ⊕ σ,
    `lower` — хвост снизу (шаг короче обычного) против хвоста сверху (невязка больше обычной).
    В историю входит ВСЯ прожитая величина, принятая и нет: ширина, знающая лишь принятое, сужается храповиком
    (мозжечок 09-15: 312 отказов из 470 на записи)."""

    __slots__ = ("_h", "min_n", "k", "robust", "lower")

    def __init__(self, window: int, min_n: int = 30, k: float = 2.0, robust: bool = True, lower: bool = False):
        self._h: deque = deque(maxlen=int(window))
        self.min_n, self.k, self.robust, self.lower = int(min_n), float(k), bool(robust), bool(lower)

    def add(self, x: float) -> None:
        self._h.append(float(x))

    def __len__(self) -> int:
        return len(self._h)

    @property
    def lived(self) -> bool:
        return len(self._h) >= self.min_n

    def values(self) -> np.ndarray:
        return np.asarray(self._h, dtype=float)

    def width(self) -> float:
        """Бар «из ряда вон» по своей истории: центр ± k·разброс; пока не прожито — +∞ сверху (ничто не отвергается),
        −∞ снизу (ничто не отвергается) — как у `adaptive_resonance_threshold` с полом."""
        if not self.lived:
            return float("-inf") if self.lower else float("inf")
        return adaptive_resonance_threshold(self.values(), sigma_k=self.k, min_samples=self.min_n,
                                            robust=self.robust, lower_tail=self.lower)

    def out_of_ordinary(self, x: float) -> bool:
        """`x` за прожитой шириной (сверху при `lower=False`, снизу при `lower=True`)."""
        w = self.width()
        return bool(x < w) if self.lower else bool(x > w)

    def percentile(self, q: float) -> "float | None":
        """Прожитый предел: q-й перцентиль истории; None, пока не прожито."""
        if not self.lived:
            return None
        return float(np.percentile(self.values(), q))

    def to_list(self) -> list:
        return [float(x) for x in self._h]

    def restore(self, xs) -> None:
        self._h.clear()
        for x in (xs or []):
            self._h.append(float(x))


def parabola_vertex(l0: float, l1: float, l2: float) -> float:
    """Смещение вершины параболы через три равноотстоящие точки (−1, 0, +1) в долях шага; 0, если вершины между
    узлами нет (кривизна не отрицательна). Ровно та формула, что стояла у хода тела и у лага мозжечка."""
    den = l0 - 2.0 * l1 + l2
    if not den < 0.0:
        return 0.0
    return float(np.clip(0.5 * (l0 - l2) / den, -1.0, 1.0))


def vertex(grid: np.ndarray, scores: np.ndarray, refine: bool = True) -> "tuple[float, float, int]":
    """Вершина ландшафта на сетке: (положение, счёт в вершине, индекс узла). Узел — argmax; с `refine` положение
    доуточняется параболой между соседями (сетка равномерная у соседей вершины — шаг берётся справа или слева)."""
    s = np.asarray(scores, dtype=float)
    g = np.asarray(grid, dtype=float)
    i = int(np.argmax(s))
    pos = float(g[i])
    if refine and 0 < i < s.size - 1:
        h = float(g[i + 1] - g[i])
        pos += parabola_vertex(float(s[i - 1]), float(s[i]), float(s[i + 1])) * h
    return pos, float(s[i]), i
