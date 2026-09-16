"""Общие примитивы органов, один закон на вопрос.

`Lived` — прожитая статистика и ширина «из ряда вон» по ней; `vertex` / `settle_vertex` — вершина ландшафта на
сетке; `downscaled` — ночное ослабление, читающее глубину; `Projector` — случайная проекция входа в N фаз."""
from __future__ import annotations

from collections import deque

import numpy as np

from core.phase_memory import adaptive_resonance_threshold


def downscaled(w, factor: float, floor: float):
    """Ночное ослабление, читающее глубину (Tononi SHY ⊕ системная консолидация): `w · factor^(1 / (1 + w/floor))` —
    свежее сыпется за пару ночей, глубокое теряет проценты (плоская экспонента стёрла бы и глубокие бассейны).
    Ниже `floor` — атрофия, это решает зовущий. Скаляр или массив."""
    a = np.asarray(w, dtype=float)
    out = a * float(factor) ** (1.0 / (1.0 + a / max(float(floor), 1e-9)))
    return float(out) if out.ndim == 0 else out


class Projector:
    """Случайная проекция входа в N фаз ∈ [0, 2π): единичная норма входа, `R @ e ~ N(0,1)`, tanh на размах
    (недомасштабированный вход сваливает все фазы в π). `R` — своя на каждую размерность входа (вещь и место
    чередуются каждый кадр), float32; последний вход кешируется (тот же вектор проецируется дважды за тик)."""

    __slots__ = ("n", "seed", "_Rs", "_key", "_val")

    def __init__(self, n: int, seed: int):
        self.n, self.seed = int(n), int(seed)
        self._Rs: dict = {}
        self._key = self._val = None

    def project(self, embedding) -> np.ndarray:
        e = np.asarray(embedding, dtype=np.float32)
        e = e / (np.linalg.norm(e) + 1e-9)
        R = self._Rs.get(e.shape[0])
        if R is None:
            R = np.random.default_rng(self.seed + 1).standard_normal((self.n, e.shape[0])).astype(np.float32)
            self._Rs[e.shape[0]] = R
        key = e.tobytes()
        if self._key == key:
            return self._val.copy()
        out = ((np.tanh(R @ e) + 1.0) * np.pi).astype(float)
        self._key, self._val = key, out
        return out.copy()


class Lived:
    """Прожитая статистика органа: история своих величин в окне СВОЕЙ единицы ⊕ ширина «из ряда вон» по ней ⊕
    перцентиль. `span` — сколько своей единицы помнится (секунды мира у глаза и тела, виды у места, входы у входов —
    единицу называет орган, и она одна живьём и на записи); `add(x, at)` — величина и её момент в той же единице
    (момент не убывает): всё старше `at − span` уходит. `min_n` — сколько нужно прожить, прежде чем ширина считается
    своей, `k` — во сколько разбросов «из ряда вон», `robust` — медиана ⊕ MAD против среднего ⊕ σ, `lower` — хвост
    снизу (шаг короче обычного) против хвоста сверху (невязка больше обычной). В историю входит вся прожитая величина,
    принятая и нет: ширина, знающая лишь принятое, сужается храповиком."""

    __slots__ = ("_h", "span", "min_n", "k", "robust", "lower")

    def __init__(self, span: float, min_n: int = 30, k: float = 2.0, robust: bool = True, lower: bool = False):
        self._h: deque = deque()                                   # (момент, величина)
        self.span = float(span)
        self.min_n, self.k, self.robust, self.lower = int(min_n), float(k), bool(robust), bool(lower)

    def add(self, x: float, at: float) -> None:
        at = float(at)
        self._h.append((at, float(x)))
        lo = at - self.span
        while self._h and self._h[0][0] <= lo:                     # старше окна — уходит
            self._h.popleft()

    def __len__(self) -> int:
        return len(self._h)

    @property
    def lived(self) -> bool:
        return len(self._h) >= self.min_n

    def values(self) -> np.ndarray:
        return np.asarray([x for _, x in self._h], dtype=float)

    def center(self) -> "float | None":
        """Типичное прожитое — медиана (`robust`) или среднее; None, пока не прожито."""
        if not self.lived:
            return None
        v = self.values()
        return float(np.median(v)) if self.robust else float(v.mean())

    def width(self) -> float:
        """Бар «из ряда вон» по своей истории: центр ± k·разброс; пока не прожито — +∞ (−∞ при `lower`): ничто не
        отвергается."""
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
        return [[float(t), float(x)] for t, x in self._h]

    def restore(self, pairs) -> None:
        self._h.clear()
        for t, x in (pairs or []):
            self._h.append((float(t), float(x)))


def parabola_vertex(l0: float, l1: float, l2: float) -> float:
    """Смещение вершины параболы через три равноотстоящие точки (−1, 0, +1) в долях шага; 0, если вершины между
    узлами нет (кривизна не отрицательна)."""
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


def settle_vertex(f, grid, scores, tol: float) -> float:
    """Оседание к вершине ландшафта от его пика на сетке: парабола через три лучших соседних отсчёта (сетка любая,
    шаг не обязан быть равным), её вершина — новый отсчёт `f`, и так, пока вершина не ляжет у отсчёта ближе `tol` или
    горб не кончится (пик на краю сетки, кривизна не отрицательна). Сколько отсчётов нужно — решает форма ландшафта."""
    xs = np.asarray(grid, dtype=float)
    ys = np.asarray(scores, dtype=float)
    while True:
        o = np.argsort(xs)
        xs, ys = xs[o], ys[o]
        j = int(np.argmax(ys))
        if j == 0 or j == xs.size - 1:
            return float(xs[j])
        x0, x1, x2 = xs[j - 1], xs[j], xs[j + 1]
        y0, y1, y2 = ys[j - 1], ys[j], ys[j + 1]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        if not a < 0.0:
            return float(x1)
        xv = float(np.clip(-b / (2.0 * a), x0, x2))
        if float(np.min(np.abs(xs - xv))) < tol:
            return xv
        xs = np.append(xs, xv)
        ys = np.append(ys, float(np.asarray(f(np.array([xv])))[0]))
