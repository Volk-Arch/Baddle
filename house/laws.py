"""Законы дома — один закон на вопрос, общий всем органам: постоянные, бар «из ряда вон» (над мигом и над прожитым —
`Lived`), забывание тела (`forget`), смысл прочтённого (`Meaning`). Ночи среди них нет: сон — часы для синапсов среды
(`BeliefCore._age`, лестница сосудов)."""
from __future__ import annotations

from collections import deque

import numpy as np

TWO_PI = 2.0 * np.pi
#: середина пути к асимптоте и середина решения
HALF_SATURATED = 0.5
#: миг тела, с мира — единица его законов; у поля мысли мига нет (оно живёт зерном уха, `memory/field`)
MOMENT_S = 0.2
#: МИР ПОРВАЛСЯ — неожиданность шага, при которой предсказание бесполезно (выведено: неожиданность — доля энергии вида)
TORN = 1.0
# Время восстановления усталости в секундах. Выбрано близким к прежним 100 мигам.
FATIGUE_S = 20.
FATIGUE_KEEP = float(np.exp(-MOMENT_S / FATIGUE_S))


def unit(v, dtype=np.float32) -> np.ndarray:
    """Единичный вектор (плоско); нулевой — нулевой."""
    a = np.asarray(v, dtype=dtype).ravel()
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else a


def unit_rows(m) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n > 1e-9, n, 1.0)


#: окно прожитого тела, с мира — свойства тела живут минутами, живьём и на записи одинаково; выбрано
BODY_WINDOW_S = 180.0


def forget(at, t: float) -> float:
    """ЗАБЫВАНИЕ ТЕЛА — один закон: доля прожитого, что остаётся от `at` до `t` (часы тела, память `BODY_WINDOW_S`);
    не прожито в этой жизни (`at` None — родилось или проснулось: сон не старит) — не забывает; часы назад (другой мир) не
    забывают и не раздувают."""
    return 1.0 if at is None else float(np.exp(-max(0.0, float(t) - float(at)) / BODY_WINDOW_S))


#: из ряда вон — два σ (`TWO_SIGMA`), робастно — два разброса (1.4826·MAD = σ нормального): одна мера всем органам; где
#:   хвост — сама изменчивость величины, она берётся в σ
TWO_SIGMA = 2.0
OUT_OF_ORDINARY = TWO_SIGMA * 1.4826


def cancellation_gain(overlap, power):
    """Минимум ‖x − a·p‖² при 0 ≤ a ≤ 1 по Re⟨x,p⟩ и ‖p‖². Работает с NumPy и Torch."""
    return (overlap / power.clip(1e-30, None)).clip(0., 1.)


def stein(noise, power):
    """СЖАТИЕ К НУЛЮ на шум своей выборки (James & Stein 1961): доля среднего, стоящая над шумом `noise` при его мощности
    `power`, — 1 − шум/мощность, не ниже нуля; число, numpy или torch."""
    y = 1.0 - noise / power
    return 0.5 * (y + abs(y))


def visibility(s1: float, s2: float = 0.0) -> float:
    """Интерферометрическая видность пика над вторым кандидатом: `(s1 - max(0, s2)) / s1 ∈ [0, 1]`.
    Без параметра температуры; мера зазора сигнала над шумом суперпозиции (visibility-based abstain)."""
    a = float(s1)
    if a <= 1e-9:
        return 0.0
    return max(0.0, (a - max(0.0, float(s2))) / a)


def out_of_ordinary(v, lower: bool = False) -> float:
    """Бар «из ряда вон» — один на дом: медиана ⊕ `OUT_OF_ORDINARY`·MAD (нижний — медиана − …), без пола и без нормы
    выборки: свой счёт сторожит зовущий (Hampel 1974; Leys et al. 2013)."""
    a = np.asarray(v, dtype=float)
    c = float(np.median(a))
    s = float(np.median(np.abs(a - c)))
    return c - OUT_OF_ORDINARY * s if lower else c + OUT_OF_ORDINARY * s


class Lived:
    """История величин в окне `span` СВОЕЙ единицы органа (с мира, виды, входы — одна живьём и на записи; момент `at`
    не убывает) ⊕ бар (`out_of_ordinary`; `lower` — нижний). Входит всё прожитое, принятое и нет (иначе
    храповик). Из связки история держит ВОЗРАСТ моментов, не их часы."""

    __slots__ = ("_h", "span", "min_n", "lower", "_woke")

    def __init__(self, span: float, min_n: int = 30, lower: bool = False):
        self._h: deque = deque()                                   # (момент, величина)
        self.span = float(span)
        self.min_n, self.lower = int(min_n), bool(lower)
        self._woke = None                                           # новейший момент из связки

    def add(self, x: float, at: float) -> None:
        at = float(at)
        if self._woke is not None:                                 # первая величина после сна
            shift = at - self._woke
            self._h = deque((t + shift, v) for t, v in self._h)
            self._woke = None
        self._h.append((at, float(x)))
        lo = at - self.span
        while self._h and self._h[0][0] <= lo:
            self._h.popleft()

    @property
    def lived(self) -> bool:
        return len(self._h) >= self.min_n

    def values(self) -> np.ndarray:
        return np.asarray([x for _, x in self._h], dtype=float)

    def center(self) -> "float | None":
        if not self.lived:
            return None
        return float(np.median(self.values()))

    def width(self) -> float:
        """Бар «из ряда вон» прожитого; не прожито — ∓∞ (ничто не отвергается)."""
        if not self.lived:
            return float("-inf") if self.lower else float("inf")
        return out_of_ordinary(self.values(), self.lower)

    def to_list(self) -> list:
        return [[float(t), float(x)] for t, x in self._h]

    def restore(self, pairs) -> None:
        self._h.clear()
        for t, x in pairs:
            self._h.append((float(t), float(x)))
        self._woke = self._h[-1][0] if self._h else None


class Meaning:
    """ЧЕМ ПРОЧТЁННОЕ ГРОЗИТ — ожидание боли от чтений, выученное исходом обоими знаками, без учителя: клетка дельта-правила
    (Rescorla & Wagner 1972; LMS — Widrow & Hoff 1960): веса сдвигаются к исходу на ошибку, нормированную длиной чтения;
    скорость — ассоциативность Пирс–Холла, удивление события |исход − ожидание| (Pearce & Hall 1980); прожитое забывается
    законом тела (`forget`: к врождённому за `BODY_WINDOW_S` часов тела). Врождённые веса `innate` (свободный член первым; не
    названы — «не знаю», ½ на свободном члене) — закон, не прожитое: связка несёт лишь отклонение от них. Один закон смысла
    края и страха набегания."""

    __slots__ = ("names", "_w0", "_w", "_at", "_trace")

    def __init__(self, names, innate=None) -> None:
        self.names = tuple(names)
        n = len(self.names) + 1
        self._w0 = np.r_[HALF_SATURATED, np.zeros(n - 1)] if innate is None else np.asarray(innate, dtype=float)
        self._w = self._w0.copy()
        self._trace = np.zeros((2, n))
        self._at = None                                                     # часы тела последнего урока

    def weights(self) -> np.ndarray:
        """Веса (свободный член первым): врождённое ⊕ прожитое."""
        return self._w.copy()

    def of(self, X) -> np.ndarray:
        """Чтения (k, чтения) → ожидание боли (k,), 0…1."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.clip(np.c_[np.ones(len(X)), X] @ self._w, 0.0, 1.0)

    def lay(self, X, w: float) -> None:
        """Ошибка каждого края в момент встречи. Оба возможных исхода ждут подкрепления."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if not X.size or w <= 0:
            return
        R = np.c_[np.ones(len(X)), X]
        p = np.clip(R @ self._w, 0., 1.)
        errors = np.stack((-p**2, (1. - p)**2))
        # Удвоение плотности выборки не удваивает силу одного события.
        self._trace += (w / len(X)) * ((errors / np.einsum("ij,ij->i", R, R)) @ R)

    def _outcome(self, hurt: bool, at: float, share: float) -> None:
        if share <= 0 or not self._trace.any():
            return
        keep = forget(self._at, at)
        self._at = float(at)
        self._w = self._w0 + keep * (self._w - self._w0)
        self._w += (1. - FATIGUE_KEEP) * share * self._trace[int(hurt)]

    def fade(self, at: float, moments: float, going: float, share: float = 1.) -> None:
        keep = FATIGUE_KEEP ** moments
        self._outcome(False, at, (1. - keep) * going * share)
        self._trace *= keep

    def pain(self, at: float, share: float) -> None:
        self._outcome(True, at, share)
        self.clear_trace()

    def clear_trace(self) -> None:
        self._trace.fill(0.)

    def to_dict(self) -> dict:
        return {"readings": list(self.names), "lived": (self._w - self._w0).tolist()}

    def restore(self, d: dict) -> None:
        if list(d["readings"]) != list(self.names):
            raise ValueError(f"смысл прожит другими чтениями: {d['readings']} против {list(self.names)}")
        self._w = self._w0 + np.asarray(d["lived"], dtype=float)
        self.clear_trace()
        self._at = None
