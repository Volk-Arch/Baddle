"""Законы дома — один закон на вопрос, общий всем органам: постоянные, бар «из ряда вон» (над мигом и над прожитым —
`Lived`), забывание тела (`forget`), смысл прочтённого (`Meaning`). Ночи-функции нет: синапсы среды масштабирует её закон
зерна (`memory/field`)."""
from __future__ import annotations

from collections import deque

import numpy as np

TWO_PI = 2.0 * np.pi
#: середина пути к асимптоте и середина решения
HALF_SATURATED = 0.5
#: миг тела и химии, с мира — единица их законов; у поля мысли мига нет (оно живёт зерном уха, `memory/field`)
MOMENT_S = 0.2
#: окно прожитого глаза и исхода акта, с мира: история неожиданности шага, ожидание исхода пути и страха — одно, живьём и на
#:   записи
EVENT_WINDOW_S = 6.0
#: МИР ПОРВАЛСЯ — неожиданность шага, при которой предсказание бесполезно (выведено: неожиданность — доля энергии вида)
TORN = 1.0
#: остаток усталости акта тела за миг; присутствие прибавляет единицу
FATIGUE_KEEP = 0.99
#: сколько величин нужно, чтобы у мига была своя ширина
ADAPTIVE_MIN_SAMPLES = 10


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

#: из ряда вон — два робастных разброса (1.4826·MAD = σ нормального), одна мера всем органам; где хвост — сама
#:   изменчивость величины, та же мера берётся в σ (`OUT_OF_ORDINARY / 1.4826`)
OUT_OF_ORDINARY = 2.0 * 1.4826


def out_of_ordinary(v, lower: bool = False) -> float:
    """Бар «из ряда вон» — один на дом: медиана ⊕ `OUT_OF_ORDINARY`·MAD (нижний — медиана − …), без пола и без нормы
    выборки: свой счёт сторожит зовущий (Hampel 1974; Leys et al. 2013)."""
    a = np.asarray(v, dtype=float)
    c = float(np.median(a))
    s = float(np.median(np.abs(a - c)))
    return c - OUT_OF_ORDINARY * s if lower else c + OUT_OF_ORDINARY * s


class Lived:
    """История величин в окне `span` СВОЕЙ единицы органа (с мира, виды, входы — одна живьём и на записи; момент `at`
    не убывает) ⊕ бар (`out_of_ordinary`; `lower` — нижний) ⊕ перцентиль. Входит всё прожитое, принятое и нет (иначе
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

    def __len__(self) -> int:
        return len(self._h)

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

    def out_of_ordinary(self, x: float) -> bool:
        w = self.width()
        return bool(x < w) if self.lower else bool(x > w)

    def percentile(self, q: float) -> "float | None":
        if not self.lived:
            return None
        return float(np.percentile(self.values(), q))

    def to_list(self) -> list:
        return [[float(t), float(x)] for t, x in self._h]

    def restore(self, pairs) -> None:
        self._h.clear()
        for t, x in (pairs or []):
            self._h.append((float(t), float(x)))
        self._woke = self._h[-1][0] if self._h else None


class Meaning:
    """ЧЕМ ПРОЧТЁННОЕ ГРОЗИТ — ожидание боли от чтений, выученное исходом обоими знаками, без учителя: клетка дельта-правила
    (Rescorla & Wagner 1972; LMS — Widrow & Hoff 1960): веса сдвигаются к исходу на ошибку, нормированную длиной чтения;
    скорость — ассоциативность Пирс–Холла, удивление события |исход − ожидание| (Pearce & Hall 1980); прожитое забывается
    законом тела (`forget`: к врождённому за `BODY_WINDOW_S` часов тела). Врождённые веса `innate` (свободный член первым; не
    названы — «не знаю», ½ на свободном члене) — закон, не прожитое: связка несёт лишь отклонение от них. Один закон смысла
    края и страха набегания."""

    __slots__ = ("names", "_w0", "_w", "_at")

    def __init__(self, names, innate=None) -> None:
        self.names = tuple(names)
        n = len(self.names) + 1
        self._w0 = np.r_[HALF_SATURATED, np.zeros(n - 1)] if innate is None else np.asarray(innate, dtype=float)
        self._w = self._w0.copy()
        self._at = None                                                     # часы тела последнего урока

    def weights(self) -> np.ndarray:
        """Веса (свободный член первым): врождённое ⊕ прожитое."""
        return self._w.copy()

    def of(self, X, w=None) -> np.ndarray:
        """Чтения (k, чтения) → ожидание боли (k,), 0…1; `w` — веса (иначе нынешние)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.clip(np.c_[np.ones(len(X)), X] @ (self._w if w is None else w), 0.0, 1.0)

    def learn(self, X, hurt: bool, at: float, share: float = 1.0, w=None) -> None:
        """Исход (боль 1, прошло 0) в час тела `at` — одно событие на чтения `X` поровну; `share` — доля исхода, не
        объяснённая другим; `w` — ожидание до события (веса, когда событие учит многое). Прежде урока прожитое забывается
        (`forget`)."""
        X = np.asarray(X, dtype=float)
        if X.size == 0:
            return
        X = np.atleast_2d(X)
        keep = forget(self._at, at)
        self._at = float(at)
        self._w = self._w0 + keep * (self._w - self._w0)
        R = np.c_[np.ones(len(X)), X]
        d = (1.0 if hurt else 0.0) - self.of(X, w)                          # ошибка — против ожидания до события
        self._w = self._w + (float(share) / len(X)) * ((np.abs(d) * d / np.einsum("ij,ij->i", R, R)) @ R)

    def to_dict(self) -> dict:
        return {"readings": list(self.names), "lived": (self._w - self._w0).tolist()}

    def restore(self, d: dict) -> None:
        if list(d["readings"]) != list(self.names):
            raise ValueError(f"смысл прожит другими чтениями: {d['readings']} против {list(self.names)}")
        self._w = self._w0 + np.asarray(d["lived"], dtype=float)
        self._at = None
