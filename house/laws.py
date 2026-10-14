"""Законы дома — один закон на вопрос, общий всем органам: постоянные, бар «из ряда вон» (над мигом и над прожитым —
`Lived`), вершина ландшафта, ночь, проекция входа в фазы."""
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
#: ночь (Tononi SHY): ослабление и пол атрофии — один закон всем хранилищам дома
NIGHT_FACTOR = 0.7
NIGHT_FLOOR = 0.6
#: слияние строго: ошибочное слияние не исправить, разделение — можно
MERGE_K = 5.0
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


def adaptive_resonance_threshold(
    sims: np.ndarray,
    sigma_k: float = 2.0,
    min_samples: int = ADAPTIVE_MIN_SAMPLES,
    hard_floor: float = 0.0,
    robust: bool = False,
    lower_tail: bool = False,
) -> float:
    """Outlier cutoff ≥ `hard_floor`: `mean + k·σ`, or `median + k·MAD` (`robust`, for bimodal sims); `lower_tail` →
    `center − k·spread`, no floor. Under `min_samples`: `hard_floor` (−inf with `lower_tail`: nothing fires)."""
    arr = np.asarray(sims, dtype=float)
    if arr.size < min_samples:
        return float("-inf") if lower_tail else float(hard_floor)
    if robust:
        center = float(np.median(arr))
        spread = float(np.median(np.abs(arr - center)))
    else:
        center = float(arr.mean())
        spread = float(arr.std())
    if lower_tail:
        return center - sigma_k * spread
    return float(max(hard_floor, center + sigma_k * spread))


def downscaled(w, factor: float, floor: float):
    """Ночь, читающая глубину (Tononi SHY ⊕ консолидация): `w · factor^(1 / (1 + w/floor))` — свежее сыпется, глубокое
    держится; атрофию ниже `floor` решает зовущий."""
    a = np.asarray(w, dtype=float)
    out = a * float(factor) ** (1.0 / (1.0 + a / max(float(floor), 1e-9)))
    return float(out) if out.ndim == 0 else out


#: (N фаз, сид, ширина входа) → матрица, одна на дом
_R_CACHE: dict = {}


class Projector:
    """Вход (массив хоста или тензор устройства) → N фаз ∈ [0, 2π): единичный вход, `R @ e ~ N(0,1)`, tanh на размах
    (недомасштабированный вход свалил бы фазы в π); `R` своя на ширину, на видеокарте, если есть; последний вход хоста
    кешируется."""

    __slots__ = ("n", "seed", "_key", "_val")

    def __init__(self, n: int, seed: int):
        self.n, self.seed = int(n), int(seed)
        self._key = self._val = None

    def prepare(self, width: int):
        """Матрица для ширины `width` (дорого — строить вне замка ядра)."""
        key = (self.n, self.seed, int(width))
        R = _R_CACHE.get(key)
        if R is None:
            R = np.random.default_rng(self.seed + 1).standard_normal((self.n, int(width))).astype(np.float32)
            from house.device import wide
            dev = wide()
            if dev is not None:
                import torch
                R = torch.as_tensor(R, device=dev)
            _R_CACHE[key] = R
        return R

    def project(self, embedding) -> np.ndarray:
        if isinstance(embedding, np.ndarray) or not hasattr(embedding, "numel"):
            e = np.asarray(embedding, dtype=np.float32)
            e = e / (np.linalg.norm(e) + 1e-9)
            key = e.tobytes()
            if self._key == key:
                return self._val.copy()
        else:
            import torch
            e, key = embedding.reshape(-1).float(), None
            e = e / (torch.linalg.vector_norm(e) + 1e-9)
        R = self.prepare(e.shape[0])
        if isinstance(R, np.ndarray):
            y = R @ (e if isinstance(e, np.ndarray) else e.cpu().numpy())
        else:
            import torch
            y = (R @ torch.as_tensor(e, device=R.device)).cpu().numpy()
        out = ((np.tanh(y) + 1.0) * np.pi).astype(float)
        if key is not None:
            self._key, self._val = key, out
        return out.copy()


#: окно прожитого тела, с мира — свойства тела живут минутами, живьём и на записи одинаково; выбрано
BODY_WINDOW_S = 180.0

#: из ряда вон — два робастных разброса (1.4826·MAD = σ нормального), одна мера всем органам; где хвост — сама
#:   изменчивость величины, та же мера берётся в σ (`OUT_OF_ORDINARY / 1.4826`)
OUT_OF_ORDINARY = 2.0 * 1.4826


def out_of_ordinary(v) -> float:
    """Бар над величинами мига: медиана ⊕ `OUT_OF_ORDINARY`·MAD."""
    return adaptive_resonance_threshold(v, OUT_OF_ORDINARY, 1, robust=True)


class Lived:
    """История величин в окне `span` СВОЕЙ единицы органа (с мира, виды, входы — одна живьём и на записи; момент `at`
    не убывает) ⊕ бар ⊕ перцентиль. Входит всё прожитое, принятое и нет (иначе храповик). Из связки история держит
    ВОЗРАСТ моментов, не их часы."""

    __slots__ = ("_h", "span", "min_n", "k", "robust", "lower", "_woke")

    def __init__(self, span: float, min_n: int = 30, k: float = OUT_OF_ORDINARY, robust: bool = True, lower: bool = False):
        self._h: deque = deque()                                   # (момент, величина)
        self.span = float(span)
        self.min_n, self.k, self.robust, self.lower = int(min_n), float(k), bool(robust), bool(lower)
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
        v = self.values()
        return float(np.median(v)) if self.robust else float(v.mean())

    def width(self) -> float:
        """центр ± k·разброс; не прожито — ±∞ (ничто не отвергается)."""
        if not self.lived:
            return float("-inf") if self.lower else float("inf")
        return adaptive_resonance_threshold(self.values(), sigma_k=self.k, min_samples=self.min_n,
                                            robust=self.robust, lower_tail=self.lower)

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
    """ЧЕМ ПРОЧТЁННОЕ ГРОЗИТ — ожидание боли от чтений, выученное исходом обоими знаками, без учителя: Рескорла–Вагнер (1972)
    в пределе наименьших квадратов, вес — удивление события |исход − ожидание| (Pearce & Hall 1980); врождённо — одно
    наблюдение на чтение и врождённые веса `innate` (свободный член первым; не названы — «не знаю», ½ на свободном члене).
    Врождённое — закон, не прожитое: в суммах (и в связке) — только то, чему научила жизнь. Один закон смысла края и страха
    набегания."""

    __slots__ = ("names", "_w0", "_Az")

    def __init__(self, names, innate=None) -> None:
        self.names = tuple(names)
        n = len(self.names) + 1
        self._w0 = np.r_[HALF_SATURATED, np.zeros(n - 1)] if innate is None else np.asarray(innate, dtype=float)
        self._Az = (np.zeros((n, n)), np.zeros(n))                          # прожитое (Σ RᵀR, Σ y·R) — одной парой

    def weights(self) -> np.ndarray:
        """Веса (свободный член первым): одно врождённое наблюдение на чтение ⊕ прожитое."""
        A, z = self._Az
        return np.linalg.solve(np.eye(len(z)) + A, self._w0 + z)

    def of(self, X, w=None) -> np.ndarray:
        """Чтения (k, чтения) → ожидание боли (k,), 0…1; `w` — веса (иначе нынешние)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.clip(np.c_[np.ones(len(X)), X] @ (self.weights() if w is None else w), 0.0, 1.0)

    def learn(self, X, hurt: bool, share: float = 1.0, w=None) -> None:
        """Исход (боль 1, прошло 0) — одно событие на чтения `X` поровну; `share` — доля исхода, не объяснённая другим; `w` —
        ожидание до события (веса, когда событие учит многое)."""
        X = np.asarray(X, dtype=float)
        if X.size == 0:
            return
        X = np.atleast_2d(X)
        y = 1.0 if hurt else 0.0
        wt = abs(y - float(self.of(X, w).mean())) * float(share) / len(X)
        R = np.c_[np.ones(len(X)), X]
        A, z = self._Az
        self._Az = (A + wt * (R.T @ R), z + wt * y * R.sum(axis=0))

    def to_dict(self) -> dict:
        A, z = self._Az
        return {"readings": list(self.names), "A": A.tolist(), "z": z.tolist()}

    def restore(self, d: dict) -> None:
        if list(d["readings"]) != list(self.names):
            raise ValueError(f"смысл прожит другими чтениями: {d['readings']} против {list(self.names)}")
        self._Az = (np.asarray(d["A"], dtype=float), np.asarray(d["z"], dtype=float))


def parabola_vertex(l0: float, l1: float, l2: float) -> float:
    """Вершина параболы через (−1, 0, +1), доля шага; 0 без вершины."""
    den = l0 - 2.0 * l1 + l2
    if not den < 0.0:
        return 0.0
    return float(np.clip(0.5 * (l0 - l2) / den, -1.0, 1.0))


def vertex(grid: np.ndarray, scores: np.ndarray, refine: bool = True) -> "tuple[float, float, int]":
    """→ (положение, счёт, индекс узла); `refine` — парабола между соседями."""
    s = np.asarray(scores, dtype=float)
    g = np.asarray(grid, dtype=float)
    i = int(np.argmax(s))
    pos = float(g[i])
    if refine and 0 < i < s.size - 1:
        h = float(g[i + 1] - g[i])
        pos += parabola_vertex(float(s[i - 1]), float(s[i]), float(s[i + 1])) * h
    return pos, float(s[i]), i
