"""Законы дома — один закон на вопрос, общий всем органам.

Постоянные дома (2π, половина насыщения, усталость за миг, ночь), единичный вектор, бар «из ряда вон» (`adaptive_resonance_
threshold` над величинами мига, `Lived` — над прожитой историей), `vertex` — вершина ландшафта на сетке, `downscaled` — ночное
ослабление, читающее глубину, `Projector` — случайная проекция входа в N фаз."""
from __future__ import annotations

from collections import deque

import numpy as np

TWO_PI = 2.0 * np.pi
#: ПОЛОВИНА НАСЫЩЕНИЯ — середина пути к асимптоте; она же середина решения
HALF_SATURATED = 0.5
#: УСТАЛОСТЬ ПРОЙДЕННОГО — что остаётся от неё за миг (`Runtime.MOMENT_S`); присутствие за миг прибавляет единицу. Один закон на
#:   узлы мысли (`BeliefCore`) и на акты тела (`body.reflexes.Wheel`: ожидание)
FATIGUE_KEEP = 0.99
#: НОЧЬ (Tononi SHY): ослабление за ночь и пол, ниже которого прожитое уходит, — один закон всем хранилищам дома
NIGHT_FACTOR = 0.7
NIGHT_FLOOR = 0.6
#: СЛИЯНИЕ — строго: ошибочное слияние двух памятей не исправить, ошибочное разделение — можно
MERGE_K = 5.0
#: сколько величин нужно, чтобы у распределения мига была своя ширина
ADAPTIVE_MIN_SAMPLES = 10


def unit(v, dtype=np.float32) -> np.ndarray:
    """Единичный вектор из чего угодно (плоско); нулевой остаётся нулевым."""
    a = np.asarray(v, dtype=dtype).ravel()
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else a


def unit_rows(m) -> np.ndarray:
    """Каждая строка — единичной длины; нулевая остаётся нулевой."""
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
    """Substrate-relative cutoff: an outlier criterion over the candidate sims, never below `hard_floor`.

    `robust=False` — `mean + sigma_k·σ` (broad noise with a few resonant outliers; sigma_k = 2 ≈ 97.5%).
    `robust=True` — `median + sigma_k·MAD`, for bimodal sims where a strong-match cluster drags the mean up.
    `lower_tail=True` — `center − sigma_k·spread`, outlier-LOW detection; no floor applied.
    Under `min_samples` candidates: `hard_floor`, or −inf with `lower_tail` (nothing fires).
    """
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
    """Ночное ослабление, читающее глубину (Tononi SHY ⊕ системная консолидация): `w · factor^(1 / (1 + w/floor))` —
    свежее сыпется за пару ночей, глубокое теряет проценты (плоская экспонента стёрла бы и глубокие бассейны).
    Ниже `floor` — атрофия, это решает зовущий. Скаляр или массив."""
    a = np.asarray(w, dtype=float)
    out = a * float(factor) ** (1.0 / (1.0 + a / max(float(floor), 1e-9)))
    return float(out) if out.ndim == 0 else out


def _wide_device():
    """Где живут широкие матмулы — на видеокарте, если она есть (иначе None — на хосте)."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return None
    import torch
    return torch.device("cuda") if torch.cuda.is_available() else None


#: матрицы проекций — одна на (N фаз, сид, размерность входа) на весь дом: проекторы с тем же сидом (ядро и гиппокамп —
#:   256 фаз, сид 42) делят её, а не строят дважды (вид вещи — 108 тыс. чисел: 111 МБ и ~0.3 с на матрицу, мерено 09-30)
_R_CACHE: dict = {}


class Projector:
    """Случайная проекция входа в N фаз ∈ [0, 2π): единичная норма входа, `R @ e ~ N(0,1)`, tanh на размах
    (недомасштабированный вход сваливает все фазы в π). `R` — своя на каждую размерность входа (вещь и место
    чередуются каждый кадр), float32, и живёт там же, где взгляд (на видеокарте, если она есть: вид вещи мелкими клетками —
    108 тыс. чисел, и на хосте проекция стоила 3 мс на вызов). Вход — массив хоста или тензор устройства (вид вещи живёт там и
    сюда не едет); последний вход хоста кешируется (тот же вектор проецируется дважды за тик)."""

    __slots__ = ("n", "seed", "_key", "_val")

    def __init__(self, n: int, seed: int):
        self.n, self.seed = int(n), int(seed)
        self._key = self._val = None

    def prepare(self, width: int):
        """Матрица для входа ширины `width` — построить, если её нет (строится секундами долей: зовущий делает это вне замка
        ядра — на первом памятном кадре узнавание под замком стояло 0.6 с, мерено 09-30). → матрица."""
        key = (self.n, self.seed, int(width))
        R = _R_CACHE.get(key)
        if R is None:
            R = np.random.default_rng(self.seed + 1).standard_normal((self.n, int(width))).astype(np.float32)
            dev = _wide_device()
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


#: окно прожитого тела, секунд мира — три минуты: свойства тела и его органов живут минутами, живьём и на записи одинаково
#:   (память мышц, свой ход под газом, своя нагрузка вестибуляра, обычное знакомости вещей)
BODY_WINDOW_S = 180.0

#: ИЗ РЯДА ВОН — сверх двух робастных разбросов своего обычного (1.4826·MAD — σ нормального): одна мера всем органам
OUT_OF_ORDINARY = 2.0 * 1.4826


def out_of_ordinary(v) -> float:
    """Граница «из ряда вон» над величинами этого мига `v` (≥ 0): медиана ⊕ `OUT_OF_ORDINARY` их MAD — та же мера, что у
    прожитой истории (`Lived`)."""
    return adaptive_resonance_threshold(v, OUT_OF_ORDINARY, 1, robust=True)


class Lived:
    """Прожитая статистика органа: история своих величин в окне СВОЕЙ единицы ⊕ ширина «из ряда вон» по ней ⊕
    перцентиль. `span` — сколько своей единицы помнится (секунды мира у глаза и тела, виды у места, входы у входов —
    единицу называет орган, и она одна живьём и на записи); `add(x, at)` — величина и её момент в той же единице
    (момент не убывает): всё старше `at − span` уходит. `min_n` — сколько нужно прожить, прежде чем ширина считается
    своей, `k` — во сколько разбросов «из ряда вон», `robust` — медиана ⊕ MAD против среднего ⊕ σ, `lower` — хвост
    снизу (шаг короче обычного) против хвоста сверху (невязка больше обычной). В историю входит вся прожитая величина,
    принятая и нет: ширина, знающая лишь принятое, сужается храповиком. История, поднятая из связки, держит ВОЗРАСТ
    своих моментов, а не их часы: часы органа после сна могут начаться заново — первая величина нового часа ставит
    прожитое позади себя на тот же возраст (`restore` → `add`)."""

    __slots__ = ("_h", "span", "min_n", "k", "robust", "lower", "_woke")

    def __init__(self, span: float, min_n: int = 30, k: float = 2.0, robust: bool = True, lower: bool = False):
        self._h: deque = deque()                                   # (момент, величина)
        self.span = float(span)
        self.min_n, self.k, self.robust, self.lower = int(min_n), float(k), bool(robust), bool(lower)
        self._woke = None                                           # момент новейшего поднятого из связки — до первой величины

    def add(self, x: float, at: float) -> None:
        at = float(at)
        if self._woke is not None:                                 # первая величина после сна: прожитое — на свой возраст позади
            shift = at - self._woke
            self._h = deque((t + shift, v) for t, v in self._h)
            self._woke = None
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
        self._woke = self._h[-1][0] if self._h else None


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
