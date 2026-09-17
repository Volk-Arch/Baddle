"""Вместилище веры, общее для поля слов, ядра вещей и ядра мест: единичные члены строками `V` (n × D) в ямах `well`.

Член вещи и места — целый вид сетчатки без проекции (разные буквы близки, cos ≈ 0.8, и проекция съела бы разницу);
член слова — фазы узла как [cos ξ; sin ξ]/√n, так что скалярное произведение = средний косинус фаз. Буфер с запасом
меняется одним кортежем, чтобы читатель из другого потока видел его целиком. Чтение — оседание к ближайшему члену,
лучевой конец `softmin_ε` (`docs/eye.md` §13; мягкий конец — `planning/rejected.md`). Ночь и масса — у органов над
вместилищем (`core.primitives.downscaled`)."""
from __future__ import annotations

import numpy as np


def unit(v, dtype=np.float32) -> np.ndarray:
    """Единичный вектор из чего угодно (плоско); нулевой остаётся нулевым."""
    a = np.asarray(v, dtype=dtype).ravel()
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else a


class Belief:
    """Члены в ямах, чтение оседанием. `dtype` — точность членов: виды сетчатки float32, фазы ядра float64."""

    __slots__ = ("_buf", "_dtype", "_wcnt")

    def __init__(self, D: int = 0, dtype=np.float32):
        self._dtype = dtype
        self._buf = (np.zeros((0, int(D)), dtype=dtype), np.zeros(0, dtype=np.int64), 0)
        self._wcnt = np.zeros(0, dtype=np.int64)                # членов по ямам — счёт ведётся рытьём, не переписью

    # ── члены и ямы — согласованным срезом (буферы и число вырытого берутся одним кортежем) ──
    @property
    def V(self) -> np.ndarray:
        b = self._buf
        return b[0][:b[2]]

    @V.setter
    def V(self, a) -> None:
        a = np.asarray(a, dtype=self._dtype)
        b = self._buf
        self._buf = (a, b[1], int(min(a.shape[0], b[1].shape[0])) if b[1].shape[0] else int(a.shape[0]))
        self._recount()

    @property
    def well(self) -> np.ndarray:
        b = self._buf
        return b[1][:b[2]]

    @well.setter
    def well(self, a) -> None:
        a = np.asarray(a, dtype=np.int64)
        b = self._buf
        self._buf = (b[0], a, int(min(a.shape[0], b[0].shape[0])))
        self._recount()

    @property
    def n_members(self) -> int:
        """Сколько членов вырыто (у вещей и мест — `n`; у ядра слов `n` — число осцилляторов, а узлов — `n_nodes`)."""
        return int(self._buf[2])

    @property
    def n_wells(self) -> int:
        """Живые ямы — те, у кого есть хоть один член."""
        return int(np.count_nonzero(self._wcnt))

    def alive(self) -> np.ndarray:
        """Номера живых ям по возрастанию."""
        return np.flatnonzero(self._wcnt)

    def well_count(self, w: int) -> int:
        """Сколько членов в яме `w`; 0 у пустой или несуществующей."""
        w = int(w)
        return int(self._wcnt[w]) if 0 <= w < self._wcnt.size else 0

    def _recount(self) -> None:
        """Счёт по ямам заново — после переписи членов целиком (ночь, загрузка, подмена буфера)."""
        _, w = self._rows()
        self._wcnt = np.bincount(w).astype(np.int64) if w.size else np.zeros(0, dtype=np.int64)

    def _rows(self) -> tuple:
        Vb, wb, k = self._buf
        k = min(int(k), int(Vb.shape[0]), int(wb.shape[0]))
        return Vb[:k], wb[:k]

    def add(self, rows, well: int) -> int:
        """Члены `rows` (m × D, единичные) — в яму `well`; буфер растёт вдвое, новое пишется на место, кортеж меняется
        одним присваиванием, когда члены уже дописаны. → индекс первого добавленного."""
        rows = np.asarray(rows, dtype=self._dtype)
        rows = rows.reshape(1, -1) if rows.ndim == 1 else rows
        m, D = rows.shape
        Vb, wb, k = self._buf
        if Vb.shape[1] != D:
            if k:
                raise ValueError(f"член шириной {D} во вместилище шириной {Vb.shape[1]}")
            Vb = np.zeros((0, D), dtype=self._dtype)
        if k + m > min(Vb.shape[0], wb.shape[0]):
            cap = max(16, 2 * k, k + m)                          # запас вдвое — учёт, не физика
            nV = np.empty((cap, D), dtype=self._dtype)
            nV[:k] = Vb[:k]
            nw = np.empty(cap, dtype=np.int64)
            nw[:k] = wb[:k]
            Vb, wb = nV, nw
        Vb[k:k + m] = rows
        wb[k:k + m] = int(well)
        self._buf = (Vb, wb, k + m)
        w = int(well)
        if w >= self._wcnt.size:
            self._wcnt = np.concatenate([self._wcnt, np.zeros(w + 1 - self._wcnt.size, dtype=np.int64)])
        self._wcnt[w] += m
        return int(k)

    def capacity(self) -> int:
        return int(self._buf[0].shape[0])

    def relabel(self, old: int, new: int) -> None:
        """Члены ямы `old` становятся членами ямы `new` — новым кортежем, как всякая правка вместилища."""
        Vb, wb, k = self._buf
        wb = wb.copy()
        wb[:k][wb[:k] == int(old)] = int(new)
        self._buf = (Vb, wb, k)
        self._recount()

    def keep(self, mask) -> None:
        """Оставить членов по маске (ночь) — компактным новым кортежем."""
        V, w = self._rows()
        mask = np.asarray(mask, dtype=bool)
        self._buf = (V[mask].copy(), w[mask].copy(), int(mask.sum()))
        self._recount()

    # ── чтение оседанием ──
    def sims(self, x, upto: "int | None" = None) -> np.ndarray:
        """cos входа `x` (единичный) ко всем членам (первым `upto`) — сырой ландшафт."""
        V, _ = self._rows()
        if upto is not None:
            V = V[:int(upto)]
        x = np.asarray(x, dtype=self._dtype).ravel()
        return V @ x if V.shape[0] else np.zeros(0)

    def nearest(self, x, sel=None) -> tuple:
        """Ближайший член к входу `x` среди `sel` (маска по членам) → (индекс, cos); (-1, -inf) — читать не среди кого."""
        s = self.sims(x)
        if s.size == 0:
            return -1, -np.inf
        if sel is not None:
            s = np.where(sel, s, -np.inf)
        j = int(np.argmax(s))
        return (j, float(s[j])) if np.isfinite(s[j]) else (-1, -np.inf)

    def read(self, xs, among=None, upto: "int | None" = None, bar: float = -np.inf,
             m: "int | None" = None) -> tuple:
        """(яма, доля массы в ней, массы по ямам, аттрактор). Каждый вход садится к ближайшему члену, его яма берёт
        массу входа; `аттрактор` — член ямы-победителя, к которому вход сел ближе всех. `among` — ямы-кандидаты; `upto` —
        читать вместилище таким, каким оно было до последнего рытья; `bar` — край бассейна: лучший член победителя ниже
        него — никто (`None`); `m` — сколько ям считать (по умолчанию — наибольший номер ⊕ 1)."""
        V, well = self._rows()
        if upto is not None:
            V, well = V[:int(upto)], well[:int(upto)]
        m = int(m) if m is not None else (int(well.max()) + 1 if well.size else 0)
        if V.shape[0] == 0:
            return None, 0.0, np.zeros(m), None
        sel = np.ones(V.shape[0], dtype=bool) if among is None else np.isin(well, list(among))
        if not sel.any():
            return None, 0.0, np.zeros(m), None
        idx = np.flatnonzero(sel)
        Vs = V if idx.size == V.shape[0] else V[idx]
        ev = np.zeros(m, dtype=float)
        best = np.full(m, -np.inf)                                # лучший cos по ямам
        hit = np.full(m, -1, dtype=np.int64)                      # и чей член его дал
        for x in (xs or []):
            if x is None or not np.any(np.asarray(x)):
                continue
            x = unit(x, self._dtype)
            if x.size != V.shape[1]:
                continue
            s = Vs @ x
            j = int(np.argmax(s))
            w = int(well[idx[j]])
            ev[w] += 1.0
            if s[j] >= best[w]:
                best[w], hit[w] = float(s[j]), int(idx[j])
        tot = float(ev.sum())
        if tot <= 0.0:
            return None, 0.0, ev, None
        w = int(np.argmax(ev))                                    # ничья — за старшей ямой
        if best[w] < bar:
            return None, 0.0, ev, None
        return w, float(ev[w] / tot), ev, int(hit[w])

    # ── связка членов ──
    def members_to_dict(self) -> dict:
        return {"V": self.V.tolist(), "well": self.well.tolist()}

    def members_from_dict(self, d: dict) -> None:
        V = np.asarray(d["V"] or [], dtype=self._dtype)
        V = V if V.ndim == 2 else np.zeros((0, 0), dtype=self._dtype)
        well = np.asarray(d["well"] or [], dtype=np.int64)
        self._buf = (V, well, int(min(V.shape[0], well.size)))
        self._recount()
