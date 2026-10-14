"""Гиппокамп — индекс прожитого (Teyler–DiScenna): эпизод — предложение — хранит адреса, сработавшие вместе, а не
содержание (оно — где адреса: волна в поле, звук у рта), и волну-адрес, по которой его вспоминают; часть восстанавливает
целое (CA3); похожие не сливаются (зубчатая извилина) — прототип есть дело коры. Вещь — узел среды мысли, сумма своих видов
(`BeliefCore.see`): индекса вещей нет. Ночь спускает веса законом дома.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, TWO_PI, downscaled


@dataclass(eq=False)
class Episode:
    """Прожитое предложение: `index` — из чего сложено, `source` — откуда знаю (голос), `code` — волна-адрес."""
    index: tuple
    source: str
    code: np.ndarray
    weight: float = 1.0


class Hippocampus:
    """Эпизоды-предложения шириной среды `n`; припоминание — резонанс волны с буфером сопряжённых фазоров."""

    def __init__(self, n: int):
        self.n = int(n)
        self.clear()

    def lay(self, index, source: str, code) -> Episode:
        """Тот же индекс — тот же эпизод (откуда — последнее; встречен снова — вес +1), иначе новый."""
        index = tuple(index)
        if index in self._at:
            ep = self._at[index]
            ep.source = str(source)
            ep.weight += 1.0
            return ep
        ep = Episode(index, str(source), np.asarray(code, dtype=float) % TWO_PI)
        self._put(ep)
        return ep

    def _put(self, ep: Episode) -> None:
        if len(self._eps) == self._buf.shape[0]:
            self._buf = np.vstack([self._buf, np.zeros_like(self._buf)])
        self._buf[len(self._eps)] = np.exp(-1j * ep.code)
        self._eps.append(ep)
        self._at[ep.index] = ep

    def resonance(self, cue, keep=None) -> "tuple[list, np.ndarray]":
        """|⟨e^{i(cue−φ)}⟩| по эпизодам; отбор `keep` и бар — у читателя. → ([эпизоды], [сходства])."""
        q = np.asarray(cue, dtype=float).ravel()
        sims = np.abs(self._buf[: len(self._eps)] @ np.exp(1j * q)) / float(q.size)
        if keep is None:
            return list(self._eps), sims
        idx = [i for i, e in enumerate(self._eps) if keep(e)]
        return [self._eps[i] for i in idx], sims[idx]

    def rem_downscale(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> int:
        """Ночной спад (`downscaled`); ниже `floor` уходит. → сколько ушло."""
        keep = []
        for e in self._eps:
            e.weight = downscaled(e.weight, factor, floor)
            if e.weight >= float(floor):
                keep.append(e)
        gone = len(self._eps) - len(keep)
        self.clear()
        for e in keep:
            self._put(e)
        return gone

    def clear(self) -> None:
        self._eps: list[Episode] = []
        self._at: dict = {}                  # индекс → эпизод
        self._buf = np.zeros((8, self.n), dtype=np.complex128)   # e^{−iφ} эпизодов по порядку

    def mass(self) -> float:
        """Сумма весов эпизодов — доля гиппокампа в давлении сна."""
        return float(sum(e.weight for e in self._eps))

    def __len__(self) -> int:
        return len(self._eps)

    def to_dict(self) -> dict:
        return {"episodes": [{"index": list(e.index), "source": e.source, "code": e.code.tolist(), "weight": e.weight}
                             for e in self._eps]}

    @classmethod
    def from_dict(cls, d: dict, n: int) -> "Hippocampus":
        inst = cls(n)
        for e in d["episodes"]:
            inst._put(Episode(tuple(e["index"]), str(e["source"]), np.asarray(e["code"], dtype=float), float(e["weight"])))
        return inst
