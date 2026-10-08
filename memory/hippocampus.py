"""Гиппокамп — индекс прожитого (Teyler–DiScenna): эпизод хранит адреса, сработавшие вместе, а не содержание (оно — где
адреса: волна в поле, звук у рта); часть восстанавливает целое (CA3); похожие не сливаются (зубчатая извилина) —
прототип есть дело коры. Вещь — узел среды мысли, сумма своих видов (`BeliefCore.see`): индекса вещей нет. Ночь спускает
веса законом дома.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, TWO_PI, downscaled



@dataclass(eq=False)
class Episode:
    """Прожитый эпизод; `code` — волна-адрес (None — по волне не вспоминают); `trace` — след органа (звук — отпечаток
    улитки; вещь — место, имя, ход тела)."""
    kind: str                            # sentence · sound
    index: tuple                         # из чего сложен; () — тождество решает орган
    ts: float
    felt: float                          # валентность, в которой прожит
    source: str = ""                     # откуда знаю
    code: "np.ndarray | None" = None
    trace: dict = field(default_factory=dict)
    weight: float = 1.0


class Hippocampus:
    """Эпизоды по видам; припоминание — резонанс волны или часть ⊕ целое."""

    def __init__(self):
        self._eps: list[Episode] = []
        self._at: dict = {}                  # (вид, индекс) → эпизод
        self._rows: dict = {}                # вид → (эпизоды с волной, буфер e^{−iφ})

    def lay(self, kind: str, index, ts: float, felt: float, source: str = "", code=None, trace=None) -> Episode:
        """Тот же индекс — тот же эпизод (как и откуда — последнее), иначе новый."""
        index = tuple(index)
        ep = self._at.get((kind, index)) if index else None
        if ep is not None:
            ep.felt, ep.source = float(felt), str(source)
            return self.strengthen(ep, ts)
        ep = Episode(kind, index, float(ts), float(felt), str(source),
                     None if code is None else np.asarray(code, dtype=float) % TWO_PI, dict(trace or {}))
        self._put(ep)
        return ep

    def strengthen(self, ep: Episode, ts: float) -> Episode:
        """Встречен снова: вес +1, отметка — сейчас."""
        ep.weight += 1.0
        ep.ts = float(ts)
        return ep

    def _put(self, ep: Episode) -> None:
        self._eps.append(ep)
        if ep.index:
            self._at[(ep.kind, ep.index)] = ep
        if ep.code is not None and ep.kind in self._rows:
            eps, buf = self._rows[ep.kind]
            if len(eps) >= buf.shape[0]:
                buf = np.vstack([buf, np.zeros_like(buf)])
            buf[len(eps)] = np.exp(-1j * ep.code)
            eps.append(ep)
            self._rows[ep.kind] = (eps, buf)

    def of(self, kind: str) -> list:
        """Эпизоды вида в порядке первого проживания."""
        return [e for e in self._eps if e.kind == kind]

    def resonance(self, kind: str, cue, keep=None) -> "tuple[list, np.ndarray]":
        """|⟨e^{i(cue−φ)}⟩| по эпизодам вида; отбор `keep` и бар — у читателя. → ([эпизоды], [сходства])."""
        q = np.asarray(cue, dtype=float).ravel()
        if kind not in self._rows:
            eps = [e for e in self._eps if e.kind == kind and e.code is not None]
            buf = np.zeros((max(8, 2 * len(eps)), q.size), dtype=np.complex128)
            if eps:
                buf[: len(eps)] = np.exp(-1j * np.stack([e.code for e in eps]))
            self._rows[kind] = (eps, buf)
        eps, buf = self._rows[kind]
        if not eps:
            return [], np.zeros(0, dtype=float)
        sims = np.abs(buf[: len(eps)] @ np.exp(1j * q)) / float(q.size)
        if keep is None:
            return list(eps), sims
        idx = [i for i, e in enumerate(eps) if keep(e)]
        return [eps[i] for i in idx], sims[idx]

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
        self._eps, self._at, self._rows = [], {}, {}

    def mass(self) -> float:
        """Сумма весов эпизодов — доля гиппокампа в давлении сна."""
        return float(sum(e.weight for e in self._eps))

    def __len__(self) -> int:
        return len(self._eps)

    def to_dict(self) -> dict:
        return {"episodes": [{"kind": e.kind, "index": list(e.index), "ts": e.ts, "felt": e.felt, "source": e.source,
                              "code": None if e.code is None else e.code.tolist(), "trace": dict(e.trace),
                              "weight": e.weight} for e in self._eps]}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        inst = cls()
        for e in d["episodes"]:
            inst._put(Episode(str(e["kind"]), tuple(e["index"]), float(e["ts"]), float(e["felt"]), str(e["source"]),
                              None if e["code"] is None else np.asarray(e["code"], dtype=float), dict(e["trace"]),
                              float(e["weight"])))
        return inst
