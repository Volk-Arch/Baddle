"""Гиппокамп — индекс прожитого (Teyler–DiScenna): эпизод хранит не содержание, а ИЗ ЧЕГО он сложен — адреса, что
сработали вместе (слова предложения по порядку; место ⊗ вещь, которую держал взгляд), — когда и как он прожит. Содержание
живёт там, где адреса: волна слова — в поле, его звук — у рта; припоминание по части восстанавливает целое резонансом
волны-адреса (CA3), а текст скажет рот метками адресов.

Тот же индекс ещё раз — тот же эпизод: вес растёт, время освежается. Разные эпизоды не сливаются, как бы ни были похожи
(зубчатая извилина разводит): сплав похожего в прототип — дело коры. Звук адресов в поле не имеет — тождество его эпизода
решает слух (`memory.sound`) и укрепляет его сам. Ночь спускает веса законом дома; не подкреплённое уходит — размера
нет, есть плотность, которую держат повторы. Отметки эпизодов — пульсы пейсмейкера: длительность по ощущению читается
их счётом (`marks_between` против `mark_rate`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from house.laws import TWO_PI, downscaled

_FELT_MIN_MARKS: int = 12               # меньше отметок — темпа пейсмейкера ещё нет


@dataclass(eq=False)
class Episode:
    """Один прожитый эпизод: вид, индекс, когда, как прожит, откуда знаю; волна, на которую он откликается (или None — по
    ней его не вспоминают); след органа (звук — отпечаток улитки)."""
    kind: str                            # sentence · place · sound
    index: tuple                         # из чего сложен; () — тождество решает орган
    ts: float
    felt: float                          # валентность, в которой прожит
    source: str = ""                     # откуда знаю: книга, собеседник, своя мысль
    code: "np.ndarray | None" = None
    trace: dict = field(default_factory=dict)
    weight: float = 1.0


class Hippocampus:
    """Эпизоды по видам; тождество — индекс, припоминание — резонанс волны-адреса."""

    def __init__(self):
        self._eps: list[Episode] = []
        self._at: dict = {}                  # (вид, индекс) → эпизод
        self._rows: dict = {}                # вид → (эпизоды с волной, буфер e^{−iφ}) — производное для резонанса

    def lay(self, kind: str, index, ts: float, felt: float, source: str = "", code=None, trace=None) -> Episode:
        """Эпизод прожит: тот же индекс — тот же эпизод (прожит заново: как и откуда — последнее), иначе новый. → эпизод."""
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
        """Тот же эпизод встречен снова: вес растёт, отметка — на этом миге."""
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
        """Эпизоды одного вида в порядке, в котором прожиты впервые."""
        return [e for e in self._eps if e.kind == kind]

    def resonance(self, kind: str, cue, keep=None) -> "tuple[list, np.ndarray]":
        """Что откликается на волну `cue` среди эпизодов вида — одним произведением по их волнам: |⟨e^{i(cue−φ)}⟩|.
        Отбор (`keep`) и бар — у читателя. → ([эпизоды], [сходства])."""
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

    def rem_downscale(self, factor: float = 0.7, floor: float = 0.6) -> int:
        """Ночной спад законом дома (`house.laws.downscaled`): что упало ниже `floor`, уходит. → сколько ушло."""
        keep = []
        for e in self._eps:
            e.weight = downscaled(e.weight, factor, floor)
            if e.weight >= float(floor):
                keep.append(e)
        gone = len(self._eps) - len(keep)
        self._eps = []
        self._at, self._rows = {}, {}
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

    def marks_between(self, t0: float, t1: float) -> int:
        """Отметки (эпизоды) с ts в [t0, t1] — пульсы пейсмейкера; их плотность идёт за новизной, а не за часами."""
        return sum(1 for e in self._eps if t0 <= e.ts <= t1)

    def mark_rate(self) -> "float | None":
        """Темп отметок в покое (отметок в секунду по всей памяти); None — отметок мало, длительности не судить."""
        if len(self._eps) < _FELT_MIN_MARKS:
            return None
        tss = [e.ts for e in self._eps]
        span = max(tss) - min(tss)
        return (len(tss) / span) if span > 0 else None

    def where_was_i(self, ts: float) -> dict:
        """Где тело стояло в миг `ts` — «я был там, когда случилось X». «Когда» — близость фаз волн времени (адрес мига —
        чистая функция момента, `TimeWaves.phases_at`), как всякое припоминание здесь, а не поиск по `ts`; дальше половины
        кратчайшего периода адрес сворачивается в «в такое же время» — так и задумано. Шёл ли тогда счёт мест, судится по
        отрезку ts: чужой день унёс бы место, которого не видел. {} — эпизодов места меньше двух или миг вне их отрезка."""
        from chem.day import TimeWaves
        eps = sorted((e.ts, e.index[0]) for e in self._eps if e.kind == "place")
        if len(eps) < 2:
            return {}
        stamps = np.array([t for t, _ in eps])
        lo, hi = float(stamps[0]), float(stamps[-1])
        margin = (float(np.median(np.diff(stamps))) if len(stamps) > 2 else (hi - lo)) * 4.0
        if not (lo - margin <= float(ts) <= hi + margin):
            return {}
        q = TimeWaves.phases_at(float(ts))
        periods = np.array(list(TimeWaves.PERIODS_SEC.values()), dtype=float)
        at = (TWO_PI * stamps[:, None] / periods) % TWO_PI
        k = int(np.argmax(np.cos(q - at).mean(axis=1)))
        return {"view": eps[k][1], "ts": float(stamps[k])}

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
