"""Гиппокамп — индекс прожитого (Teyler–DiScenna): эпизод хранит не содержание, а ИЗ ЧЕГО он сложен — адреса, что
сработали вместе (слова предложения по порядку; вещь — зернистые клетки её вида, сцены, из которых её видели, имя, которое дал
мир), — когда и как он прожит. Содержание живёт там, где адреса: волна слова — в поле, его звук — у рта, вид вещи — у глаза;
припоминание по части восстанавливает целое (CA3), а текст скажет рот метками адресов.

Тот же индекс ещё раз — тот же эпизод: вес растёт, время освежается. Разные эпизоды не сливаются, как бы ни были похожи
(зубчатая извилина разводит): сплав похожего в прототип — дело коры. Звук адресов в поле не имеет — тождество его эпизода
решает слух (`memory.sound`) и укрепляет его сам. ВЕЩЬ В КОНТЕКСТЕ (Barker & Warburton 2011; Rolls — клетки вида места):
эпизод на объектный файл — вещь, какой её видел глаз в этой встрече, и откуда; узнаёт «ту самую» не знакомость, а индекс — по
сцене ⊕ коду вещи из другой встречи. Ночь спускает веса законом дома; не подкреплённое уходит. Отметки эпизодов — пульсы
пейсмейкера: длительность по ощущению читается их счётом (`marks_between` против `mark_rate`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from house.laws import TWO_PI, downscaled, out_of_ordinary, unit

_FELT_MIN_MARKS: int = 12               # меньше отметок — темпа пейсмейкера ещё нет


@dataclass(eq=False)
class Episode:
    """Один прожитый эпизод: вид, индекс, когда, как прожит, откуда знаю; волна, на которую он откликается (или None — по
    ней его не вспоминают); след органа (звук — отпечаток улитки; вещь — место, имя, ход тела при последней сцене)."""
    kind: str                            # sentence · thing · sound
    index: tuple                         # из чего сложен; () — тождество решает орган
    ts: float
    felt: float                          # валентность, в которой прожит
    source: str = ""                     # откуда знаю: книга, собеседник, своя мысль
    code: "np.ndarray | None" = None
    trace: dict = field(default_factory=dict)
    weight: float = 1.0


class Hippocampus:
    """Эпизоды по видам; тождество — индекс, припоминание — резонанс волны-адреса (слова) или часть ⊕ целое (вещь)."""

    def __init__(self):
        self._eps: list[Episode] = []
        self._at: dict = {}                  # (вид, индекс) → эпизод
        self._rows: dict = {}                # вид → (эпизоды с волной, буфер e^{−iφ}) — производное для резонанса
        self._things: list[Episode] = []     # эпизоды вещей по порядку строк их кода
        self._cells = None                   # код вещей: какие зернистые клетки сработали (строки × клетки, на устройстве)
        self._scenes = np.zeros((0, 0), dtype=np.float32)     # сцены, из которых вещи видели (единичные раскладки)
        self._scene_of = np.zeros(0, dtype=np.int64)          # …и чья сцена (строка вещи)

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

    def _put(self, ep: Episode, cells=None) -> None:
        self._eps.append(ep)
        if ep.index:
            self._at[(ep.kind, ep.index)] = ep
        if ep.kind == "thing":
            self._thing_row(cells)
            self._things.append(ep)
        if ep.code is not None and ep.kind in self._rows:
            eps, buf = self._rows[ep.kind]
            if len(eps) >= buf.shape[0]:
                buf = np.vstack([buf, np.zeros_like(buf)])
            buf[len(eps)] = np.exp(-1j * ep.code)
            eps.append(ep)
            self._rows[ep.kind] = (eps, buf)

    def _thing_row(self, cells=None) -> None:
        """Строка кода новой вещи (`cells` — сработавшие клетки строкой, либо пусто); вместилище растёт вдвое."""
        from house.device import torch_device
        from memory.visual import _GRANULE
        torch, dev = torch_device()
        k = len(self._things)
        if self._cells is None or k >= self._cells.shape[0]:
            grown = torch.zeros((max(16, 2 * k), _GRANULE), dtype=torch.bool, device=dev)
            if self._cells is not None:
                grown[:k] = self._cells[:k]
            self._cells = grown
        self._cells[k] = False if cells is None else torch.as_tensor(cells, dtype=torch.bool, device=dev)

    # ── вещь в контексте ─────────────────────────────────────────────────────────────────────────────
    def bind(self, key: str, cells, scene, walked, place, name, ts: float, felt: float) -> Episode:
        """Вещь прожита в контексте: объектный файл `key` (одна встреча), сработавшие зернистые клетки её вида (`cells` —
        номера на устройстве), сцена мига (`scene` — раскладка места) — копится на каждую высоту глаза хода тела (`walked`;
        стоя сцена та же), место (`place`, ключ вида места или None), имя, которое дал мир (`name` — слово учителя или
        непрерывность названного файла; своё узнавание имени эпизоду не пишет). → эпизод."""
        ep = self.lay("thing", (str(key),), ts=ts, felt=felt, trace={"place": None, "name": None, "walked": None})
        row = self._things.index(ep) if self._things[-1] is not ep else len(self._things) - 1
        self._cells[row, cells] = True
        if place is not None:
            ep.trace["place"] = str(place)
        if name is not None:
            ep.trace["name"] = str(name)
        last = ep.trace["walked"]
        if scene is not None and np.any(scene) and (last is None or walked is None or float(walked) - float(last) >= 1.0):
            s = unit(scene, np.float32)
            self._scenes = s[None, :] if self._scenes.shape[0] == 0 else np.vstack([self._scenes, s[None, :]])
            self._scene_of = np.append(self._scene_of, row)
            ep.trace["walked"] = None if walked is None else float(walked)
        return ep

    def recall_thing(self, cells, scene, besides: "str | None" = None) -> "Episode | None":
        """ПО ЧАСТИ — ЦЕЛОЕ: какую вещь другой встречи этот взгляд восстанавливает. Сцена ставит контекст — эпизоды, виденные из
        сцены, похожей на эту из ряда вон (бар дома над всеми сценами индекса); среди них — тот, чей код ближе всего коду этого
        взгляда (доля его клеток сверх случайной доли самого эпизода — закон знакомости); восстановлен — если он из ряда вон
        среди всех эпизодов вещей, иначе никто. `besides` — файл, который глаз держит сейчас: эта встреча не вспоминает себя."""
        n = len(self._things)
        if n < 2 or self._scenes.shape[0] == 0 or scene is None or not np.any(scene):
            return None
        s = self._scenes @ unit(scene, np.float32)
        near = np.unique(self._scene_of[s > out_of_ordinary(s)])
        own = [i for i, e in enumerate(self._things) if e.index[0] == besides]
        near = near[~np.isin(near, own)]
        if not near.size:
            return None
        bits = self._cells[:n]
        f = bits[:, cells].double().mean(dim=1)
        p = bits.double().mean(dim=1)
        m = ((f - p) / (1.0 - p).clamp_min(1e-12)).clamp(0.0, 1.0).cpu().numpy()
        j = int(near[np.argmax(m[near])])
        return self._things[j] if m[j] > out_of_ordinary(np.delete(m, own)) else None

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
        """Ночной спад законом дома (`house.laws.downscaled`): что упало ниже `floor`, уходит — у вещи с ним и её код, и сцены.
        → сколько ушло."""
        old_things, cells, scenes, owner = list(self._things), self._cells, self._scenes, self._scene_of
        keep = []
        for e in self._eps:
            e.weight = downscaled(e.weight, factor, floor)
            if e.weight >= float(floor):
                keep.append(e)
        gone = len(self._eps) - len(keep)
        kept = set(id(e) for e in keep)
        rows = [i for i, e in enumerate(old_things) if id(e) in kept]
        self.clear()
        for e in keep:
            self._put(e, cells[rows[len(self._things)]] if e.kind == "thing" else None)
        remap = {r: k for k, r in enumerate(rows)}
        m = np.isin(owner, rows)
        self._scenes = scenes[m] if m.any() else np.zeros((0, scenes.shape[1] if scenes.ndim == 2 else 0), np.float32)
        self._scene_of = np.asarray([remap[int(r)] for r in owner[m]], dtype=np.int64)
        return gone

    def clear(self) -> None:
        self._eps, self._at, self._rows, self._things = [], {}, {}, []
        self._cells = None
        self._scenes, self._scene_of = np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int64)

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
        """Где тело стояло в миг `ts` — «я был там, когда случилось X»: место эпизодов вещей (где их видели последним). «Когда» —
        близость фаз волн времени (адрес мига — чистая функция момента, `TimeWaves.phases_at`), как всякое припоминание здесь, а
        не поиск по `ts`; дальше половины кратчайшего периода адрес сворачивается в «в такое же время» — так и задумано. Шёл ли
        тогда счёт мест, судится по отрезку ts: чужой день унёс бы место, которого не видел. {} — эпизодов с местом меньше двух
        или миг вне их отрезка."""
        from chem.day import TimeWaves
        eps = sorted((e.ts, e.trace["place"]) for e in self._things if e.trace["place"] is not None)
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
        cells = self._cells[:len(self._things)].cpu().numpy() if self._things else np.zeros((0, 0), bool)
        return {"episodes": [{"kind": e.kind, "index": list(e.index), "ts": e.ts, "felt": e.felt, "source": e.source,
                              "code": None if e.code is None else e.code.tolist(), "trace": dict(e.trace),
                              "weight": e.weight} for e in self._eps],
                "cells": [np.packbits(c).tobytes().hex() for c in cells],
                "scenes": np.round(self._scenes, 4).tolist(), "scene_of": self._scene_of.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        from memory.visual import _GRANULE
        inst = cls()
        cells = iter(d["cells"])
        for e in d["episodes"]:
            ep = Episode(str(e["kind"]), tuple(e["index"]), float(e["ts"]), float(e["felt"]), str(e["source"]),
                         None if e["code"] is None else np.asarray(e["code"], dtype=float), dict(e["trace"]),
                         float(e["weight"]))
            c = (np.unpackbits(np.frombuffer(bytes.fromhex(next(cells)), dtype=np.uint8))[:_GRANULE].astype(bool)
                 if ep.kind == "thing" else None)
            inst._put(ep, c)
        sc = np.asarray(d["scenes"], dtype=np.float32)
        inst._scenes = sc if sc.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
        inst._scene_of = np.asarray(d["scene_of"], dtype=np.int64)
        return inst
