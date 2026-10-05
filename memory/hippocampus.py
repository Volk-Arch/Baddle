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

import base64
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
        self._things: list[Episode] = []     # эпизоды вещей по порядку
        # СНИМКИ вещей — что сработало вместе в один миг (Teyler–DiScenna: индекс мига, не сумма встречи): сцена мига
        #   (единичная раскладка места) ⊕ где вещь от тела (азимут ⊕ высота, рад) ⊕ зернистые клетки вида (номера) ⊕ чей эпизод;
        #   строки `[:n]` буферов, растущих удвоением
        self._snaps(0, 0, 0)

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
        if ep.kind == "thing":
            self._things.append(ep)
        if ep.code is not None and ep.kind in self._rows:
            eps, buf = self._rows[ep.kind]
            if len(eps) >= buf.shape[0]:
                buf = np.vstack([buf, np.zeros_like(buf)])
            buf[len(eps)] = np.exp(-1j * ep.code)
            eps.append(ep)
            self._rows[ep.kind] = (eps, buf)

    # ── вещь в контексте ─────────────────────────────────────────────────────────────────────────────
    def _snaps(self, n: int, width: int, cells: int) -> None:
        """Буферы снимков на `n` строк (сцена ширины `width`, `cells` клеток вида) — пустые."""
        cap = max(16, 2 * int(n))
        self._snap_n = int(n)
        self._snap_scene = np.zeros((cap, int(width)), dtype=np.float32)
        self._snap_dir = np.zeros((cap, 2), dtype=np.float32)
        self._snap_cells = np.zeros((cap, int(cells)), dtype=np.int64)
        self._snap_of = np.zeros(cap, dtype=np.int64)

    def _snap(self, scene, toward, cells, row: int) -> None:
        """Снимок в конец буферов (растут удвоением, а не копией на каждый снимок)."""
        n = self._snap_n
        if n == 0 or self._snap_scene.shape[1] != scene.size:
            self._snaps(0, scene.size, cells.size)
        elif n >= self._snap_of.size:
            for name in ("_snap_scene", "_snap_dir", "_snap_cells", "_snap_of"):
                a = getattr(self, name)
                grown = np.zeros((2 * a.shape[0],) + a.shape[1:], dtype=a.dtype)
                grown[:n] = a[:n]
                setattr(self, name, grown)
        self._snap_scene[n] = scene
        self._snap_dir[n] = np.asarray(toward, dtype=np.float32)
        self._snap_cells[n] = cells
        self._snap_of[n] = int(row)
        self._snap_n = n + 1

    def bind(self, key: str, cells, scene, toward, walked, place, name, heard: bool, ts: float, felt: float) -> Episode:
        """Вещь прожита в контексте: объектный файл `key` (одна встреча); СНИМОК — сработавшие зернистые клетки вида (`cells` —
        номера на устройстве) вместе со сценой мига (`scene` — раскладка места): первый взгляд встречи и потом на каждую высоту
        глаза хода тела (`walked`; стоя — один: ⊗ сумма клеток всех взглядов встречи 10-05 — стоя у светофора глаз бродил по
        сцене, и эпизод «лес» стал знаком всему: 583 ложных имени из 584; ⊗ снимок, лишь когда память вид не восстанавливает,
        10-05 — на втором круге кольца снимков 2153 против 986 первого, днём ложных имён 4.9% против 2.5%) и ГДЕ ВЕЩЬ ОТ ТЕЛА
        (`toward` — азимут ⊕ высота, рад: направление взгляда в голове ⊕ шея; «где в месте» — Rolls, клетки вида места); место
        (`place`, ключ вида места или None), имя, которое дал мир (`name` — слово учителя или непрерывность названного файла;
        своё узнавание имени эпизоду не пишет), `heard` — мир сказал слово в этот миг (каждое услышанное — событие, его проиграет
        ночь). → эпизод."""
        ep = self.lay("thing", (str(key),), ts=ts, felt=felt,
                      trace={"place": None, "name": None, "walked": None, "slept": False, "heard": 0})
        row = self._things.index(ep) if self._things[-1] is not ep else len(self._things) - 1
        if place is not None:
            ep.trace["place"] = str(place)
        if name is not None:
            ep.trace["name"] = str(name)
        if heard:
            ep.trace["heard"] += 1
        last = ep.trace["walked"]
        first = not bool((self._snap_of[:self._snap_n] == row).any())
        if scene is not None and np.any(scene) and (first or walked is None or last is None or float(walked) - float(last) >= 1.0):
            self._snap(unit(scene, np.float32), toward, cells.cpu().numpy().astype(np.int64), row)
            ep.trace["walked"] = None if walked is None else float(walked)
        return ep

    def recall_thing(self, cells, scene, toward, besides: "str | None", depth: float) -> "tuple[Episode | None, float]":
        """ПО ЧАСТИ — ЦЕЛОЕ: какую вещь другой встречи этот взгляд восстанавливает. Сцена ставит контекст — эпизоды, виденные из
        сцены, похожей на эту из ряда вон (бар дома над всеми снимками индекса); среди них — снимок, чьи клетки этот взгляд
        зажигает в наибольшей доле, настроенной на то, где вещь от тела (`toward`; ширина настройки — свой диапазон глаза,
        `EYE_RANGE_DEG`: соседние вещи одной сцены лежат в другой стороне — 10-05, без неё «углу» сказано 101 раз чужому);
        восстановлен — если эта доля из ряда вон среди всех снимков на глубине покоя `depth` (разбросов; держит модулятор),
        иначе никто. `besides` — файл, который глаз держит
        сейчас: эта встреча не вспоминает себя. → (эпизод | None, доля)."""
        from house.laws import adaptive_resonance_threshold
        from memory.visual import _GRANULE
        from vision.eye import EYE_RANGE_DEG
        n = self._snap_n
        if n < 2 or scene is None or not np.any(scene):
            return None, 0.0
        of = self._snap_of[:n]
        own = np.isin(of, [i for i, e in enumerate(self._things) if e.index[0] == besides])
        s = self._snap_scene[:n] @ unit(scene, np.float32)
        near = np.flatnonzero((s > out_of_ordinary(s)) & ~own)
        if not near.size:
            return None, 0.0
        now = np.zeros(_GRANULE, dtype=bool)
        now[cells.cpu().numpy()] = True
        sd = self._snap_dir[:n]
        d = np.hypot(np.angle(np.exp(1j * (sd[:, 0] - float(toward[0])))), sd[:, 1] - float(toward[1]))
        o = now[self._snap_cells[:n]].mean(axis=1) * np.exp(-0.5 * (d / np.radians(EYE_RANGE_DEG)) ** 2)
        j = int(near[np.argmax(o[near])])
        bar = adaptive_resonance_threshold(o[~own], sigma_k=depth, robust=True)
        return (self._things[int(of[j])], float(o[j])) if o[j] > bar else (None, 0.0)

    def unslept_things(self) -> list:
        """Эпизоды вещей, которых ночь ещё не проигрывала коре, с их кодом — клетки всех снимков встречи (строка на устройстве;
        ⊗ устойчивое ядро — клетки хотя бы половины снимков, 10-05: сжимало как раз названные вещи, которые глаз держал долго, и
        кора перестала их узнавать — своё 0…20 против 11…117 на сид)."""
        from house.device import torch_device
        from memory.visual import _GRANULE
        torch, dev = torch_device()
        out = []
        n = self._snap_n
        for i, e in enumerate(self._things):
            if e.trace["slept"]:
                continue
            code = torch.zeros(_GRANULE, dtype=torch.bool, device=dev)
            cells = self._snap_cells[:n][self._snap_of[:n] == i]
            if cells.size:
                code[torch.as_tensor(cells.ravel(), device=dev)] = True
            out.append((e, code))
        return out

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
        """Ночной спад законом дома (`house.laws.downscaled`): что упало ниже `floor`, уходит — у вещи с ним и её снимки.
        → сколько ушло."""
        things = list(self._things)
        n = self._snap_n
        snaps = (self._snap_scene[:n], self._snap_cells[:n], self._snap_of[:n], self._snap_dir[:n])
        keep = []
        for e in self._eps:
            e.weight = downscaled(e.weight, factor, floor)
            if e.weight >= float(floor):
                keep.append(e)
        gone = len(self._eps) - len(keep)
        kept = set(id(e) for e in keep)
        rows = [i for i, e in enumerate(things) if id(e) in kept]
        self.clear()
        for e in keep:
            self._put(e)
        remap = {r: k for k, r in enumerate(rows)}
        m = np.isin(snaps[2], rows)
        for i in np.flatnonzero(m):
            self._snap(snaps[0][i], snaps[3][i], snaps[1][i], remap[int(snaps[2][i])])
        return gone

    def clear(self) -> None:
        self._eps, self._at, self._rows, self._things = [], {}, {}, []
        self._snaps(0, 0, 0)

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
        return {"episodes": [{"kind": e.kind, "index": list(e.index), "ts": e.ts, "felt": e.felt, "source": e.source,
                              "code": None if e.code is None else e.code.tolist(), "trace": dict(e.trace),
                              "weight": e.weight} for e in self._eps],
                "snaps": {"scene": base64.b64encode(self._snap_scene[:self._snap_n].astype(np.float16).tobytes()).decode("ascii"),
                          "width": int(self._snap_scene.shape[1]),
                          "dir": self._snap_dir[:self._snap_n].tolist(), "cells": self._snap_cells[:self._snap_n].tolist(),
                          "of": self._snap_of[:self._snap_n].tolist()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        inst = cls()
        for e in d["episodes"]:
            inst._put(Episode(str(e["kind"]), tuple(e["index"]), float(e["ts"]), float(e["felt"]), str(e["source"]),
                              None if e["code"] is None else np.asarray(e["code"], dtype=float), dict(e["trace"]),
                              float(e["weight"])))
        sn = d["snaps"]
        if sn["of"]:
            raw = np.frombuffer(base64.b64decode(sn["scene"]), dtype=np.float16).astype(np.float32)
            scene = raw.reshape(len(sn["of"]), int(sn["width"]))
            dirs, cells = np.asarray(sn["dir"], dtype=np.float32), np.asarray(sn["cells"], dtype=np.int64)
            for i, r in enumerate(sn["of"]):
                inst._snap(scene[i], dirs[i], cells[i], int(r))
        return inst
