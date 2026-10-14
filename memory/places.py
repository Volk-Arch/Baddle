"""Этаж места: ямы раскладок периферии; файл места — ПОРЯДОК его видов, без метров и позы (`docs/eye.md` §8): «где я» —
сцена (раскладка садится в яму) и порядок (у какого вида прошлого прохода тело узнало себя); тело место не переставляет.
Место живёт на СВОИХ часах — вид раз на высоту глаза хода (`Body.walked`): карта места пишется в ходьбе (O'Keefe & Nadel
1978; Buzsáki 2002), стоя — нет; событие мира защёлкивается и читается на виде (границу места проходят — Radvansky &
Copeland 2006), разрыв мира делает вид должным сразу (Jezek et al. 2011). Наружу — узлы «место:p» общего ядра и `where_am_i`.
"""
from __future__ import annotations

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, Lived, downscaled, unit

#: окно нормы шага, в видах (вид = высота глаза хода)
_PLACE_STEP_VIEWS = 120.0
#: сколько шагов прожить до своей нормы
_STEP_MIN = 30


class PlaceField:
    """Ямы мест: члены — единичные виды `V` (n × D, float32; без проекции — она съела бы разницу похожих) в ямах `well`, в
    порядке прожитого; прожитое ямы `lived` (яма жива, пока оно > 0), норма шага `steps` (cos соседних видов той же ямы; часы —
    свои виды), суммы видов по ямам — рост прототипа по мере рытья. Простые массивы под замком ядра, ширина — от рождения;
    размер ямы — перепись `well`, сумма всех видов — сумма ям. Чтение — оседание к ближайшему члену (`docs/eye.md` §13)."""

    __slots__ = ("_V", "_well", "n", "lived", "steps", "_sum_w")

    def __init__(self, span: float, width: int):
        self._V = np.zeros((16, int(width)), dtype=np.float32)
        self._well = np.zeros(16, dtype=np.int64)
        self.n = 0                                                  # видов вырыто
        self.lived = np.zeros(0, dtype=float)
        self._sum_w = np.zeros((0, int(width)))
        self.steps = Lived(float(span), _STEP_MIN, lower=True)

    # ── члены ──
    @property
    def V(self) -> np.ndarray:
        return self._V[:self.n]

    @property
    def well(self) -> np.ndarray:
        return self._well[:self.n]

    @property
    def n_wells(self) -> int:
        """Живые ямы."""
        return int(np.count_nonzero(self.lived > 0.0))

    def alive(self) -> np.ndarray:
        return np.flatnonzero(self.lived > 0.0)

    def well_count(self, w: int) -> int:
        """Видов в яме `w` — перепись (0 — ямы нет: слита, ушла или не была)."""
        return int(np.count_nonzero(self.well == int(w)))

    def _resum(self) -> None:
        """Суммы видов по ямам с нуля."""
        self._sum_w = np.zeros((int(self.lived.size), int(self._V.shape[1])))
        np.add.at(self._sum_w, self.well, self.V.astype(np.float64))

    # ── рытьё и чтение ──
    def dig(self, view, same: "int | None" = None) -> int:
        """Вид мига → яма `same` либо новая. cos к предшественнику в той же яме — образец нормы шага; часы — свои виды."""
        v = unit(view)
        if same is None:
            same = int(self.lived.size)
            self.lived = np.append(self.lived, 0.0)
            self._sum_w = np.vstack([self._sum_w, np.zeros((1, self._sum_w.shape[1]))])
        same, k = int(same), self.n
        if k and int(self._well[k - 1]) == same:
            self.steps.add(float(self._V[k - 1] @ v), float(k))
        if k == self._V.shape[0]:                                   # учёт, не физика: вдвое, не меньше 16
            grow = max(16, k)
            self._V = np.concatenate([self._V, np.zeros((grow, self._V.shape[1]), dtype=np.float32)])
            self._well = np.concatenate([self._well, np.zeros(grow, dtype=np.int64)])
        self._V[k] = v
        self._well[k] = same
        self.n = k + 1
        self._sum_w[same] += v
        self.lived[same] += 1.0
        return same

    def read(self, view, among=None, upto: "int | None" = None) -> tuple:
        """Вид оседает к ближайшему члену (`among` — ямы-кандидаты; `upto` — поле, каким оно было до захода) → (яма, член) или
        (None, None) — никто: членов нет, кандидатов нет или лучший член дальше нормы шага (нормы нет — садится к
        ближайшему)."""
        V, well = self.V, self.well
        if upto is not None:
            V, well = V[:int(upto)], well[:int(upto)]
        if V.shape[0] == 0:
            return None, None
        sel = np.ones(V.shape[0], dtype=bool) if among is None else np.isin(well, list(among))
        if not sel.any():
            return None, None
        idx = np.flatnonzero(sel)
        s = (V if idx.size == V.shape[0] else V[idx]) @ unit(view, np.float32)
        j = int(np.argmax(s))
        if float(s[j]) < self.steps.width():
            return None, None
        return int(well[idx[j]]), int(idx[j])

    def merge(self, old: int, new: int) -> None:
        """Яма `old` — край `new` («та же яма шире»): виды и прожитое переходят в `new`."""
        old, new = int(old), int(new)
        w = self.well
        w[w == old] = new
        self._sum_w[new] += self._sum_w[old]
        self._sum_w[old] = 0.0
        self.lived[new] += self.lived[old]
        self.lived[old] = 0.0

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы — ожидание для глаза; ямы нет — None."""
        c = self.well_count(w)
        return None if c == 0 else self._sum_w[int(w)] / c

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет для ядра: средний вид ямы минус средний прочих (места делят дорогу и небо); ямы нет — None."""
        w = int(w)
        c = self.well_count(w)
        if c == 0:
            return None
        own = self._sum_w[w] / c
        rest = self.n - c
        if rest == 0:
            return unit(own)
        return unit(own - (self._sum_w.sum(axis=0) - self._sum_w[w]) / rest)

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> tuple:
        """Прожитое ослабевает (`downscaled`); яма ниже пола уходит со своими видами; норма шага держит возраст своих
        величин (часы — виды, их стало меньше: так просыпается история из связки). → (ушедшие ямы, остались ли виды —
        маска прежних номеров видов; номера оставшихся сдвигаются)."""
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        keep = ~np.isin(self.well, gone)
        if gone:
            k = int(keep.sum())
            self._V[:k] = self.V[keep]
            self._well[:k] = self.well[keep]
            self.n = k
            self.lived[gone] = 0.0
            self._resum()
            self.steps.restore(self.steps.to_list())
        return gone, keep

    def mass(self) -> float:
        """Сумма прожитого — доля в давлении сна."""
        return float(self.lived.sum())

    def to_dict(self) -> dict:
        return {"span": float(self.steps.span), "V": self.V.tolist(), "well": self.well.tolist(), "lived": self.lived.tolist(),
                "steps": self.steps.to_list()}

    @classmethod
    def from_dict(cls, d: dict, width: int) -> "PlaceField":
        t = cls(float(d["span"]), width)
        V = np.asarray(d["V"], dtype=np.float32).reshape(-1, int(width))
        t._V, t._well, t.n = V, np.asarray(d["well"], dtype=np.int64), int(V.shape[0])
        t.lived = np.asarray(d["lived"], dtype=float)
        t.steps.restore(d["steps"])
        t._resum()
        return t


def layout(hv) -> "np.ndarray":
    """Раскладка места на карте головы: внешняя треть колец ⊕ цвет поверхности поля (фовеи, перенесённый, не цвет
    периферии), половины единичные; без цвета места не различаются. Равномерная сетка — второй глаз: у её клеток нет
    эксцентриситета (`planning/rejected.md`)."""
    from vision.eye import RINGS
    return np.concatenate([unit(hv.amp[2 * RINGS // 3:], float),
                           unit(np.concatenate([hv.hue.real.ravel(), hv.hue.imag.ravel()]), float)])


class PlaceFloor:
    """«Где я» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self._places = PlaceField(_PLACE_STEP_VIEWS, self.layout_width())   # ямы мест
        self._place_cur = None
        self._place_prev = None
        self._walked = None                # высот глаза
        self._place_tent = None            # яма, рождённая на этом входе
        self._place_n0 = 0                 # видов при входе в место
        self._place_from = None
        self._since = 0.0                  # ход от последнего вида, высот глаза
        self._event = 0.0                  # событие мира, защёлкнутое до вида
        self._place_at = None              # вид, у которого тело узнало себя: положение порядком, не поза

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки (`layout`)."""
        from vision.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def _route_wells(self, pf) -> list:
        """Ямы, которых маршрут ждёт порядком: узнанного вида и следующего."""
        if self._place_at is None:
            return []
        n = min(int(self._place_n0), int(pf.n))
        return sorted({int(pf.well[j]) for j in (int(self._place_at), int(self._place_at) + 1) if 0 <= j < n})

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def here(self) -> "str | None":
        """Где тело — узел места; между ямами — последнее, где было (контекст непрерывен: ты ещё на той улице)."""
        p = self._place_cur if self._place_cur is not None else self._place_prev
        return f"место:p{p}" if p is not None else None

    def expected(self, view) -> "np.ndarray | None":
        """Раскладка ожидаемого места (`view` — «p…») — средняя его видов; None — не место."""
        w = self._place_index(view)
        return self._places.mean(w) if w is not None else None

    def ahead(self) -> dict:
        """Что за этим местом: шаг ядра «что за чем» (`step_from`, как у слов) от нынешнего места к сильнейшему месту →
        {view, confidence — проекция шага ≤ 1}."""
        _empty = {"view": None, "confidence": 0.0}
        bc = self.rt.substrate.belief_core
        cur = self._place_cur
        if cur is None:
            return dict(_empty)
        k, sc = bc.step_from(f"место:p{cur}", kind="место:")
        if k is None:
            return dict(_empty)
        return {"view": k[len("место:"):], "confidence": round(float(min(1.0, sc)), 3)}

    def next_layout(self) -> "np.ndarray | None":
        """Раскладка места, которое ждётся следующим (`ahead`) — взгляду: там мир меняется в место; None — ничего не ждётся.
        Раз на миг, до шага мира (зовущий держит `rt._core`)."""
        a = self.ahead()
        return None if float(a["confidence"]) <= 0.0 else self.expected(a["view"])

    @staticmethod
    def mismatch(hv, want) -> "np.ndarray | None":
        """Расхождение карты головы (`hv`: внешняя треть колец, громкость мод единичным вектором) с раскладкой места, которое
        ждётся (`want`, `next_layout`), назад на клетки взгляда: там мир меняется в место — взгляду. None — ничего не ждётся."""
        from vision.eye import _BAND_EDGES
        if want is None:
            return None
        lo = _BAND_EDGES[2]
        a = hv.amp[lo:].ravel()
        w = np.asarray(want, dtype=float).ravel()[:a.size]
        na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
        if not (na > 1e-9 and nw > 1e-9 and w.size == a.size):
            return None
        mem = np.zeros(hv.amp.shape[:2])
        mem[lo:] = (na * np.abs(a / na - w / nw)).reshape(hv.amp[lo:].shape).sum(axis=2)
        return np.where(hv.back >= 0, mem.reshape(-1)[np.maximum(hv.back, 0)], 0.0)

    def mass(self) -> float:
        """Масса ям мест — её спускает ночь."""
        return float(self._places.mass())

    def moment(self, f, walked: float, event: float) -> "str | None":
        """Миг места на СВОИХ часах: вид раскладки `f` (`layout`) — раз на высоту глаза хода (`walked`, высот глаза); между
        видами место лишь держит свою сборку. Событие мира `event` (неожиданность шага из ряда вон; 0 — нет) защёлкивается и
        читается на виде: этот вид — ГРАНИЦА, он не роется, место кончилось; от `TORN` (мир порвался) вид должен сразу, и
        положение на маршруте теряется. Стоя место не кончается, не узнаётся и не роется. На виде без места: читается
        кончившимся — переход; иначе узнаётся (ожидаемое маршрутом → все живые, кроме кончившегося) или рождается; в месте —
        вместилище до захода судит, не знакомое ли это другое место. → где тело (`here`)."""
        from house.laws import TORN
        pf = self._places
        if self._walked is not None:
            self._since += max(0.0, float(walked) - self._walked)
        self._walked = float(walked)
        self._event = max(self._event, float(event))
        if self._event >= TORN:
            self._since = max(self._since, 1.0)
        cur = self._place_cur
        if self._since < 1.0 or not np.any(f):
            if cur is not None:
                self._place_publish(cur, prev=None)              # держит сборку, ребра нет
            return self.here()
        self._since = 0.0
        if self._event > 0.0:
            # граница — вид, на котором прочтено событие: он не роется; положение на маршруте сбрасывает только разрыв
            if cur is not None:
                self._place_prev = cur
            if self._event >= TORN:
                self._place_at = None
            self._place_cur = self._place_tent = None
            self._event = 0.0
            return self.here()
        prev = self._place_prev
        # узнаёт только орган с прожитой нормой шага: без неё «узнал» значило бы «ближайшая яма»
        reads = bool(pf.steps.lived) and bool(pf.lived.size)
        origin = None
        if cur is None:
            if prev is not None and reads and pf.read(f, among=[prev])[0] is not None:
                return self.here()                               # переход длится, пока раскладка читается кончившимся
            same = None
            if reads:
                # порядок чтения: ожидаемое маршрутом → все живые, кроме кончившегося
                cands = [w for w in pf.alive() if w != prev]
                ahead = [w for w in self._route_wells(pf) if w in cands]
                hit = None
                if ahead:
                    same, hit = pf.read(f, among=ahead)
                if same is None and cands:
                    same, hit = pf.read(f, among=cands)
                if same is not None:
                    self._place_at = int(hit)
            cur = pf.dig(f, same=same)
            self._place_tent, self._place_from = (cur if same is None else None), prev
            self._place_n0 = pf.n - 1
            self._place_prev, origin = None, prev
        else:
            if reads:
                # судит вместилище до захода (`upto`: свежие виды побеждали бы всегда); другая знакомая яма: новое место
                #   ею и было (слияние), знакомое — кончилось (ребро прежнее → новое)
                k, h = pf.read(f, upto=self._place_n0)
                if k is not None:
                    ahead = self._route_wells(pf)
                    if not ahead or k in ahead or pf.read(f, among=ahead, upto=self._place_n0)[0] is None:
                        self._place_at = int(h)
                if k is not None and k != cur:
                    if cur == self._place_tent:
                        pf.merge(cur, k)
                        self.rt.substrate.belief_core.forget({f"место:p{cur}"})
                        origin = self._place_from
                    else:
                        origin = cur
                    cur = k
                    self._place_from, self._place_tent, self._place_n0 = origin, None, pf.n
            pf.dig(f, same=cur)
        self._place_cur = cur
        self._place_publish(cur, prev=origin)                    # ребро — лишь когда место сменилось на этом виде
        return self.here()

    def _place_publish(self, w: int, prev: "int | None") -> None:
        """Место — узлом «место:p» ядра (портрет ямы проекцией): держит свою сборку в поле, пока тело в нём, кадр за кадром
        (`Runtime.sense`); смена места — долговременное ребро прежнее → новое."""
        bc = self.rt.substrate.belief_core
        pf = self._places
        look = pf.portrait(w)
        if look is None:
            return
        xt = np.asarray(bc.project(look), dtype=float) % (2 * np.pi)
        self.rt.sense([(f"место:p{w}", xt)])
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = np.asarray(bc.project(lp), dtype=float) % (2 * np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> "tuple | None":
        """«Где я» → (знакомое — не рождено на этом входе, на всё пребывание; ждётся ли за ним место, где тело уже было) или
        None — места нет. Ответ отдельный от «что вижу» (`docs/eye.md` §13)."""
        if self._place_cur is None:
            return None
        return self._place_tent is None, bool(self.ahead()["view"])

    def sleep_places(self) -> dict:
        """Ночь мест: уходят ямы и рёбра в них. → {"scene_views": {pruned, left}}."""
        pf = self._places
        gone, keep = pf.night()
        if gone:
            self.rt.substrate.belief_core.forget({f"место:p{w}" for w in gone})
            # ушедшая яма — нигде; виды переносятся в новые номера, ушедший вид — положение на маршруте потеряно
            self._place_cur, self._place_prev, self._place_tent, self._place_from = (
                None if w in gone else w for w in (self._place_cur, self._place_prev, self._place_tent,
                                                   self._place_from))
            at = self._place_at
            self._place_at = (int(keep[:at].sum()) if at is not None and at < keep.size and keep[at] else None)
            self._place_n0 = int(keep[:self._place_n0].sum())
        return {"scene_views": {"pruned": len(gone), "left": pf.n_wells}}

    def to_dict(self) -> dict:
        """Ямы мест для связки."""
        return self._places.to_dict()

    def wake(self, d: dict, bc) -> list:
        """Пробуждение от связки (`d` — ямы мест) в среде `bc`: тело просыпается нигде (приор места сна рыл бы в себя новые
        виды); карта другой раскладки просыпается холодной — её узлы среда забывает. → заметки вслух."""
        if d["V"] and len(d["V"][0]) != self.layout_width():
            bc.forget({f"место:p{w}" for w in range(len(d["lived"]))})
            return [f"places of layout width {len(d['V'][0])} (now {self.layout_width()}) wake cold"]
        self._places = PlaceField.from_dict(d, self.layout_width())
        return []
