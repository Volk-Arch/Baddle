"""Этаж места: ямы раскладок периферии; файл места — ПОРЯДОК его видов, без метров и позы (`docs/eye.md` §8): «где я» —
сцена (раскладка садится в яму) и порядок (у какого вида прошлого прохода тело узнало себя); тело место не переставляет.
Вид роется раз на высоту глаза хода (`Body.walked`); наружу — узлы «место:p» общего ядра и `where_am_i`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, OUT_OF_ORDINARY, TWO_PI, Lived, unit
from vision.eye import cell_dirs, default_eye

#: окно нормы шага, в видах (вид = высота глаза хода)
_PLACE_STEP_VIEWS = 120.0
#: сколько шагов прожить до своей нормы
_STEP_MIN = 30


class PlaceField:
    """Ямы мест: члены — единичные виды `V` (n × D, float32; без проекции — она съела бы разницу похожих) в ямах `well`, в
    порядке прожитого; прожитое ямы `lived`, норма шага `steps` (cos соседних видов той же ямы), суммы видов. Буфер членов —
    один кортеж: читатель из другого потока видит его целиком. Чтение — оседание к ближайшему члену (`docs/eye.md` §13)."""

    __slots__ = ("_buf", "_wcnt", "lived", "steps", "_sum_all", "_sum_w")

    def __init__(self, span: float):
        self._buf = (np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int64), 0)
        self._wcnt = np.zeros(0, dtype=np.int64)                # членов по ямам — счёт рытьём, не переписью
        self.lived = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)
        self._sum_w = np.zeros((0, 0))
        self.steps = Lived(float(span), _STEP_MIN, OUT_OF_ORDINARY, robust=True, lower=True)

    # ── члены ──
    @property
    def V(self) -> np.ndarray:
        b = self._buf
        return b[0][:b[2]]

    @property
    def well(self) -> np.ndarray:
        b = self._buf
        return b[1][:b[2]]

    @property
    def n(self) -> int:
        """Сколько видов вырыто."""
        return int(self._buf[2])

    @property
    def n_wells(self) -> int:
        """Ямы с видами."""
        return int(np.count_nonzero(self._wcnt))

    def alive(self) -> np.ndarray:
        return np.flatnonzero(self._wcnt)

    def well_count(self, w: int) -> int:
        """Видов в яме `w` (0 — нет ямы)."""
        w = int(w)
        return int(self._wcnt[w]) if 0 <= w < self._wcnt.size else 0

    def _rows(self) -> tuple:
        Vb, wb, k = self._buf
        k = min(int(k), int(Vb.shape[0]), int(wb.shape[0]))
        return Vb[:k], wb[:k]

    def _recount(self) -> None:
        _, w = self._rows()
        self._wcnt = np.bincount(w).astype(np.int64) if w.size else np.zeros(0, dtype=np.int64)

    def _add(self, v, well: int) -> None:
        """Вид `v` (единичный) — в яму `well`; кортеж меняется одним присваиванием, когда член уже дописан."""
        row = np.asarray(v, dtype=np.float32).reshape(1, -1)
        D = row.shape[1]
        Vb, wb, k = self._buf
        if Vb.shape[1] != D:
            if k:
                raise ValueError(f"вид шириной {D} в поле шириной {Vb.shape[1]}")
            Vb = np.zeros((0, D), dtype=np.float32)
        if k + 1 > min(Vb.shape[0], wb.shape[0]):
            cap = max(16, 2 * k, k + 1)                          # учёт, не физика
            nV = np.empty((cap, D), dtype=np.float32)
            nV[:k] = Vb[:k]
            nw = np.empty(cap, dtype=np.int64)
            nw[:k] = wb[:k]
            Vb, wb = nV, nw
        Vb[k:k + 1] = row
        wb[k:k + 1] = int(well)
        self._buf = (Vb, wb, k + 1)
        w = int(well)
        if w >= self._wcnt.size:
            self._wcnt = np.concatenate([self._wcnt, np.zeros(w + 1 - self._wcnt.size, dtype=np.int64)])
        self._wcnt[w] += 1

    def _resum(self) -> None:
        """Суммы видов (всех и по ямам) с нуля."""
        V, well = self._rows()
        D = int(V.shape[1]) if V.ndim == 2 else 0
        self._sum_all = V.sum(axis=0, dtype=np.float64) if V.shape[0] else np.zeros(D)
        self._sum_w = np.zeros((int(self.lived.size), D))
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    # ── рытьё и чтение ──
    def dig(self, view, when: float, same: "int | None" = None) -> int:
        """Вид мига → яма `same` либо новая; `when` — часы органа (виды места). cos к предшественнику в той же яме —
        образец нормы шага."""
        if view is None or not np.any(np.asarray(view)):
            raise ValueError("вид места пуст")
        v = unit(view)
        D = v.size
        Vb, wb = self._rows()
        k = int(Vb.shape[0])
        if same is None or int(same) >= self.lived.size:
            same = int(self.lived.size)
            self.lived = np.append(self.lived, 0.0)
            self._sum_w = (np.vstack([self._sum_w, np.zeros((1, D))]) if self._sum_w.shape[1] == D
                           else np.zeros((self.lived.size, D)))
        if k and int(wb[k - 1]) == int(same):
            self.steps.add(float(Vb[k - 1] @ v), float(when))
        self._add(v, int(same))
        if self._sum_all.size != D or self._sum_w.shape != (self.lived.size, D):
            self._resum()
        else:
            add = v[None].sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
        self.lived[int(same)] += 1.0
        return int(same)

    def read(self, view, among=None, upto: "int | None" = None) -> tuple:
        """Вид оседает к ближайшему члену (`among` — ямы-кандидаты; `upto` — поле, каким оно было до захода) → (яма, член) или
        (None, None) — никто: лучший член дальше нормы шага (нормы нет — садится к ближайшему)."""
        V, well = self._rows()
        if upto is not None:
            V, well = V[:int(upto)], well[:int(upto)]
        if V.shape[0] == 0 or view is None or not np.any(np.asarray(view)):
            return None, None
        sel = np.ones(V.shape[0], dtype=bool) if among is None else np.isin(well, list(among))
        if not sel.any():
            return None, None
        idx = np.flatnonzero(sel)
        x = unit(view, np.float32)
        if x.size != V.shape[1]:
            return None, None
        s = (V if idx.size == V.shape[0] else V[idx]) @ x
        j = int(np.argmax(s))
        if float(s[j]) < self.steps.width():
            return None, None
        return int(well[idx[j]]), int(idx[j])

    def merge(self, old: int, new: int) -> None:
        """Яма `old` — край `new` («та же яма шире»): виды и прожитое переходят в `new`."""
        old, new = int(old), int(new)
        Vb, wb, k = self._buf
        wb = wb.copy()
        wb[:k][wb[:k] == old] = new
        self._buf = (Vb, wb, k)
        self._recount()
        self._sum_w[new] += self._sum_w[old]
        self._sum_w[old] = 0.0
        self.lived[new] += self.lived[old]
        self.lived[old] = 0.0

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы — ожидание для глаза."""
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or int(w) >= self._sum_w.shape[0]:
            return None
        return self._sum_w[int(w)] / c

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет для ядра: средний вид ямы минус средний прочих (места делят дорогу и небо)."""
        w = int(w)
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or w >= self._sum_w.shape[0]:
            return None
        own = self._sum_w[w] / c
        n_rest = float(self.n - c)
        if n_rest <= 0.0:
            return unit(own)
        return unit(own - (self._sum_all - self._sum_w[w]) / n_rest)

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Прожитое ослабевает (`downscaled`); яма ниже пола уходит со своими видами. → ушедшие."""
        if self.lived.size == 0:
            return []
        from house.laws import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        if gone:
            V, w = self._rows()
            keep = ~np.isin(w, gone)
            self._buf = (V[keep].copy(), w[keep].copy(), int(keep.sum()))
            self._recount()
            self.lived[gone] = 0.0
            self._resum()
        return gone

    def mass(self) -> float:
        """Сумма прожитого — доля в давлении сна."""
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        return {"span": float(self.steps.span), "V": self.V.tolist(), "well": self.well.tolist(), "lived": self.lived.tolist(),
                "steps": self.steps.to_list()}

    @classmethod
    def from_dict(cls, d: dict) -> "PlaceField":
        t = cls(float(d["span"]))
        V = np.asarray(d["V"] or [], dtype=np.float32)
        V = V if V.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
        well = np.asarray(d["well"] or [], dtype=np.int64)
        t._buf = (V, well, int(min(V.shape[0], well.size)))
        t._recount()
        t.lived = np.asarray(d["lived"], dtype=float)
        t.steps.restore(d["steps"])
        t._resum()
        return t


def _look_cell(x, y) -> tuple:
    """Клетка сетчатки над направлением (x, y), рад → (номер, внутри ли поля)."""
    eye = default_eye()
    n_r, n_s = eye.rings, eye.spokes
    e = np.hypot(x, y)
    a = np.remainder(np.arctan2(y, x), TWO_PI)
    r = np.searchsorted(np.asarray(eye._ang[1], dtype=float), e, side="right") - 1
    ok = (r >= 0) & (r < n_r)
    sp = np.remainder(np.floor(a / (TWO_PI / n_s) + 0.5).astype(np.int64), n_s)
    return np.clip(r, 0, n_r - 1) * n_s + sp, ok


def head_view(sight, amp, col) -> SimpleNamespace:
    """КАРТА ГОЛОВЫ: клетки головы берут громкость мод `amp` (R, S, O) и цвет поля `col` (R, S) у покрывающей клетки
    взгляда — куда бы ни смотрел глаз, место одно; сцену узнают по грубой периферии (Larson & Loschky 2009).
    → (amp, hue, back — клетка головы под каждой клеткой взгляда, −1 вне поля)."""
    eye = default_eye()
    ecc, alpha = np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye._alpha, dtype=float)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    hx, hy = cell_dirs(ecc, alpha)                                  # центры клеток головы
    idx, ok = _look_cell(hx - g[0], hy - g[1])
    a = np.asarray(amp)
    amp = np.where(ok[..., None], a.reshape(-1, a.shape[2])[idx], 0.0)
    hue = np.where(ok, np.asarray(col).reshape(-1)[idx], 0.0)
    back, bok = _look_cell(*cell_dirs(ecc, alpha, g))               # клетки взгляда в системе головы
    return SimpleNamespace(amp=amp, hue=hue, back=np.where(bok, back, -1))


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
        self._places = None
        self._place_cur = None
        self._place_prev = None
        self._place_dug_since = 0.0        # ход от последнего вида, высот глаза
        self._place_at = None              # вид, у которого тело узнало себя: положение порядком, не поза

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки (`layout`)."""
        from vision.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def _places_core(self) -> PlaceField:
        """Ямы мест, лениво. Руля место не ведёт; «что за чем» — ребро общего ядра."""
        pf = self._places
        if pf is None:
            pf = self._places = PlaceField(span=_PLACE_STEP_VIEWS)
            self._place_cur = None
            self._place_known = False
            self._walked = None                # высот глаза
            self._place_lost = True            # не знает, где (рождение · разрыв · пробуждение): читать сперва план
            self._place_tent = None            # яма, рождённая на этом входе
            self._place_n0 = 0                 # видов при входе в место
            self._place_from = None
            self._place_prev = None
        return pf

    def _route_wells(self, pf) -> list:
        """Ямы, которых маршрут ждёт порядком: узнанного вида и следующего."""
        if self._place_at is None:
            return []
        n = min(int(self._place_n0), int(pf.n))
        return sorted({int(pf.well[j]) for j in (int(self._place_at), int(self._place_at) + 1) if 0 <= j < n})

    @staticmethod
    def plan_wells(plan) -> set:
        """Ямы мест в плане мысли (`plan` — места последнего боя, ходившего по местам)."""
        return {int(str(k)[len("место:p"):]) for k in plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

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
        return self._places_core().mean(w) if w is not None else None

    def ahead(self) -> dict:
        """Что за этим местом: шаг ядра «что за чем» (`step_from`, как у слов) от нынешнего места к сильнейшему месту →
        {view, confidence — проекция шага ≤ 1}."""
        _empty = {"view": None, "confidence": 0.0}
        bc = self.rt.substrate.belief_core
        cur = self._place_cur
        if bc is None or cur is None:
            return dict(_empty)
        key = f"место:p{cur}"
        xf = bc.phases(key)
        if xf is None:
            return dict(_empty)
        k, sc = bc.step_from(xf, key, kind="место:")
        if k is None:
            return dict(_empty)
        return {"view": k[len("место:"):], "confidence": round(float(min(1.0, sc)), 3)}

    def next_layout(self) -> "np.ndarray | None":
        """Раскладка места, которое ждётся следующим (`ahead`) — взгляду: там мир меняется в место; None — ничего не ждётся.
        Раз на миг, до шага мира (зовущий держит `rt._core`)."""
        a = self.ahead()
        return None if float(a["confidence"]) <= 0.0 else self.expected(a["view"])

    def mass(self) -> float:
        """Масса ям мест — её спускает ночь."""
        return 0.0 if self._places is None else float(self._places.mass())

    def moment(self, f, walked, event: float, plan) -> "str | None":
        """Миг места: «где я» по раскладке `f` (`layout`); `walked` — ход, высот глаза; `event` — событие мира: неожиданность
        шага из ряда вон (0 — нет) кончает место, от `TORN` — разрыв, положение на маршруте теряется; `plan` — план мысли:
        потерянное место читает сперва его. → где тело (`here`)."""
        from vision.standing_field import TORN
        pf = self._places_core()
        if f.size == 0 or not np.any(f):
            return self.here()
        if walked is not None:
            step = max(0.0, float(walked) - self._walked) if self._walked is not None else 0.0
            self._walked = float(walked)
            self._place_dug_since += step
        cur = self._place_cur
        if event > 0.0:
            # границу ставит событие мира, не сходство; положение на маршруте сбрасывает только разрыв
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            self._place_tent = None
            self._place_dug_since = 0.0
            if event >= TORN:
                self._place_lost = True
                self._place_at = None
            return self.here()
        prev = self._place_prev
        # узнаёт только орган с прожитой нормой шага: без неё «узнал» значило бы «ближайшая яма»
        reads = bool(pf.steps.lived) and bool(pf.lived.size)
        if cur is None and prev is not None and reads and pf.read(f, among=[int(prev)])[0] is not None:
            # переход длится, пока раскладка читается кончившимся местом
            self._place_dug_since = 0.0
            return self.here()
        known = False
        same = cur
        if cur is None:
            same = None
            if reads:
                # порядок чтения: ожидаемое маршрутом → план (если потерян) → все живые, кроме кончившегося
                cands = [w for w in pf.alive() if w != prev]
                ahead = [w for w in self._route_wells(pf) if w in cands]
                hit = None
                if ahead:
                    same, hit = pf.read(f, among=ahead)
                planned = [w for w in cands if w in self.plan_wells(plan)] if self._place_lost else []
                if same is None and planned:
                    same, hit = pf.read(f, among=planned)
                if same is None and cands:
                    same, hit = pf.read(f, among=cands)
                if same is not None:
                    self._place_at = int(hit)
            known = same is not None
            if known:
                self._place_lost = False
        if cur is None and same is None and walked is not None and self._place_dug_since < 1.0:
            # место рождается вторым видом: путь из одной точки не место
            return self.here()
        if cur is not None and reads and walked is not None and self._place_dug_since >= 1.0:
            # судит вместилище до захода (`upto`: свежие виды побеждали бы всегда); другая знакомая яма: новое место
            #   ею и было (слияние), знакомое — кончилось (ребро прежнее → новое)
            k, h = pf.read(f, upto=self._place_n0)
            if k is not None:
                ahead = self._route_wells(pf)
                if (not ahead or int(k) in ahead
                        or pf.read(f, among=ahead, upto=self._place_n0)[0] is None):
                    self._place_at = int(h)
            if k is not None and int(k) != int(cur):
                if cur == self._place_tent:
                    pf.merge(int(cur), int(k))
                    bc = self.rt.substrate.belief_core
                    if bc is not None:
                        bc.forget({f"место:p{int(cur)}"})
                    origin = self._place_from
                else:
                    origin = int(cur)
                self._place_publish(int(k), prev=origin)
                self._place_cur = cur = same = int(k)
                self._place_from, self._place_n0 = origin, int(pf.n)
                known, self._place_tent, self._place_lost = True, None, False
        # вид роется на высоту глаза хода; стоя — нет
        if cur is not None and walked is not None and self._place_dug_since < 1.0:
            w = cur
        else:
            w = pf.dig(f, float(pf.n), same=same)       # часы места — его же виды
            self._place_dug_since = 0.0
        if cur is None:
            self._place_publish(w, prev=prev)
            self._place_tent, self._place_from = (None if known else w), prev
            self._place_n0 = int(pf.n) - 1
            self._place_prev = None
        else:
            self._place_publish(w, prev=cur)
        self._place_cur, self._place_known = w, known
        return self.here()

    def _place_publish(self, w: int, prev: "int | None") -> None:
        """Место — узлом «место:p» ядра (портрет ямы проекцией): держит свою сборку в поле, пока тело в нём, кадр за кадром
        (`Runtime.sense`); смена места — долговременное ребро прежнее → новое."""
        bc = self.rt.substrate.belief_core
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = np.asarray(bc._project(look), dtype=float) % (2 * np.pi)
        self.rt.sense([(f"место:p{w}", xt)])
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = np.asarray(bc._project(lp), dtype=float) % (2 * np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> "tuple | None":
        """«Где я» → (узнано при входе, а не просто записано; ждётся ли за ним место, где тело уже было) или None — места нет.
        Ответ отдельный от «что вижу» (`docs/eye.md` §13)."""
        if self._places is None or self._place_cur is None:
            return None
        return bool(self._place_known), bool(self.ahead()["view"])

    def sleep_places(self) -> dict:
        """Ночь мест: уходят ямы и рёбра в них. → {"scene_views": {pruned, left}}."""
        out: dict = {}
        pf = self._places
        if pf is not None:
            gone = pf.night()
            if gone:
                bc = self.rt.substrate.belief_core
                if bc is not None:
                    bc.forget({f"место:p{w}" for w in gone})
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        return out

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест для связки; None — мест не было."""
        pf = self._places
        if pf is None:
            return None
        return {"places": pf.to_dict()}

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        if not d or not d.get("places"):
            return
        self._places = PlaceField.from_dict(d["places"])
        # просыпается нигде (приор места сна рыл бы в себя новые виды)
        self._place_cur, self._place_known, self._place_prev = None, False, None
        self._place_lost, self._place_tent, self._place_from = True, None, None
        self._place_n0, self._place_at, self._walked = 0, None, None
