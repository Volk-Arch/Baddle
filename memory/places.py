"""Этаж места: ямы раскладок периферии; файл места — ПОРЯДОК его видов, без метров и позы (`docs/eye.md` §8): «где я» —
сцена (раскладка садится в яму) и порядок (у какого вида прошлого прохода тело узнало себя); тело место не переставляет.
Вид роется раз на высоту глаза хода (`Body.walked`); наружу — узлы «место:p» общего ядра и `where_am_i`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, OUT_OF_ORDINARY, TWO_PI, Lived, unit
from memory.wells import Belief
from vision.eye import cell_dirs, default_eye

#: окно нормы шага, в видах (вид = высота глаза хода)
_PLACE_STEP_VIEWS = 120.0
#: сколько шагов прожить до своей нормы
_STEP_MIN = 30


class PlaceField(Belief):
    """Ямы мест поверх `Belief`: прожитое `lived`, норма шага `steps` (cos соседних видов ямы), суммы видов.
    Порядок членов — порядок прожитого."""

    __slots__ = ("lived", "steps", "_sum_all", "_sum_w")

    def __init__(self, span: float):
        Belief.__init__(self, 0, dtype=np.float32)
        self.lived = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)
        self._sum_w = np.zeros((0, 0))
        self.steps = Lived(float(span), _STEP_MIN, OUT_OF_ORDINARY, robust=True, lower=True)

    @property
    def n(self) -> int:
        return self.n_members

    def _resum(self) -> None:
        """Суммы видов (всех и по ямам) с нуля."""
        V, well = self._rows()
        D = int(V.shape[1]) if V.ndim == 2 else 0
        self._sum_all = V.sum(axis=0, dtype=np.float64) if V.shape[0] else np.zeros(D)
        self._sum_w = np.zeros((int(self.lived.size), D))
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    def dig(self, views, when: float, same: "int | None" = None) -> int:
        """Виды мига → яма `same` либо новая; `when` — часы органа (виды места). cos к предшественнику в той же яме —
        образец нормы шага."""
        vs = [unit(v) for v in (views or []) if v is not None and np.any(np.asarray(v))]
        if not vs:
            raise ValueError("вид места пуст")
        D = vs[0].size
        Vb, wb = self._rows()
        k = int(Vb.shape[0])
        if same is None or int(same) >= self.lived.size:
            same = int(self.lived.size)
            self.lived = np.append(self.lived, 0.0)
            self._sum_w = (np.vstack([self._sum_w, np.zeros((1, D))]) if self._sum_w.shape[1] == D
                           else np.zeros((self.lived.size, D)))
        last = Vb[k - 1] if k and int(wb[k - 1]) == int(same) else None
        for v in vs:
            if last is not None:
                self.steps.add(float(last @ v), float(when))
            last = v
        self.add(np.stack(vs), int(same))
        if self._sum_all.size != D or self._sum_w.shape != (self.lived.size, D):
            self._resum()
        else:
            add = np.stack(vs).sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
        self.lived[int(same)] += 1.0
        return int(same)

    def merge(self, old: int, new: int) -> None:
        """Яма `old` — край `new` («та же яма шире»): виды и прожитое переходят в `new`."""
        old, new = int(old), int(new)
        self.relabel(old, new)
        self._sum_w[new] += self._sum_w[old]
        self._sum_w[old] = 0.0
        self.lived[new] += self.lived[old]
        self.lived[old] = 0.0

    def read(self, views, among=None, upto: "int | None" = None,
             bar: "float | None" = None) -> "tuple[int | None, float, np.ndarray, int | None]":
        """→ (яма, доля массы, массы по ямам, аттрактор-вид). Никто — дальше нормы шага (нормы нет — садится к
        ближайшему); `upto` — вместилище до захода."""
        if bar is None:
            bar = self.steps.width()
        return Belief.read(self, views, among=among, upto=upto, bar=bar, m=int(self.lived.size))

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
            self.keep(~np.isin(self.well, gone))
            self.lived[gone] = 0.0
            self._resum()
        return gone

    def mass(self) -> float:
        """Сумма прожитого — доля в давлении сна."""
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        return {"span": float(self.steps.span), **self.members_to_dict(), "lived": self.lived.tolist(),
                "steps": self.steps.to_list()}

    @classmethod
    def from_dict(cls, d: dict) -> "PlaceField":
        t = cls(float(d["span"]))
        t.members_from_dict(d)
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


class PlaceFloor:
    """«Где я» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self._places = None
        self._place_cur = None
        self._place_prev = None
        self._place_dug_since = 0.0        # ход от последнего вида, высот глаза
        self._place_at = None              # вид, у которого тело узнало себя: положение порядком, не поза

    def _scene_layout(self, hv) -> "np.ndarray":
        """Раскладка места на карте головы: внешняя треть колец ⊕ цвет поверхности поля (фовеи, перенесённый, не цвет
        периферии), половины единичные; без цвета места не различаются. Равномерная сетка — второй глаз: у её клеток нет
        эксцентриситета (`planning/rejected.md`)."""
        from vision.eye import RINGS
        return np.concatenate([unit(hv.amp[2 * RINGS // 3:], float),
                               unit(np.concatenate([hv.hue.real.ravel(), hv.hue.imag.ravel()]), float)])

    @staticmethod
    def layout_width() -> int:
        """Ширина `_scene_layout`."""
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

    def plan_wells(self) -> set:
        """Ямы мест в плане мысли (`Runtime._plan`)."""
        return {int(str(k)[len("место:p"):]) for k in self.rt._plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def _place_moment(self, f, walked, event: bool, cut_since: bool) -> dict:
        """«Где я» по раскладке `f`; `walked` — ход, высот глаза; `event` — событие мира (кончает место); `cut_since` —
        разрыв мира. → {view}."""
        pf = self._places_core()
        if f.size == 0 or not np.any(f):
            return {"view": None}
        if walked is not None:
            step = max(0.0, float(walked) - self._walked) if self._walked is not None else 0.0
            self._walked = float(walked)
            self._place_dug_since += step
        cur = self._place_cur
        if event:
            # границу ставит событие мира, не сходство; положение на маршруте сбрасывает только разрыв
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            self._place_tent = None
            self._place_dug_since = 0.0
            if cut_since:
                self._place_lost = True
                self._place_at = None
            return {"view": None}
        prev = self._place_prev
        # узнаёт только орган с прожитой нормой шага: без неё «узнал» значило бы «ближайшая яма»
        reads = bool(pf.steps.lived) and bool(pf.lived.size)
        if cur is None and prev is not None and reads and pf.read([f], among=[int(prev)])[0] is not None:
            # переход длится, пока раскладка читается кончившимся местом
            self._place_dug_since = 0.0
            return {"view": None}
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
                    same, _share, _ev, hit = pf.read([f], among=ahead)
                planned = [w for w in cands if w in self.plan_wells()] if self._place_lost else []
                if same is None and planned:
                    same, _share, _ev, hit = pf.read([f], among=planned)
                if same is None and cands:
                    same, _share, _ev, hit = pf.read([f], among=cands)
                if same is not None:
                    self._place_at = int(hit)
            known = same is not None
            if known:
                self._place_lost = False
        if cur is None and same is None and walked is not None and self._place_dug_since < 1.0:
            # место рождается вторым видом: путь из одной точки не место
            return {"view": None}
        if cur is not None and reads and walked is not None and self._place_dug_since >= 1.0:
            # судит вместилище до захода (`upto`: свежие виды побеждали бы всегда); другая знакомая яма: новое место
            #   ею и было (слияние), знакомое — кончилось (ребро прежнее → новое)
            k, _share, _ev, h = pf.read([f], upto=self._place_n0)
            if k is not None:
                ahead = self._route_wells(pf)
                if (not ahead or int(k) in ahead
                        or pf.read([f], among=ahead, upto=self._place_n0)[0] is None):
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
                self._place_publish(int(k), prev=origin, dug=True)
                self._place_cur = cur = same = int(k)
                self._place_from, self._place_n0 = origin, int(pf.n)
                known, self._place_tent, self._place_lost = True, None, False
        # вид роется на высоту глаза хода; стоя — нет
        dug = False
        if cur is not None and walked is not None and self._place_dug_since < 1.0:
            w = cur
        else:
            w = pf.dig([f], float(pf.n), same=same)       # часы места — его же виды
            self._place_dug_since = 0.0
            dug = True
        if cur is None:
            self._place_publish(w, prev=prev, dug=True)
            self._place_tent, self._place_from = (None if known else w), prev
            self._place_n0 = int(pf.n) - 1
            self._place_prev = None
        else:
            self._place_publish(w, prev=cur, dug=dug)
        self._place_cur, self._place_known = w, known
        return {"view": f"p{w}"}

    def _place_publish(self, w: int, prev: "int | None", dug: bool) -> None:
        """Место — узлом «место:p» ядра (портрет ямы проекцией); смена места — долговременное ребро прежнее → новое.
        В окно — на старте и на вырытом виде, между ними узел держит `touch`; чанков и заряда узлу места окно не даёт."""
        bc = self.rt.substrate.belief_core
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = np.asarray(bc._project(look), dtype=float) % (2 * np.pi)
        bc.accrete_window([(f"место:p{w}", xt)], chunk_min=0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = np.asarray(bc._project(lp), dtype=float) % (2 * np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> dict:
        """«Где я»: {view, known — узнано при входе, а не просто записано, n_places[, ahead_confidence]}; {} — места нет.
        Ответ отдельный от «что вижу» (`docs/eye.md` §13)."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        out: dict = {"view": f"p{cur}", "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.rt.gaze.what_is_ahead()
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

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
