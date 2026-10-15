"""Этаж места — КЛЕТКИ МЕСТА (O'Keefe & Dostrovsky 1971): клетка — вид новой земли (раскладка периферии с поля); «где я» —
клетка, к которой оседает вид (завершение образа — CA3), «что вокруг» — все клетки, что его читают (сцена — контекст вещи:
объект-в-месте, Gaffan 1994). Улица — континуум: сходство видов падает с ходом плавно (0.72 · 0.55 · 0.46 · 0.33 · 0.17 на 0…3 ·
3…10 · 10…20 · 20…40 · 40…80 м, `carla_live2048`, 10-15) — дискретного места с границей в ней нет (⊗ ямы мест, `rejected.md`).
Узнаёт клетка старше того, что среда ещё держит (τ среды: где тело только что было, — не узнавание), читает — не ниже нижнего
хвоста прожитого шага мира (сходства соседних видов: гладкость самой улицы, не решения органа); новая клетка вербуется, если
узнанное не ближе обычного шага (медиана — завершение образа, а не дубль). Часы места — СВОИ: вид раз на высоту глаза хода
(`Body.walked`; O'Keefe & Nadel 1978; Buzsáki 2002), стоя — нет; разрыв мира делает вид должным сразу (Jezek et al. 2011).
Ночь спускает прожитое клеток законом дома; клетка ниже пола уходит. Наружу — `where` (клетка ⊕ сцена) и `where_am_i`.
"""
from __future__ import annotations

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, Lived, downscaled, unit

#: окно нормы шага, в видах (вид = высота глаза хода)
_PLACE_STEP_VIEWS = 120.0
#: сколько шагов прожить до своей нормы
_STEP_MIN = 30


class PlaceCells:
    """Клетки места: единичные виды `V` (n × D, float32; без проекции — она съела бы разницу похожих) с постоянными номерами
    `id`, часом рождения `born` (с мира) и прожитым `lived` (сколько раз клетку узнали, с рождения); норма шага `steps` (cos
    соседних видов; часы — свои виды). Простые массивы под замком ядра, ширина — от рождения."""

    __slots__ = ("_V", "_id", "_born", "lived", "n", "next", "steps")

    def __init__(self, span: float, width: int):
        self._V = np.zeros((16, int(width)), dtype=np.float32)
        self._id = np.zeros(16, dtype=np.int64)
        self._born = np.zeros(16, dtype=float)
        self.lived = np.zeros(16, dtype=float)
        self.n = 0
        self.next = 0
        self.steps = Lived(float(span), _STEP_MIN, lower=True)

    @property
    def V(self) -> np.ndarray:
        return self._V[:self.n]

    @property
    def ids(self) -> np.ndarray:
        return self._id[:self.n]

    def add(self, v, at: float) -> int:
        """Новая клетка вида `v` (единичный), рождённая в `at` (с мира). → её номер."""
        k = self.n
        if k == self._V.shape[0]:                                    # учёт, не физика: вдвое
            g = max(16, k)
            self._V = np.concatenate([self._V, np.zeros((g, self._V.shape[1]), dtype=np.float32)])
            self._id = np.concatenate([self._id, np.zeros(g, dtype=np.int64)])
            self._born = np.concatenate([self._born, np.zeros(g)])
            self.lived = np.concatenate([self.lived, np.zeros(g)])
        self._V[k], self._id[k], self._born[k], self.lived[k] = v, self.next, float(at), 1.0
        self.n, self.next = k + 1, self.next + 1
        return int(self._id[k])

    def read(self, v, older: float) -> tuple:
        """Вид `v` оседает к ближайшей клетке, рождённой не позже `older` (с мира), если она читает его не ниже нижнего
        хвоста прожитого шага; нормы нет — не читает никто. → (номер | None, cos)."""
        if not self.steps.lived:
            return None, 0.0
        old = np.flatnonzero(self._born[:self.n] <= float(older))
        if not old.size:
            return None, 0.0
        c = self.V[old] @ v
        j = int(np.argmax(c))
        return (int(self._id[old[j]]), float(c[j])) if c[j] >= self.steps.width() else (None, float(c[j]))

    def scene(self, v) -> frozenset:
        """Клетки, что читают вид `v` (не ниже нижнего хвоста шага), — что вокруг; нормы нет — никого."""
        if not self.steps.lived or not self.n:
            return frozenset()
        return frozenset(self.ids[self.V @ v >= self.steps.width()].tolist())

    def view_of(self, cid: int) -> "np.ndarray | None":
        k = np.flatnonzero(self.ids == int(cid))
        return self.V[int(k[0])] if k.size else None

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> int:
        """Прожитое ослабевает (`downscaled`); клетка ниже `floor` уходит; норма шага держит возраст своих величин. → сколько
        ушло."""
        lv = downscaled(self.lived[:self.n], factor, floor)
        keep = lv >= float(floor)
        k = int(keep.sum())
        gone = self.n - k
        for a in ("_V", "_id", "_born"):
            arr = getattr(self, a)
            arr[:k] = arr[:self.n][keep]
        self.lived[:k] = lv[keep]
        self.n = k
        self.steps.restore(self.steps.to_list())
        return gone

    def mass(self) -> float:
        """Сумма прожитого — доля в давлении сна."""
        return float(self.lived[:self.n].sum())

    def to_dict(self) -> dict:
        return {"span": float(self.steps.span), "V": self.V.tolist(), "id": self.ids.tolist(),
                "lived": self.lived[:self.n].tolist(), "next": int(self.next), "steps": self.steps.to_list()}

    @classmethod
    def from_dict(cls, d: dict, width: int) -> "PlaceCells":
        """Клетки из связки: все рождены до сна — среда их не держит."""
        t = cls(float(d["span"]), width)
        V = np.asarray(d["V"], dtype=np.float32).reshape(-1, int(width))
        n = V.shape[0]
        t._V, t._id = V, np.asarray(d["id"], dtype=np.int64)
        t._born, t.lived = np.full(n, -np.inf), np.asarray(d["lived"], dtype=float)
        t.n, t.next = n, int(d["next"])
        t.steps.restore(d["steps"])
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
        self._cells = PlaceCells(_PLACE_STEP_VIEWS, self.layout_width())
        self._here = None                  # клетка, где тело
        self._known = False                # клетка узнана (не рождена этим видом)
        self._scene: frozenset = frozenset()
        self._prev = None                  # прошлый вид — образец шага мира
        self._walked = None                # высот глаза
        self._since = 0.0                  # ход от последнего вида, высот глаза

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки (`layout`)."""
        from vision.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def where(self) -> tuple:
        """Где тело → (клетка | None, сцена — клетки, что читают нынешний вид)."""
        return self._here, self._scene

    def ahead(self) -> "int | None":
        """Что ждётся за узнанной клеткой — клетка, рождённая вслед за ней на том проходе (порядок прожитого); не узнано или
        за ней ничего — None."""
        if not self._known or self._here is None:
            return None
        nxt = int(self._here) + 1
        return nxt if self._cells.view_of(nxt) is not None else None

    def next_layout(self) -> "np.ndarray | None":
        """Раскладка того, что ждётся впереди (`ahead`) — взгляду: там мир меняется в знакомое; None — ничего не ждётся. Раз на
        миг, до шага мира (зовущий держит `rt._core`)."""
        a = self.ahead()
        return None if a is None else self._cells.view_of(a)

    @staticmethod
    def mismatch(hv, want) -> "np.ndarray | None":
        """Расхождение карты головы (`hv`: внешняя треть колец, громкость мод единичным вектором) с раскладкой, которая
        ждётся (`want`, `next_layout`), назад на клетки взгляда: там мир меняется в знакомое — взгляду. None — ничего не
        ждётся."""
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
        """Прожитое клеток — его спускает ночь."""
        return self._cells.mass()

    def moment(self, f, walked: float, surprise: float, when: float) -> "int | None":
        """Миг места на СВОИХ часах: вид раскладки `f` (`layout`) — раз на высоту глаза хода (`walked`, высот глаза), в час
        мира `when`; между видами клетка лишь держится. Вид оседает к клетке старше τ среды, что его читает (узнал), — иначе
        «где я» — новая клетка; новая клетка вербуется и тогда, когда узнанное не ближе обычного шага; сцена — клетки, что
        читают вид. Разрыв мира (`surprise` от `TORN`) — вид должен сразу. Стоя клетки не рождаются и не узнаются.
        → где тело (клетка)."""
        from house.laws import TORN
        from memory.field import TAU_S
        cells = self._cells
        if self._walked is not None:
            self._since += max(0.0, float(walked) - self._walked)
        self._walked = float(walked)
        if float(surprise) >= TORN:
            self._since = max(self._since, 1.0)
        if self._since < 1.0 or not np.any(f):
            return self._here
        self._since = 0.0
        v = unit(f)
        if self._prev is not None:
            cells.steps.add(float(self._prev @ v), float(cells.next))    # гладкость самой улицы — соседние виды
        self._prev = v
        cid, c = cells.read(v, float(when) - TAU_S)
        close = cid is not None and cells.steps.center() is not None and c >= float(cells.steps.center())
        if cid is not None:
            cells.lived[int(np.flatnonzero(cells.ids == cid)[0])] += 1.0
        born = None if close else cells.add(v, float(when))
        self._here, self._known = (cid, True) if cid is not None else (born, False)
        self._scene = cells.scene(v) | {self._here}
        return self._here

    def where_am_i(self) -> "tuple | None":
        """«Где я» → (знакомое — клетка узнана, ждётся ли за ней прожитое) или None — места нет. Ответ отдельный от «что
        вижу» (`docs/eye.md` §13)."""
        if self._here is None:
            return None
        return self._known, self.ahead() is not None

    def sleep_places(self) -> dict:
        """Ночь клеток места: прожитое спускается, клетки ниже пола уходят. → {"scene_views": {pruned, left}}."""
        gone = self._cells.night()
        if self._here is not None and self._cells.view_of(self._here) is None:
            self._here, self._known = None, False
        return {"scene_views": {"pruned": gone, "left": self._cells.n}}

    def to_dict(self) -> dict:
        """Клетки места для связки."""
        return self._cells.to_dict()

    def wake(self, d: dict) -> list:
        """Пробуждение от связки: тело просыпается нигде (приор сна узнавал бы им новые виды); клетки другой раскладки
        просыпаются холодными. → заметки вслух."""
        if d["V"] and len(d["V"][0]) != self.layout_width():
            return [f"place cells of layout width {len(d['V'][0])} (now {self.layout_width()}) wake cold"]
        self._cells = PlaceCells.from_dict(d, self.layout_width())
        return []
