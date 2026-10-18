"""Этаж места — КЛЕТКИ МЕСТА (O'Keefe & Dostrovsky 1971): клетка — сборка среды `место:#k`, её волна — проекция ОДНОГО вида
(раскладки периферии с поля), что её родил; виды в сумму клетки не копятся (⊗ место суммой видов: крупнейшее место 54 %
видов, `rejected.md`). Улица — континуум: сходство видов падает с ходом плавно (0.72 · 0.55 · 0.46 · 0.33 · 0.17 на 0…3 ·
3…10 · 10…20 · 20…40 · 40…80 м, `carla_live2048`) — дискретного места с границей в ней нет, клетки её мостят. Клетка
отвечает виду СВОИМИ АФФЕРЕНТАМИ — раскладкой, на которой родилась (вход коры в гиппокамп прямо: Hartley et al. 2000;
Bush et al. 2014), не фазой среды: 256 фаз съедают разницу соседей (раскладки клеток в 1.5 м расходятся на 0.02, шум
проекции — 0.06; ведущий фазой среды верен в 75 % видов, раскладкой — в 96 %, `rejected.md`). Где тело — клетка, ответившая
сильнее всех, если её ответ выступает из ряда ответов прочих (второй свидетель градуированного входа среды —
`BeliefCore.recall`; Hampel 1974); клетка, рождённая за τ среды, — настоящее, не память (где тело только что было), и не
отвечает, и ответ держится полем клетки — не ниже нижнего хвоста прожитого сходства видов через шаг; не узнана — новая
клетка. «Где я» — клетка, которую прочёл последний вид; «что впереди» — куда ведёт «что за чем» клеток (предшествование
прожитого — Blum & Abbott 1996; Foster & Wilson 2007); вещь в месте — со-присутствие, поток, не ворота. Знакомость вида
(парагиппокампальная кора, `memory/perirhinal`) — рту и «где я». Часы места — СВОИ: вид раз на высоту глаза хода
(`Body.walked`; O'Keefe & Nadel 1978; Buzsáki 2002), стоя — нет; между видами вход клетки длится (тело всё ещё видит её
раскладку); разрыв мира делает вид должным сразу (Jezek et al. 2011). Раскладку своего вида клетка держит — ответу и
ожиданию взгляду (`next_layout`)."""
from __future__ import annotations

import numpy as np

from house.laws import Lived, out_of_ordinary, unit
from memory.field import PLACE, TAU_S
from memory.perirhinal import Familiarity

#: окно нормы шага, видов (вид — высота глаза хода) · сколько шагов прожить до неё
_STEP_VIEWS, _STEP_MIN = 120.0, 30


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
        self.cortex = Familiarity()        # парагиппокампальная кора: знакомость раскладки
        self._views: dict = {}             # клетка места → раскладка её вида (единичная) — её афференты
        self._born: dict = {}              # клетка → час среды рождения (проснувшиеся — старше всякого τ)
        self._steps = Lived(_STEP_VIEWS, _STEP_MIN, lower=True)   # сходство видов через шаг — поле клетки, на часах видов
        self._back = (None, None)          # два прошлых вида
        self._seen = 0                     # видов прожито — часы нормы шага
        self._fam = 0.0                    # знакомость последнего вида — рту
        self._walked = None                # высот глаза
        self._since = 0.0                  # ход от последнего вида, высот глаза
        self._here = None                  # клетка, которую прочёл последний вид, — где тело

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки (`layout`)."""
        from vision.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def prepare(self, f) -> None:
        """Проектор раскладки — вне замка ядра (строить дорого; под замком только читается)."""
        self.rt.substrate.belief_core.prepare(int(np.asarray(f).size))

    def where(self) -> "str | None":
        """Где тело — клетка, которую прочёл последний вид (между видами её вход длится), пока она жива в среде; None —
        нигде."""
        h = self._here
        return h if h is not None and h in self.rt.substrate.belief_core else None

    def ahead(self) -> list:
        """Что ждётся за клеткой, где тело, — клетки, к которым ведёт её «что за чем», долями. → [(клетка, доля)]."""
        here = self.where()
        return [] if here is None else self.rt.substrate.belief_core.after(here, PLACE)

    def next_layout(self) -> "np.ndarray | None":
        """Раскладка того, что ждётся впереди, — взгляду: суперпозиция раскладок следующих клеток долями их «что за чем»
        (популяция, не победитель); None — ничего не ждётся. Раз на миг, до шага мира (зовущий держит `rt._core`)."""
        ahead = [w * self._views[k] for k, w in self.ahead() if k in self._views]
        return np.sum(ahead, axis=0) if ahead else None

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

    def moment(self, f, walked: float, surprise: float) -> "str | None":
        """Миг места на СВОИХ часах под замком ядра: вид раскладки `f` (`layout`) — раз на высоту глаза хода (`walked`, высот
        глаза); разрыв мира (`surprise` от `TORN`) — вид должен сразу. Вид проживает кора (знакомость — до учёбы) и читает
        популяция клеток (`read`). Между видами вход клетки длится своей волной. → где тело (клетка | None)."""
        from house.laws import TORN
        if self._walked is not None:
            self._since += max(0.0, float(walked) - self._walked)
        self._walked = float(walked)
        if float(surprise) >= TORN:
            self._since = max(self._since, 1.0)
        here = self.where()
        if self._since >= 1.0 and np.any(f):
            self._since = 0.0
            v = unit(f)
            x = self.cortex.code(v)
            self._fam = self.cortex.live(x)
            here = self._here = self.read(v, x)[0]
        if here is not None:
            self.rt.sense([(here, None)])
        return here

    def read(self, v, x) -> tuple:
        """ВИД МЕСТА (`v` — единичная раскладка, `x` — её код коры) читает популяция клеток их афферентами: ответ клетки —
        сходство вида с раскладкой, на которой она родилась; клетка, рождённая за τ среды (`TAU_S`), — где тело только что
        было, не отвечает. Узнана — клетка, ответившая сильнее всех, если её ответ выступает из ряда ответов прочих
        (`out_of_ordinary`) и держится её полем — не ниже нижнего хвоста прожитого сходства видов через шаг (поле клетки
        накрывает соседние виды; улица — континуум, клетки её мостят); не узнана — новая клетка: её волна — проекция кода
        коры (общее улицы её не несёт), её захватывает новизна (Moncada & Viola 2007). Ночь снимает клетки в среде — их
        ответа больше нет. → (клетка, где тело; узнана ли)."""
        bc = self.rt.substrate.belief_core
        self._views = {k: w for k, w in self._views.items() if k in bc}
        if self._back[0] is not None:
            self._steps.add(float(self._back[0] @ v), float(self._seen))
        self._back, self._seen = (self._back[1], v), self._seen + 1
        now = bc.lived_to
        old = [k for k in self._views if k not in self._born or self._born[k] <= now - TAU_S]
        if len(old) > 1 and self._steps.lived:
            s = np.stack([self._views[k] for k in old]) @ v
            j = int(np.argmax(s))
            if float(s[j]) > out_of_ordinary(np.delete(s, j)) and float(s[j]) >= self._steps.width():
                return old[j], True
        born = bc.recruit(PLACE, bc.project(x))
        bc.capture(born)
        self._views[born], self._born[born] = v, now
        return born, False

    def where_am_i(self) -> "tuple | None":
        """«Где я» → (знакомость последнего вида ∈ [0, 1], ждётся ли за клеткой прожитое) или None — места нет. Ответ отдельный
        от «что вижу» (`docs/eye.md` §13)."""
        if self.where() is None:
            return None
        return self._fam, bool(self.ahead())

    def to_dict(self) -> dict:
        """Кора места и раскладки клеток, живых в среде, — для связки."""
        bc = self.rt.substrate.belief_core
        return {"cortex": self.cortex.to_dict(), "steps": self._steps.to_list(),
                "views": {k: np.round(v, 6).astype(float).tolist() for k, v in self._views.items() if k in bc}}

    def wake(self, d: dict) -> list:
        """Пробуждение от связки: тело просыпается нигде, клетки — старше всякого τ; раскладки другой ширины просыпаются
        холодными (клетки в среде живут без ответа и ожидания взгляду). → заметки вслух."""
        self.cortex.restore(d["cortex"])
        self._steps.restore(d["steps"])
        views = {str(k): np.asarray(v, dtype=np.float32) for k, v in d["views"].items()}
        if any(v.size != self.layout_width() for v in views.values()):
            return [f"place layouts of another width (now {self.layout_width()}) wake cold"]
        self._views = views
        return []
