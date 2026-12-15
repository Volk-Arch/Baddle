"""Этаж места — КЛЕТКИ МЕСТА (O'Keefe & Dostrovsky 1971): клетка — сборка среды `место:#k`, её волна — проекция ОДНОГО вида
(раскладки периферии с поля), что её родил; виды в сумму клетки не копятся (⊗ место суммой видов: крупнейшее место 54 %
видов, `rejected.md`). Улица — континуум: сходство видов падает с ходом плавно (0.72 · 0.55 · 0.46 · 0.33 · 0.17 на 0…3 ·
3…10 · 10…20 · 20…40 · 40…80 м, `carla_live2048`) — дискретного места с границей в ней нет, клетки её мостят. Клетка
отвечает виду СВОИМИ АФФЕРЕНТАМИ — раскладкой, на которой родилась (вход коры в гиппокамп прямо: Hartley et al. 2000;
Bush et al. 2014), не фазой среды: 256 фаз съедают разницу соседей (раскладки клеток в 1.5 м расходятся на 0.02, шум
проекции — 0.06; ведущий фазой среды верен в 75 % видов, раскладкой — в 96 %, `rejected.md`). Клетка дорожки
НАПРАВЛЕННАЯ (McNaughton, Barnes & O'Keefe 1983; Muller et al. 1994): отвечает, лишь когда курс тела (интеграл своих
каналов, `Body.heading`) — в полуширине настройки клеток направления головы от курса её рождения, cos Δ > ½ (Taube, Muller &
Ranck 1990): похожая улица, пройденная поперёк или навстречу, — не она; курс живёт в системе тела — переякорения направления
по виду (Knierim, Kudrimoti & McNaughton 1995) нет. Где тело — клетка своего курса, ответившая сильнее всех, если её ответ
выступает из ряда ответов ДРУГИХ МЕСТ — клеток всех курсов, которых её поле не накрывает (Hampel 1974): поле клетки —
прожитое сходство видов через шаг, и что лежит в нём — её дубликаты и соседи — то же место, не соперник; нулевая гипотеза
узнавания — другие места, а не своё же скопление (⊗ 10-27: ряд из всех клеток — дубликаты поднимали бар, бар рождал
дубликаты: улица 18 · 11 · 10 клеток за круг при баре 0.875 → 0.901 → 0.939, лучшая — в 3 м от тела в 89…100 %; ряд
лишь своего курса — одна улица, лучшая не выступает; без курса противоположная сторона узнавалась за эту — 31 % узнаний
дальше 20 м; пакет пути запаздывал или обгонял тело — место записи 59…45 % при чужих 21…36 %), — и поле её накрывает
вид. Клетка, рождённая за τ среды, — настоящее, не память (где тело только что
было), и не отвечает; не узнана — новая клетка. «Где я» — клетка, которую прочёл последний вид; «что впереди» — куда ведёт «что за чем» клеток (предшествование
прожитого — Blum & Abbott 1996; Foster & Wilson 2007); вещь в месте — со-присутствие, поток, не ворота. Знакомость вида
(парагиппокампальная кора, `memory/perirhinal`) — рту и «где я». Часы места — СВОИ: вид раз на высоту глаза хода
(`Body.walked`; O'Keefe & Nadel 1978; Buzsáki 2002), стоя — нет; между видами вход клетки длится (тело всё ещё видит её
раскладку); разрыв мира делает вид должным сразу (Jezek et al. 2011). Раскладку своего вида клетка держит — ответу и
ожиданию взгляду (`next_layout`)."""
from __future__ import annotations

import numpy as np

from house.laws import HALF_SATURATED, Lived, out_of_ordinary, unit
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
        self._course: dict = {}            # клетка → курс тела при её рождении, рад — клетка дорожки направленная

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
        return None if self._here is None else self.rt.substrate.belief_core.now().key(self._here)

    def ahead(self) -> list:
        """Что ждётся за клеткой, где тело, — клетки, к которым ведёт её «что за чем», долями. → [(клетка, доля)]."""
        here = self.where()
        return [] if here is None else self.rt.substrate.belief_core.now().after(here, PLACE)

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
        популяция клеток (`read`) — вид входит в среду ключом клетки (`BeliefCore.input`; новая — без ключа). Между видами
        вход клетки длится своей волной. → где тело (клетка | None)."""
        from house.laws import TORN
        rt, bc = self.rt, self.rt.substrate.belief_core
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
            here = self._here = self.read(v, x)
        elif here is not None:
            bc.input(PLACE, None, rt._clock, rt._clock + rt._frame_dt, onset=False, key=here)
        return here

    def read(self, v, x) -> str:
        """ВИД МЕСТА (`v` — единичная раскладка, `x` — её код коры) читает популяция клеток их афферентами: ответ клетки —
        сходство вида с раскладкой, на которой она родилась; клетка, рождённая за τ среды (`TAU_S`), — где тело только что
        было, не отвечает; отвечают лишь клетки своего курса (клетка дорожки направленная). Поле клетки — нижний хвост
        прожитого сходства видов через шаг (улица — континуум, клетки её мостят). Узнана клетка своего курса, ответившая
        сильнее всех, если её поле накрывает вид и её ответ выступает из ряда ответов других мест — клеток, которых её поле
        не накрывает (`out_of_ordinary`). Новая клетка: её волна — проекция кода коры (общее улицы её не несёт); клетка стоит с рождения — поле одним плато
        (BTSP — Bittner et al. 2017). Вид входит в среду ключом клетки (`BeliefCore.input`; новая — без ключа, своей
        волной). → клетка, где тело."""
        rt, bc = self.rt, self.rt.substrate.belief_core
        t0, t1 = rt._clock, rt._clock + rt._frame_dt
        if self._back[0] is not None:
            self._steps.add(float(self._back[0] @ v), float(self._seen))
        self._back, self._seen = (self._back[1], v), self._seen + 1
        now, course = bc.lived_to, self.rt.body.heading
        old = [k for k in self._views if k not in self._born or self._born[k] <= now - TAU_S]
        if len(old) > 1 and self._steps.lived:
            V = np.stack([self._views[k] for k in old])
            s, field = V @ v, self._steps.width()
            mine = np.array([np.cos(course - self._course[k]) > HALF_SATURATED for k in old])
            j = int(np.argmax(np.where(mine, s, -np.inf)))
            others = s[V @ V[j] < field]                              # другие места — её поле их не накрывает
            if mine[j] and float(s[j]) >= field and (others.size == 0 or float(s[j]) > out_of_ordinary(others)):
                return bc.input(PLACE, None, t0, t1, key=old[j])
        born = bc.input(PLACE, bc.project(x), t0, t1)
        self._views[born], self._born[born], self._course[born] = v, now, course
        return born

    def where_am_i(self) -> "tuple | None":
        """«Где я» → (знакомость последнего вида ∈ [0, 1], ждётся ли за клеткой прожитое) или None — места нет. Ответ отдельный
        от «что вижу» (`docs/eye.md` §13)."""
        if self.where() is None:
            return None
        return self._fam, bool(self.ahead())

    def to_dict(self) -> dict:
        """Кора места и раскладки его клеток — для связки."""
        return {"cortex": self.cortex.to_dict(), "steps": self._steps.to_list(),
                "views": {k: np.round(v, 6).astype(float).tolist() for k, v in self._views.items()},
                "courses": {k: float(c) for k, c in self._course.items()}}

    def wake(self, d: dict) -> None:
        """Пробуждение от связки: тело просыпается нигде, клетки — старше всякого τ; раскладки другой ширины — отказ вслух
        (молча загрузка прошла бы и упала позже, в `read`)."""
        self.cortex.restore(d["cortex"])
        self._steps.restore(d["steps"])
        views = {str(k): np.asarray(v, dtype=np.float32) for k, v in d["views"].items()}
        if any(v.size != self.layout_width() for v in views.values()):
            raise ValueError(f"place layouts of another width (now {self.layout_width()})")
        self._views = views
        self._course = {str(k): float(c) for k, c in d["courses"].items()}
