"""Ядро вещей (периринальная кора: «что это» без «где» и без слова): ямы из целых видов, объектные файлы в системе
головы, чтение оседанием. `dig` — виды одного осмотра в одну яму, по непрерывности или по слову учителя, не по
сходству; `read` — лучевой конец `softmin_ε` (`docs/eye.md` §13) с краем бассейна по норме одного шага вещи;
`step` — файлы едут с миром и живут его объяснённостью; `night` — прожитое ослабевает (`core.primitives.downscaled`).
Отвергнутые формы (мягкое чтение, след файла с памятью, нуль как средний вид …) — `planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from core.belief import Belief, unit as _unit
from core.belief_core import _DURABLE_REM_FACTOR, _DURABLE_REM_FLOOR
from core.phase_memory import adaptive_resonance_threshold
from core.primitives import Lived
from core.suppression_posterior import HALF_SATURATED

#: норма одного шага — окно и минимум те же, что у события мира (`_world_step`)
_STEP_WINDOW, _STEP_MIN = 120, 30


class ThingField(Belief):
    """Виды-аттракторы `V` (n × D) и их ямы `well` (n,) — члены вместилища `core.belief.Belief` (буфер, чтение
    оседанием, ночь); сверх них — объектные файлы ям: `where` (m × 2, рад в системе головы), `trace` (m,), прожитое
    `lived` (m,), протяжённость `extent` (m, рад) и поза тела при каждом виде `pose` (n × 3). Индекс ямы устойчив:
    ночь очищает виды, слот остаётся; ключ вещи в общем ядре — `t{индекс}`."""

    __slots__ = ("band", "_pose", "where", "trace", "lived", "extent", "steps", "_sum_all", "_sum_w", "_cnt_w")

    def __init__(self, band: float):
        Belief.__init__(self, 0, dtype=np.float32)
        self.band = float(band)                                   # полоса фовеи глаза, рад
        self._pose = np.zeros((0, 3), dtype=float)                # откуда увиден вид (x, y, курс; nan — не ведётся), буфер как у членов
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)                       # сумма всех видов — портрет за O(D)
        self._sum_w = np.zeros((0, 0))                    # сумма видов по ямам
        self._cnt_w = np.zeros(0)                         # видов по ямам
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)                    # протяжённость файла, рад — что нашла клетка запуска
        self.steps = Lived(_STEP_WINDOW, _STEP_MIN, 2.0 * 1.4826, robust=True, lower=True)            # cos «вид → следующий вид той же ямы» — норма одного шага

    # ── виды и ямы — члены вместилища (`Belief`: буфер с запасом, кортеж публикуется целиком); поза — рядом ──
    @property
    def n(self) -> int:
        return self.n_members

    @property
    def pose(self) -> np.ndarray:
        return self._pose[:self.n]

    @pose.setter
    def pose(self, a) -> None:
        self._pose = np.asarray(a, dtype=float)

    # ── суммы видов — портрет и средний вид за O(D), не за копию всего хранилища ──
    def _resum(self) -> None:
        """Бегущие суммы видов: всех и по ямам (⊕ счёт по ямам) — пересчёт с нуля после ночи и загрузки."""
        V, well = self._rows()
        m = int(self.where.shape[0])
        D = int(V.shape[1]) if V.ndim == 2 else 0
        self._sum_all = V.sum(axis=0, dtype=np.float64) if V.shape[0] else np.zeros(D)
        self._sum_w = np.zeros((m, D))
        self._cnt_w = np.bincount(well, minlength=m).astype(np.float64) if well.size else np.zeros(m)
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    # ── шаг мира: объектные файлы едут с миром и гаснут его остатком ─────────────────
    def step(self, shift_of, mu_of, attended: "int | None" = None) -> None:
        """Объектные файлы (Kahneman & Treisman) едут с миром и живут его объяснённостью. `shift_of(dirs)` — ход мира
        за кадр, (k × 2) → (k × 2) рад, тот же, что у стоячего поля (поворот ⊕ радиальный ход: ближние быстрее);
        `mu_of(dirs)` — доля необъяснённого мира, (k × 2) → (k,). `attended` — яма, чей файл весь шаг держал взгляд:
        внимание держит файл живым, что бы поле ни объяснило вокруг (иначе на повороте файл вещи под взглядом гаснет
        и поток роет новую яму на каждый кадр)."""
        if self.where.shape[0] == 0:
            return
        # едут только живые файлы: направление погасшего не читает никто, а новое рытьё его перепишет
        fin = np.isfinite(self.where).all(axis=1) & (self.trace > 0.0)
        if fin.any():
            self.where[fin] += np.asarray(shift_of(self.where[fin]), dtype=float).reshape(-1, 2)
        live = self.trace > 0.0
        if live.any():
            mu = np.clip(np.asarray(mu_of(self.where[live]), dtype=float), 0.0, 1.0)
            self.trace[live] = 1.0 - mu                          # жив, насколько мир здесь объяснён сейчас, без памяти
        if attended is not None and 0 <= int(attended) < self.trace.size and self.trace[int(attended)] > 0.0:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Самая живая яма, чей объектный файл накрывает направление `at` в своей протяжённости (не у́же полосы
        фовеи — иначе части крупной вещи роют по яме на часть) и ещё жив (мир объяснил больше половины); иначе
        `None`."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) \
            & np.isin(np.arange(self.where.shape[0]), self.alive())
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    # ── рыть ───────────────────────────────────────────────────────────────────────
    def dig(self, views, at=None, same: "int | None" = None, extent: float = 0.0, pose=None) -> int:
        """Виды одного осмотра → одна яма: `same` (по непрерывности или по слову) либо новая.
        Объектный файл ямы переписывается этим осмотром: направление `at`, след полный, протяжённость —
        не меньше `extent` (масштаб посадки прибытия — что нашла клетка запуска).
        `pose` — откуда тело видело эти виды (x, y, курс в его одометрии): файл места — путь тела, по точке на вид,
        и узнанный вид отдаёт назад и точку, и курс."""
        vs = [_unit(v) for v in (views or []) if v is not None and np.any(np.asarray(v))]
        if not vs:
            raise ValueError("осмотр без единого вида")
        D = vs[0].size
        Vb, wb = self._rows()
        k = int(Vb.shape[0])
        if same is None or int(same) >= self.where.shape[0]:
            same = int(self.where.shape[0])
            self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
            self.trace = np.append(self.trace, 0.0)
            self._sum_w = np.vstack([self._sum_w, np.zeros((1, D))]) if self._sum_w.shape[1] == D else np.zeros((self.where.shape[0], D))
            self._cnt_w = np.append(self._cnt_w, 0.0)
            self.lived = np.append(self.lived, 0.0)
            self.extent = np.append(self.extent, 0.0)
        # норма одного шага меряется на себе: вид, легший в ту же яму, что и последний вид органа, отстоит от
        # него на шаг вещи — его cos к предшественнику и есть образец «та же, шагом позже»
        last = Vb[k - 1] if k and int(wb[k - 1]) == int(same) else None
        for v in vs:
            if last is not None:
                self.steps.add(float(last @ v))
            last = v
        m = len(vs)
        k0 = self.add(np.stack(vs), int(same))                   # члены — во вместилище (буфер с запасом)
        if self._pose.shape[0] < self.capacity():                # поза растёт с тем же запасом
            npz = np.full((self.capacity(), 3), np.nan)
            npz[:k0] = self._pose[:k0]
            self._pose = npz
        self._pose[k0:k0 + m] = np.full(3, np.nan) if pose is None else np.asarray(pose, dtype=float).ravel()[:3]
        if self._sum_all.size != D or self._sum_w.shape != (self.where.shape[0], D) or self._cnt_w.size != self.where.shape[0]:
            self._resum()                                        # ширина или число ям разошлись — пересчёт с нуля
        else:
            add = np.stack(vs).sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
            self._cnt_w[int(same)] += float(m)
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[same] = (float(at[0]), float(at[1]))
            self.trace[same] = 1.0
            self.extent[same] = max(float(self.extent[same]), float(extent or 0.0))
        self.lived[same] += 1.0
        return int(same)

    # ── читать: лучевой конец — выживает один ───────────────────────────────────────
    def read(self, views, among=None, upto: "int | None" = None,
             steps=None) -> "tuple[int | None, float, np.ndarray, int | None]":
        """(яма, доля массы в ней, массы по ямам, аттрактор). Каждый вид садится к ближайшему аттрактору
        (`argmax` — запись случившегося оседания на лучевом конце), его яма берёт массу вида; `аттрактор` —
        вид ямы-победителя, к которому осел последний вид (у места он помнит, откуда был увиден).
        `among` — ямы-кандидаты (напр. те, чей файл накрывает положение тела): чтение только среди них.
        Никто (`None`): лучший аттрактор победителя лежит дальше нормы одного шага (`steps`) — вид не в
        бассейне; пока нормы нет (меньше `_STEP_MIN` шагов), вид садится к ближайшему.
        `upto`, `steps` — читать орган таким, каким он был до рытья осмотра: первые `upto` видов при норме шага
        того мига (медленный путь конвейера читает позже, чем быстрый роет, — `Runtime._read_dug`)."""
        # край бассейна — норма одного шага вещи: медиана − 2σ (MAD, приведённая к σ); −∞, пока шагов мало
        bar = self.steps.width() if steps is None else adaptive_resonance_threshold(
            np.asarray(steps, dtype=float), sigma_k=2.0 * 1.4826, min_samples=_STEP_MIN, robust=True, lower_tail=True)
        return Belief.read(self, views, among=among, upto=upto, bar=bar, m=int(self.where.shape[0]))   # одно чтение дома

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы как есть (сумма средств, не ответ) — им место целит глаз и им же проецируется наверх;
        личность читается по членам, не по нему."""
        if self.n == 0 or int(w) >= self._cnt_w.size or self._cnt_w[int(w)] <= 0.0:
            return None
        return self._sum_w[int(w)] / self._cnt_w[int(w)]           # из бегущих сумм

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет ямы для общего ядра — суперпозиция её видов, декоррелированная против средней вещи: наверх идёт
        то, чем эта вещь отличается от всего виденного (разделение образов, зубчатая извилина). Виды разных вещей
        делят общую форму спектра, и без вычитания среднего направленное ребро одной вещи читалось бы у всех. Одна
        яма — портрет есть сама суперпозиция."""
        w = int(w)
        if self.n == 0 or w >= self._cnt_w.size or self._cnt_w[w] <= 0.0:
            return None
        own = self._sum_w[w] / self._cnt_w[w]                      # из бегущих сумм, не из копий хранилища
        n_rest = float(self._cnt_w.sum() - self._cnt_w[w])
        if n_rest <= 0.0:
            return _unit(own)
        return _unit(own - (self._sum_all - self._sum_w[w]) / n_rest)

    # ── ночь ───────────────────────────────────────────────────────────────────────
    def night(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Прожитое ослабевает; яма ниже пола уходит вместе со своими видами. Наружу — ушедшие."""
        if self.where.shape[0] == 0:
            return []
        from core.primitives import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        if gone:
            keep = ~np.isin(self.well, gone)
            self._pose = self.pose[keep].copy()
            self.keep(keep)
            self.trace[gone] = 0.0
            self.lived[gone] = 0.0
            self._resum()
        return gone

    def mass(self) -> float:
        """Сумма прожитого по ямам — доля этого поля в давлении сна."""
        return float(self.lived.sum()) if self.lived.size else 0.0

    # ── переживает перезапуск ─────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"band": self.band, **self.members_to_dict(), "pose": self.pose.tolist(),
                "where": self.where.tolist(), "trace": self.trace.tolist(), "lived": self.lived.tolist(),
                "extent": self.extent.tolist(), "steps": self.steps.to_list()}   # норма шага — часть органа

    @classmethod
    def from_dict(cls, d: dict) -> "ThingField":
        t = cls(float(d["band"]))
        t.members_from_dict(d)
        q = np.asarray(d.get("pose") or [], dtype=float)
        t._pose = q if q.ndim == 2 and q.shape[0] == t.n else np.full((t.n, 3), np.nan)
        w = np.asarray(d.get("where") or [], dtype=float)
        t.where = w if w.ndim == 2 else np.zeros((0, 2), dtype=float)
        t.trace = np.asarray(d.get("trace") or [], dtype=float)
        t.lived = np.asarray(d.get("lived") or [], dtype=float)
        t.extent = np.asarray(d.get("extent") or [0.0] * t.lived.size, dtype=float)
        t.steps.restore(d.get("steps") or [])
        t._resum()
        return t
