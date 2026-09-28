"""Два органа памяти зрения. МЕСТА — поле ям (`ThingField`): ямы из целых видов, чтение оседанием (`read` — лучевой
конец `softmin_ε`, `docs/eye.md` §13, с краем бассейна по норме одного шага), `dig` — виды одного осмотра в одну яму,
`night` — прожитое ослабевает (`core.primitives.downscaled`). ВЕЩИ — без альбома (09-20): объектные файлы в системе головы
(`ObjectFiles`: едут с миром и живут его объяснённостью) ⊕ знакомость вида по словам (`Familiar`: узнаёт, а вспомнить не
может). Отвергнутые формы (альбом видов вещи, мягкое чтение, след файла с памятью …) — `planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from core.belief import Belief, unit as _unit
from core.belief_core import _DURABLE_REM_FACTOR, _DURABLE_REM_FLOOR
from core.primitives import BODY_WINDOW_S, Lived
from core.suppression_posterior import HALF_SATURATED

#: норма одного шага: сколько шагов нужно прожить, прежде чем она своя (окно в своей единице объявляет орган:
#: секунды мира у вещи — как у события мира, виды у места)
_STEP_MIN = 30
#: запись при виде: x · y · курс · прожитая кривизна отрезка, что привёл к виду · длина этого отрезка (путь тела)
_POSE_W = 5


class ThingField(Belief):
    """Виды-аттракторы `V` (n × D) и их ямы `well` (n,) — члены вместилища `core.belief.Belief` (буфер, чтение
    оседанием, ночь); сверх них — объектные файлы ям: `where` (m × 2, рад в системе головы), `trace` (m,), прожитое
    `lived` (m,), протяжённость `extent` (m, рад) и запись тела при каждом виде `pose` (n × `_POSE_W`). Индекс ямы устойчив:
    ночь очищает виды, слот остаётся; ключ вещи в общем ядре — `t{индекс}`."""

    __slots__ = ("band", "_pose", "where", "trace", "lived", "extent", "steps", "_sum_all", "_sum_w", "place")

    def __init__(self, band: float, span: float):
        Belief.__init__(self, 0, dtype=np.float32)
        self.band = float(band)                                   # фовея глаза, рад
        # откуда увиден вид и что тело чувствовало, идя к нему: x · y · курс · кривизна прожитого отрезка (nan — не
        #   ведётся); буфер как у членов
        self._pose = np.zeros((0, _POSE_W), dtype=float)
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)                       # сумма всех видов — портрет за O(D)
        self._sum_w = np.zeros((0, 0))                    # сумма видов по ямам (счёт видов по ямам ведёт вместилище)
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)                    # протяжённость файла, рад — что нашла клетка запуска
        self.place = np.zeros(0, dtype=np.int64)                  # в каком месте вырыта яма (−1 — места не было): контекст чтения
        # cos «вид → следующий вид той же ямы» — норма одного шага; `span` — окно в единице органа (`dig(when=…)`)
        self.steps = Lived(float(span), _STEP_MIN, 2.0 * 1.4826, robust=True, lower=True)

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
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    # ── рыть ───────────────────────────────────────────────────────────────────────
    def dig(self, views, when: "float | None", at=None, same: "int | None" = None, extent: float = 0.0, pose=None,
            place: int = -1) -> int:
        """Виды одного осмотра → одна яма: `same` (по непрерывности или по слову) либо новая. `when` — момент
        осмотра в единице органа (секунды мира у вещи, виды у места): им стареет норма шага. `place` — место, в
        котором роется новая яма (контекст чтения: место подсказывает вещь, как путь подсказывает место).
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
            self.lived = np.append(self.lived, 0.0)
            self.extent = np.append(self.extent, 0.0)
            self.place = np.append(self.place, int(place))
        # норма одного шага меряется на себе: вид, легший в ту же яму, что и последний вид органа, отстоит от
        # него на шаг вещи — его cos к предшественнику и есть образец «та же, шагом позже»
        last = Vb[k - 1] if k and int(wb[k - 1]) == int(same) else None
        for v in vs:
            if last is not None:
                # часы нормы называет орган: место — свои виды (`when`), вещь — свои ШАГИ (`when=None`): у вещи вид
                #   ложится путём тела и большинство ям держат один вид — в окне видов шагов не набиралось
                self.steps.add(float(last @ v), float(when) if when is not None
                               else (self.steps._h[-1][0] + 1.0 if len(self.steps) else 0.0))
            last = v
        m = len(vs)
        k0 = self.add(np.stack(vs), int(same))                   # члены — во вместилище (буфер с запасом)
        if self._pose.shape[0] < self.capacity():                # поза растёт с тем же запасом
            npz = np.full((self.capacity(), _POSE_W), np.nan)
            npz[:k0] = self._pose[:k0]
            self._pose = npz
        row = np.full(_POSE_W, np.nan)
        if pose is not None:
            q = np.asarray(pose, dtype=float).ravel()[:_POSE_W]
            row[:q.size] = q
        self._pose[k0:k0 + m] = row
        if self._sum_all.size != D or self._sum_w.shape != (self.where.shape[0], D):
            self._resum()                                        # ширина или число ям разошлись — пересчёт с нуля
        else:
            add = np.stack(vs).sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
        self.attend(int(same), at, extent)
        return int(same)

    def attend(self, same: int, at=None, extent: float = 0.0) -> None:
        """Файл ямы `same` под взглядом этого мига: направление, полный след, протяжённость, прожитое — БЕЗ нового вида.
        Смотрит глаз каждый миг, а яма роется путём тела (`ThingFloor._dig_thing`): прожитое ямы — сколько на неё
        смотрели, а не сколько видов в ней лежит."""
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[same] = (float(at[0]), float(at[1]))
            self.trace[same] = 1.0
            self.extent[same] = max(float(self.extent[same]), float(extent or 0.0))
        self.lived[same] += 1.0

    def merge(self, old: int, new: int) -> None:
        """Яма `old` оказалась ямой `new`: её виды расширяют ту (край бассейна, увиденный иначе), прожитое
        складывается, объектный файл и слот `old` пустеют. Третий исход чтения рядом с «попал» и «никто»: похоже, но не
        совсем — не вторая яма на том же, а та же яма шире."""
        old, new = int(old), int(new)
        self.relabel(old, new)
        self._sum_w[new] += self._sum_w[old]
        self._sum_w[old] = 0.0
        self.lived[new] += self.lived[old]
        self.lived[old] = 0.0
        self.trace[old] = 0.0

    # ── читать: лучевой конец — выживает один ───────────────────────────────────────
    def read(self, views, among=None, upto: "int | None" = None,
             bar: "float | None" = None) -> "tuple[int | None, float, np.ndarray, int | None]":
        """(яма, доля массы в ней, массы по ямам, аттрактор). Каждый вид садится к ближайшему аттрактору
        (`argmax` — запись случившегося оседания на лучевом конце), его яма берёт массу вида; `аттрактор` —
        вид ямы-победителя, к которому осел последний вид (у места он помнит, откуда был увиден).
        `among` — ямы-кандидаты (напр. те, чей файл накрывает положение тела): чтение только среди них.
        Никто (`None`): лучший аттрактор победителя лежит дальше нормы одного шага (`steps`) — вид не в
        бассейне; пока нормы нет (меньше `_STEP_MIN` шагов), вид садится к ближайшему.
        `upto`, `bar` — читать орган таким, каким он был до рытья осмотра: первые `upto` видов при норме шага
        того мига (медленный путь конвейера читает позже, чем быстрый роет, — `Runtime._read_dug`)."""
        # край бассейна — норма одного шага вещи: медиана − 2σ (MAD, приведённая к σ); −∞, пока шагов мало
        if bar is None:
            bar = self.steps.width()
        return Belief.read(self, views, among=among, upto=upto, bar=bar, m=int(self.where.shape[0]))   # одно чтение дома

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы как есть (сумма средств, не ответ) — им место целит глаз и им же проецируется наверх;
        личность читается по членам, не по нему."""
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or int(w) >= self._sum_w.shape[0]:
            return None
        return self._sum_w[int(w)] / c                             # из бегущих сумм

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет ямы для общего ядра — суперпозиция её видов, декоррелированная против средней вещи: наверх идёт
        то, чем эта вещь отличается от всего виденного (разделение образов, зубчатая извилина). Виды разных вещей
        делят общую форму спектра, и без вычитания среднего направленное ребро одной вещи читалось бы у всех. Одна
        яма — портрет есть сама суперпозиция."""
        w = int(w)
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or w >= self._sum_w.shape[0]:
            return None
        own = self._sum_w[w] / c                                   # из бегущих сумм, не из копий хранилища
        n_rest = float(self.n - c)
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
        return {"band": self.band, "span": float(self.steps.span), **self.members_to_dict(), "pose": self.pose.tolist(),
                "where": self.where.tolist(), "trace": self.trace.tolist(), "lived": self.lived.tolist(),
                "extent": self.extent.tolist(), "place": self.place.tolist(),
                "steps": self.steps.to_list()}   # норма шага — часть органа

    @classmethod
    def from_dict(cls, d: dict) -> "ThingField":
        t = cls(float(d["band"]), float(d["span"]))
        t.members_from_dict(d)
        q = np.asarray(d.get("pose") or [], dtype=float)
        t._pose = q if q.ndim == 2 and q.shape == (t.n, _POSE_W) else np.full((t.n, _POSE_W), np.nan)
        w = np.asarray(d.get("where") or [], dtype=float)
        t.where = w if w.ndim == 2 else np.zeros((0, 2), dtype=float)
        t.trace = np.asarray(d.get("trace") or [], dtype=float)
        t.lived = np.asarray(d.get("lived") or [], dtype=float)
        t.extent = np.asarray(d.get("extent") or [0.0] * t.lived.size, dtype=float)
        t.place = np.asarray(d["place"], dtype=np.int64)
        t.steps.restore(d.get("steps") or [])
        t._resum()
        return t


class ObjectFiles:
    """Объектные файлы вещей (Kahneman & Treisman): направление в системе головы `where` (m × 2, рад), жизнь `trace`,
    протяжённость `extent`, прожитое `lived` (сколько на вещь смотрели) и место, где файл открыт. Видов файл НЕ хранит:
    «та же вещь» — непрерывность файла или слово учителя, узнавание — знакомость (`Familiar`). Индекс файла устойчив;
    ключ вещи в общем ядре — `t{индекс}`."""

    __slots__ = ("band", "where", "trace", "lived", "extent", "place")

    def __init__(self, band: float):
        self.band = float(band)                                   # фовея глаза, рад
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)
        self.place = np.zeros(0, dtype=np.int64)

    @property
    def n_wells(self) -> int:
        return int((self.lived > 0.0).sum())

    def alive(self) -> np.ndarray:
        return np.flatnonzero(self.lived > 0.0)

    def open(self, at=None, extent: float = 0.0, place: int = -1) -> int:
        """Новый файл под взглядом этого мига → его индекс."""
        w = int(self.where.shape[0])
        self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
        self.trace = np.append(self.trace, 0.0)
        self.lived = np.append(self.lived, 0.0)
        self.extent = np.append(self.extent, 0.0)
        self.place = np.append(self.place, int(place))
        self.attend(w, at, extent)
        return w

    def attend(self, w: int, at=None, extent: float = 0.0) -> None:
        """Файл `w` под взглядом этого мига: направление, полный след, протяжённость, прожитое."""
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[w] = (float(at[0]), float(at[1]))
            self.trace[w] = 1.0
            self.extent[w] = max(float(self.extent[w]), float(extent or 0.0))
        self.lived[w] += 1.0

    def step(self, shift_of, mu_of, attended: "int | None" = None) -> None:
        """Файлы едут с миром и живут его объяснённостью. `shift_of(dirs)` — ход мира за кадр, тот же, что у стоячего
        поля; `mu_of(dirs)` — доля необъяснённого мира. `attended` — файл, который весь шаг держал взгляд: внимание
        держит его живым, что бы поле ни объяснило вокруг. ⊗ Жизнь относительно обычного необъяснённого шага —
        `planning/rejected.md`."""
        if self.where.shape[0] == 0:
            return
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
        """Самый живой файл, накрывающий направление `at` в своей протяжённости (не у́же фовеи) и ещё живой
        (мир объяснил больше половины); иначе `None`."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) & (self.lived > 0.0)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    def night(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Прожитое ослабевает одним законом ночи; файл ниже пола уходит. Наружу — ушедшие."""
        if self.lived.size == 0:
            return []
        from core.primitives import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in np.flatnonzero((self.lived > 0.0) & (self.lived < float(floor)))]
        self.lived[gone] = 0.0
        self.trace[gone] = 0.0
        return gone

    def mass(self) -> float:
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        return {"band": self.band, "where": self.where.tolist(), "trace": self.trace.tolist(),
                "lived": self.lived.tolist(), "extent": self.extent.tolist(), "place": self.place.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectFiles":
        t = cls(float(d["band"]))
        w = np.asarray(d["where"], dtype=float)
        t.where = w if w.ndim == 2 else np.zeros((0, 2), dtype=float)
        t.trace = np.asarray(d["trace"], dtype=float)
        t.lived = np.asarray(d["lived"], dtype=float)
        t.extent = np.asarray(d["extent"], dtype=float)
        t.place = np.asarray(d["place"], dtype=np.int64)
        return t


#: анатомия зернистого слоя (периринальная кора, грибовидное тело: редкое случайное расширение входа): сколько зернистых
#: клеток, со скольких входов вида собирает каждая, сколько из них активны разом (k победителей)
_GRANULE, _FAN, _ACTIVE = 20000, 6, 400    # активны ~2% — как у клеток Кеньона; мерено на карточках 09-20: 50 → 64%, 400 → 70%, 2000 → 62%


def _device_unit(view):
    """Вид единичным вектором float64 там, где его читают (на устройстве, `adapters.eye._torch`): тензор взгляда — как есть,
    массив хоста — одной передачей; нулевой остаётся нулевым."""
    from adapters.eye import _torch
    torch, dev = _torch()
    v = (torch.as_tensor(np.asarray(view, dtype=np.float64), device=dev) if isinstance(view, np.ndarray) or not hasattr(view, "numel")
         else view).reshape(-1).double()
    n = torch.linalg.vector_norm(v)
    return torch.where(n > 1e-9, v / torch.clamp(n, min=1e-12), v)


class Familiar:
    """УЗНАВАНИЕ — ЗНАКОМОСТЬ, НЕ АЛЬБОМ (Игорь 09-19: «узнаём точно, а вспомнить не можем — хранится не картинка»). Вид
    проходит редкое случайное расширение (зернистый слой, активны сильнейшие), и у слова ослабляются веса клеток, которые
    сработали на его видах: память слова — `_GRANULE` бит, видов она не хранит и с числом взглядов не растёт (Bogacz &
    Brown 2003: ёмкость «видел / не видел» на порядки выше ёмкости воспроизведения). Вид кодируется тем, чем он отличается
    от среднего всего виденного (разделение образов: виды разных вещей делят общую форму спектра) — среднее одно, размера
    вида. Чтение: слово, чьей памяти вид знакомее всех, — если эта знакомость ИЗ РЯДА ВОН против ОБЫЧНОГО (`_ordinary`:
    знакомости, с которыми орган узнавал виды, — медиана ⊕ 2·1.4826·MAD за минуты тела): зазор узнавания растёт из
    собственного распределения органа, а не спускается числом (`docs/the-gap.ru.md`); иначе честное НИКТО. ⊗ Бар
    «не слабее подтверждённого» (`_sure`, нижний хвост знакомости видов, прожитых под своим словом, до 09-28) жил на
    непрерывности — виды той же вещи за секунды знакомы на 0.92, а та же вещь кругом позже на ~0.46, и рот молчал (своё 19
    из 412 на следующем круге); ⊗ выброс среди прочих слов (медиана ⊕ 2·MAD их знакомостей) — без бара ложное имя на 84%
    неназванного. Мерено 09-28 на сырье `carla_live2048` (своё / чужое на взглядах в названное, ложное на неназванном): норма
    обычного за ≥ 480 взглядов — 52…58% / 4…6% / 0…2% (за 120 — 11% / 7% / 6%: короткая норма садится на соседство).
    Живёт там же, где вид (на устройстве: вид мелких клеток — 108 тыс. чисел): зернистый слой, средний вид и биты слов — там, на
    хост едут только знакомости слов (⊗ до 09-27 — вид на хост каждый миг и слой на хосте)."""

    __slots__ = ("_gran", "_mean", "_n", "words", "_ordinary")

    def __init__(self) -> None:
        self._gran = None                          # зернистый слой: из каких входов вида собирает каждая зернистая клетка
        self._mean = None                          # средний вид всего виденного (единичные виды) — против него кодируется вид
        self._n = 0
        self.words: dict = {}                      # слово → биты: вес зернистой клетки ещё цел (True) или ослаблен его видами
        self._ordinary = Lived(BODY_WINDOW_S, _STEP_MIN, 2.0 * 1.4826, robust=True)   # знакомость узнаваемого — своему лучшему слову

    def _active(self, view, learn: bool):
        """Зернистые клетки, сработавшие на вид (номера на устройстве): вид против среднего виденного, k сильнейших."""
        import torch
        v = _device_unit(view)
        if self._mean is None or self._mean.shape[0] != v.shape[0]:
            self._mean, self._n, self._gran = torch.zeros_like(v), 0, None
        x = v - self._mean
        if learn:
            self._n += 1
            self._mean += (v - self._mean) / self._n
        code = torch.cat([torch.clamp(x, min=0.0), torch.clamp(-x, min=0.0)])
        if self._gran is None:
            self._gran = torch.as_tensor(np.random.default_rng(0).integers(0, code.shape[0], size=(_GRANULE, _FAN)),
                                         device=v.device)
        g = code[self._gran]
        s = g[:, 0]
        for k in range(1, _FAN):                     # сумма входов клетки подряд — как её складывает хост
            s = s + g[:, k]
        return torch.topk(s, _ACTIVE, sorted=False).indices

    def live(self, word: str, view) -> None:
        """Вид прожит под словом `word` (слово учителя или непрерывность названного файла): веса его клеток у слова
        ослабляются."""
        import torch
        a = self._active(view, learn=True)
        bits = self.words.get(word)
        if bits is None:
            bits = self.words[word] = torch.ones(_GRANULE, dtype=torch.bool, device=a.device)
        bits[a] = False

    def known(self, view) -> dict:
        """Знакомость вида каждому слову ∈ [0, 1] — доля сработавших клеток, чьи веса у слова ослаблены; одна передача на хост."""
        if not self.words:
            return {}
        import torch
        a = self._active(view, learn=False)
        names = list(self.words)
        f = (1.0 - torch.stack([self.words[w][a] for w in names]).double().mean(dim=1)).cpu().numpy()
        return {w: float(x) for w, x in zip(names, f)}

    def read(self, view, at: "float | None" = None) -> "tuple[str | None, float]":
        """(слово или None, знакомость вида этому слову ∈ [0, 1]): слово — если знакомость из ряда вон против обычного (пока
        обычное не прожито — никто). `at` — момент мира, когда чтение есть акт узнавания органа (осмотр, `ThingFloor._read_dug`):
        тогда знакомость проживается в обычное — после суда, не до; без `at` — чтение, ничего не пишущее (рот)."""
        fam = self.known(view)
        if not fam:
            return None, 0.0
        best = max(fam, key=fam.get)
        f = fam[best]
        out = f > self._ordinary.width()
        if at is not None:
            self._ordinary.add(f, float(at))
        return (best if out else None), f

    def to_dict(self) -> dict:
        return {"mean": None if self._mean is None else [float(a) for a in self._mean.cpu().numpy()], "n": int(self._n),
                "words": {w: np.packbits(b.cpu().numpy()).tobytes().hex() for w, b in self.words.items()},
                "ordinary": self._ordinary.to_list()}

    @classmethod
    def from_dict(cls, d: dict) -> "Familiar":
        from adapters.eye import _torch
        torch, dev = _torch()
        f = cls()
        f._mean = None if d["mean"] is None else torch.as_tensor(np.asarray(d["mean"], dtype=np.float64), device=dev)
        f._n = int(d["n"])
        f.words = {w: torch.as_tensor(np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:_GRANULE].astype(bool),
                                      device=dev)
                   for w, h in d["words"].items()}
        f._ordinary.restore(d["ordinary"])
        return f
