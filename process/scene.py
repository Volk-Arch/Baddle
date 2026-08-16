"""СЦЕНА — ОДНО ПРЕДСТАВЛЕНИЕ МИРА, ПОСТРОЕННОЕ ИЗ ПАРЫ ГЛАЗ ОДИН РАЗ ЗА ТИК.

⚠⚠⚠⚠ ПОВОД (рамка Игоря 08-16): «у нас две камеры стерео и всё — из них строишь что хочешь ОДИН
РАЗ, дальше операции задержки-сравнения». Сегодняшний день это подтвердил дословно: ни один из
пяти найденных дефектов не жил ВНУТРИ органа, все жили НА СТЫКАХ между представлениями.

    `figure × conf` вышло ТОЖДЕСТВОМ        ← кадр 144×256 против сетки поля 78×256
    у сетки оказалось ДВЕ ДЛИНЫ             ← углы против уже набранных данных
    моторный блок оборвался молча           ← гейт спрашивал `phi`, носитель стал `psi`
    объектный этаж даёт НОЛЬ предметов      ← `field.regions` не читает НИКТО
    дальность параллакса выбрасывается      ← `range_from_motion` отдаёт `z`, берут только `agree`

⇒ Лечится не пятью правками, а тем, что представление ОДНО. Здесь оно и заводится.

## СЕТКА — УГЛОВАЯ, И ОНА ЕДИНСТВЕННАЯ

У сетчатки всё живёт в УГЛАХ, а дальность есть свойство НАПРАВЛЕНИЯ, а не вторая решётка. Поэтому
здесь нет ни «кадра», ни «сетки поля»: есть `(θy, θx)` и по каждому направлению — что мы о нём
знаем. Пиксель вычисляется из угла у того источника, чей закон объявлен, а не наоборот.
⊗ Отсюда же исчезает целый класс: переносить между сетками нечего, потому что сетка одна.

## ТРИ СВИДЕТЕЛЬСТВА, И ГЛАВНОЕ ИЗ НИХ — НЕ МАТЧИНГ, А ГЕОМЕТРИЯ

    ПЛОСКОСТЬ ПОЛА — `z = 1/tanθ`, то есть НОМЕР СТРОКИ. Фокус сокращается, матчинга нет вовсе.
    ПАРА ГЛАЗ      — два глаза, один миг, база 64 мм постоянная ⇒ слепнет с дальностью.
    ХОД            — один глаз, два мига, база = мой проезд.

⚠⚠ ПОРЯДОК ИМЕННО ТАКОЙ, И ОН ИЗМЕРЕН, А НЕ ВЫВЕДЕН (`range_world_gate`, 08-14): **плоскость пола
выигрывает ВЕЗДЕ, включая ТОРЧАЩЕЕ**, её ранг с истиной 0.997 — она ГЕОМЕТРИЯ, а не детектор.
⊗⊗ И моё первое утверждение здесь было ОБРАТНЫМ ИЗМЕРЕННОМУ: я написал «база растёт с проездом ⇒
ход точнее вдаль», а мерено, что **с проездом семейство становится ХУЖЕ** (+0.176 → +0.055 при
2.2 → 8.1 высот, 50-61% на упоре `Z_MAX`). Ход даёт дальность лишь ОТНОСИТЕЛЬНУЮ и требует опоры.
⇒ Матчинг — не хозяин дальности, а поправка к геометрии там, где геометрия неприменима (что не пол).
⊙ `agree` хода И ЕСТЬ его `conf`: орган считал всё нужное и три четверти выбрасывал.
⚠ И плоскость держится на `y₀` — ГОРИЗОНТЕ, объявленном источником. Он же был четвёртым случаем
класса «середина кадра = горизонт» (верно для CARLA, ложно для MetaDrive), и его правка стоила
удары 3.7 → 0.0 и скорость +69%. Середину кадра не подставлять НИКОГДА.

## ЧТО СЦЕНА НЕСЁТ (и почему больше ничего не нужно)

    z        дальность направления            ← две базы, сложенные по уверенности
    conf     чему из этого верить             ← их же уверенности
    flow     ход направления между тиками     ← побочный продукт того же сравнения
    figure   «торчит ли»                      ← отношение ХОДА к ходу пола
    regions  очертания                        ← связность по `figure · conf`
    tau      время до контакта                ← ход дальности, закон Ли

⚠ ЧЕГО ЗДЕСЬ НЕТ И НЕ ДОЛЖНО БЫТЬ: решений. Сцена не рулит, не тормозит и не выбирает цель — она
отвечает на «что там», и ровно это делает её пригодной всем потребителям сразу. Волна аффорданса
(`wave_field`) строится НАД ней, читая `z`/`figure` как среду, и живёт своим тактом.

⊙ Сцена держит СВОЁ ПРОШЛОЕ — один кадр углов, — потому что без него нет ни хода, ни параллакса.
Это и есть «задержать»: не буфер ради буфера, а вторая половина операции.
"""
from __future__ import annotations

import math

import numpy as np

# ⊙⊙ ЕДИНИЦА ДЛИНЫ — ВЫСОТА ГЛАЗА, как во всём субстрате: метров здесь нет ни одного, потому что
# `Z/h = f/(y−y₀)` сокращает высоту, и любая величина мира выражается ею без линейки.
Z_MAX = 40.0            # горизонт сцены, высот глаза
Z_MIN = 0.5             # ближе этого направление внутри меня


class Scene:
    """Что я знаю о каждом НАПРАВЛЕНИИ. Одна сетка, один проход, одно прошлое."""

    def __init__(self, n_y: int = 96, n_x: int = 192):
        # ⊙ Размер сетки — не «сколько пикселей», а сколько РАЗЛИЧИМЫХ направлений. Он объявляется
        # здесь один раз и больше нигде: у кого две длины, у того рано или поздно две правды.
        self.n_y, self.n_x = int(n_y), int(n_x)
        self.th_y = None        # углы строк вниз от горизонта
        self.th_x = None        # углы столбцов вбок от курса
        self.z = None           # дальность направления, высот глаза
        self.conf = None        # чему верить, 0..1
        self.flow = None        # ход направления между тиками (рад/с)
        self.figure = None      # «торчит ли» — отношение ходов
        self.regions = None     # очертания: метки связных областей
        self.tau = None         # время до контакта, с
        self._prev = None       # ⊙ ПРОШЛОЕ — вторая половина «задержать-сравнить»
        self._prev_z = None
        self._travel = 0.0      # накопленный проезд с прошлого сравнения, высот глаза

    # ── сетка ────────────────────────────────────────────────────────────────
    def _make_grid(self, law):
        """Углы направлений. Строится ОДИН раз на закон камеры и держится, пока закон тот же.

        ⊙ Вниз сетка идёт дотуда, докуда смотрит кадр: за краем нет источника, и строки там были бы
        сплошным `nan`, доходящим до всех потребителей разом."""
        fov = math.radians(float(law["fov_deg"]))
        hor = float(law.get("horizon_frac", 0.5))
        tx = 0.5 * fov
        # ⊙ Вертикаль: от горизонта вниз ровно на ту долю кадра, что под ним. Никаких «двух верхних
        # строк» и прочих номеров — только углы.
        ty = math.atan((1.0 - hor) * 2.0 * math.tan(0.5 * fov))
        self.th_y = np.linspace(math.atan(1.0 / Z_MAX), max(ty, 1e-3), self.n_y)
        self.th_x = np.linspace(-tx, tx, self.n_x | 1)
        self.n_x = len(self.th_x)

    def _sample(self, img, law):
        """Взять данные источника ПО УГЛАМ. У прямолинейной камеры `x = f·tanθ` вокруг её точки
        схода — значит любой источник с объявленным законом читается одной формулой."""
        a = np.asarray(img, dtype=float)
        if a.ndim == 3:
            a = a.mean(-1)
        h, w = a.shape[:2]
        f = 0.5 * w / max(math.tan(0.5 * math.radians(float(law["fov_deg"]))), 1e-9)
        cx = float(law.get("heading_frac", 0.5)) * w - 0.5
        cy = float(law.get("horizon_frac", 0.5)) * h
        xs = np.clip(cx + f * np.tan(self.th_x), 0, w - 1)
        ys = np.clip(cy + f * np.tan(self.th_y), 0, h - 1)
        return a[np.round(ys).astype(int)[:, None], np.round(xs).astype(int)[None, :]]

    # ── один проход ──────────────────────────────────────────────────────────
    def feed(self, left, right=None, law=None, travel=0.0, dt=0.06, depth=None):
        """ОДИН ПРОХОД: из пары глаз и своего прошлого — всё, что сцена знает.

        `travel` — свой проезд с прошлого тика в высотах глаза; он и есть БАЗА параллакса.
        `depth` — если канал глубины уже посчитан снаружи, он входит как ещё одно свидетельство,
        а не как хозяин: у него та же `conf`, что у прочих."""
        if law is None:
            return self
        if self.th_y is None:
            self._make_grid(law)
        g = self._sample(left, law)

        # ① ЗАДЕРЖАТЬ-СРАВНИТЬ ПО ПРОСТРАНСТВУ — два глаза, один миг.
        z_st, c_st = (None, None)
        if right is not None:
            z_st, c_st = self._range_pair(g, self._sample(right, law), law)

        # ② ЗАДЕРЖАТЬ-СРАВНИТЬ ПО ВРЕМЕНИ — один глаз, два мига. ТА ЖЕ операция, другая база.
        self._travel += max(float(travel), 0.0)
        z_mo, c_mo, flow = (None, None, None)
        if self._prev is not None and self._prev.shape == g.shape and self._travel > 1e-3:
            z_mo, c_mo, flow = self._range_time(g, self._prev, self._travel)

        # ③ СЛОЖЕНИЕ СВИДЕТЕЛЬСТВ — без арбитра: у каждого своя уверенность, она и есть вес.
        # ⭐ ПЕРВОЕ ИЗ НИХ — ГЕОМЕТРИЯ ПОЛА, и она сильнее матчинга ВЕЗДЕ (ранг 0.997 с истиной).
        z_fl, c_fl = self._range_floor()
        self.z, self.conf = self._fuse((z_fl, c_fl), (z_st, c_st), (z_mo, c_mo),
                                       (None, None) if depth is None
                                       else (self._sample(depth, law), np.full(g.shape, 0.5)))
        if flow is not None:
            self.flow = flow

        # ④ «ТОРЧИТ ЛИ» — отношение ХОДА направления к ходу, который дал бы ПОЛ. У пола дальность
        # растёт с углом по геометрии (`z = 1/tanθ`), и всё, что идёт иначе, есть предмет.
        self.figure = self._figure()

        # ⑤ ОЧЕРТАНИЯ — связность по `figure · conf`. Уверенность здесь не украшение: `figure` высока
        # ВЕЗДЕ в ближней полосе (0.699 у выдумки против 0.741 у здания), и без веса свидетельства
        # разметка сваривает соседей через фантомную перемычку.
        self.regions = self._regions()

        # ⑥ ВРЕМЯ ДО КОНТАКТА — ход дальности, закон Ли. Тот же проход, ни одного нового прибора.
        if self._prev_z is not None and self.z is not None and self._prev_z.shape == self.z.shape:
            dz = (self._prev_z - self.z) / max(float(dt), 1e-6)
            self.tau = np.where(dz > 1e-6, self.z / np.maximum(dz, 1e-6), np.inf)

        if self._travel > 1e-3:
            self._prev, self._travel = g, 0.0
        elif self._prev is None:
            self._prev = g
        self._prev_z = self.z
        return self

    def _range_floor(self):
        """ДАЛЬНОСТЬ ИЗ ПЛОСКОСТИ ПОЛА — `z = 1/tanθ`, чистая геометрия направления.

        ⊙ Матчинга здесь нет вовсе: угол строки И ЕСТЬ дальность, если смотреть на пол. Поэтому она
        не слепнет с расстоянием, как пара, и не требует опоры, как ход. Мерено (`range_world_gate`,
        08-14): выигрывает ВЕЗДЕ, включая торчащее, ранг с истиной 0.997.
        ⚠ Она верна ДЛЯ ПОЛА, и её уверенность обязана падать там, где направление полом не является
        — это и есть `1 − figure` прошлого тика: единственное, что мы о «торчит ли» уже знаем."""
        z = np.clip(1.0 / np.maximum(np.tan(self.th_y), 1e-9), Z_MIN, Z_MAX)
        z = np.repeat(z[:, None], self.n_x, axis=1)
        c = np.full(z.shape, 0.9)
        if self.figure is not None and self.figure.shape == z.shape:
            c = c * np.clip(1.0 - self.figure, 0.05, 1.0)
        return z, c

    # ── две базы одной операции ──────────────────────────────────────────────
    def _range_pair(self, l, r, law):
        """Дальность из ПАРЫ ГЛАЗ. База постоянна ⇒ ошибка растёт с дальностью КВАДРАТИЧНО, и это
        не дефект, а свойство базы: `δz/z = z·δd/(b·f)`. Уверенность обязана это знать."""
        from process.delay_compare import depth_disparity
        d, ag, _ = depth_disparity(l, r, max_px=24)
        b = float(law.get("baseline", 0.064)) / max(float(law.get("eye_h", 1.5)), 1e-6)
        f = 0.5 * self.n_x / max(math.tan(self.th_x[-1]), 1e-9)
        z = np.where(np.abs(d) > 1e-3, b * f / np.maximum(np.abs(d), 1e-3), np.inf)
        z = np.clip(z, Z_MIN, Z_MAX)
        # ⊙ Уверенность = согласие × доля базы, которая ещё «видна» на этой дальности.
        c = np.clip(np.asarray(ag, float), 0.0, 1.0) * np.clip(1.0 - z / Z_MAX, 0.0, 1.0)
        return z, c

    def _range_time(self, cur, prev, travel):
        """Дальность из СВОЕГО ДВИЖЕНИЯ. База РАСТЁТ с проездом ⇒ вдаль он тем точнее, чем дольше
        еду — ровно там, где пара слепнет. ⊙ `agree` этого органа И ЕСТЬ его уверенность."""
        from process.delay_compare import range_from_motion
        foe = (float(np.argmin(np.abs(self.th_y))), float(np.argmin(np.abs(self.th_x))))
        z, ag, _, _ = range_from_motion(cur, prev, max(float(travel), 1e-3), foe,
                                        Z_MIN, Z_MAX, n=12, win=9)
        z = np.clip(np.nan_to_num(z, nan=Z_MAX), Z_MIN, Z_MAX)
        c = np.clip(np.nan_to_num(np.asarray(ag, float), nan=0.0), 0.0, 1.0)
        # ход направления — тот же проход, побочный продукт
        flow = np.gradient(z, axis=0) if z.ndim == 2 else None
        return z, c, flow

    @staticmethod
    def _fuse(*pairs):
        """СЛОЖЕНИЕ СВИДЕТЕЛЬСТВ, а не выбор источника. Вес — своя уверенность; спорить некому."""
        num = den = None
        for z, c in pairs:
            if z is None or c is None:
                continue
            z = np.nan_to_num(np.asarray(z, float), nan=Z_MAX)
            c = np.clip(np.nan_to_num(np.asarray(c, float), nan=0.0), 0.0, 1.0)
            num = z * c if num is None else num + z * c
            den = c if den is None else den + c
        if num is None:
            return None, None
        conf = np.clip(den, 0.0, 1.0)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), Z_MAX), conf

    # ── чтения над одним представлением ──────────────────────────────────────
    def _figure(self):
        """«Не ходит как пол» — безразмерно, порога в единицах мира не имеет вовсе."""
        if self.z is None:
            return None
        z_floor = 1.0 / np.maximum(np.tan(self.th_y), 1e-9)
        expect = np.clip(z_floor, Z_MIN, Z_MAX)[:, None]
        d = np.abs(self.z - expect) / np.maximum(expect, 1e-6)
        return np.clip(d, 0.0, 1.0)

    def _regions(self, min_cells: int = 24):
        if self.figure is None or self.conf is None:
            return None
        from process.figure_ground import regions
        lab, _ = regions(self.figure * self.conf, self.z, min_cells=min_cells)
        return lab

    # ── что отдаётся наружу ──────────────────────────────────────────────────
    def medium(self, v_design: float = 1.0, mu=None):
        """СРЕДА ДЛЯ ВОЛНЫ: показатель преломления ⊕ поглощение, обе из уже посчитанного.

        ⚠ Волна строится НАД сценой и своим тактом — сцена решений не принимает."""
        if self.z is None:
            return None, None
        occ = (self.figure * self.conf) if self.figure is not None else np.zeros_like(self.z)
        absorb = -np.log(np.maximum(1.0 - np.clip(occ, 0.0, 1.0 - 1e-12), 1e-9))
        n = np.ones_like(self.z) if mu is None else (1.0 / np.maximum(np.asarray(mu, float), 1e-3))
        return n, absorb

    def world_zx(self):
        """(Z, X) каждого направления — для тех, кому нужен мир, а не углы."""
        if self.z is None:
            return None, None
        return self.z, self.z * np.tan(self.th_x)[None, :]
