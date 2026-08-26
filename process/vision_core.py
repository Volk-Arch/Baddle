"""ЯДРО ЗРЕНИЯ — паспорт клетки ⊕ паспорт кадра ⊕ три операции, и больше ничего.

Законы, которыми это построено, и чем каждый куплен — `docs/vision-core-contract.md`.
Здесь только код; всякий комментарий ниже — ЗАПРЕТ, а не пересказ.

    два глаза ВСЕГДА ──┐
    периферия ВСЕГДА ──┼──▶  Ψ(x): паспорт клетки  ──▶  ВОПРОСЫ  ──▶  потребители
    эфферентная копия ─┘     ⊕ паспорт кадра            в единицах σ    (снаружи)

⊙ ПАСПОРТ КЛЕТКИ отвечает не только «сколько», но и «ЧЕМ ОТВЕЧЕНО». Это то, что канал знает
поклеточно (`p_st` · `p_pl` · `p_pr`) и сегодня выбрасывает, после чего тракт выводит заново — «это
пол?» вычислялось ЧЕТЫРЕЖДЫ. И это то, чем «не знаю» перестаёт быть одним ответом на четыре разных
вопроса: за краем кадра · канал молчит · небо · не смотрел.
⊙ ПАСПОРТ КАДРА есть эфферентная копия: он говорит потребителю, что с полем ПРОИСХОДИТ и ЗАЧЕМ —
«карта поехала, потому что Я повернулся» против «мир изменился». Мерено 08-27: без этого ходящий
глаз обходился полю вчетверо-впятеро, и узнать причину было нечем.
"""
from __future__ import annotations

import math
import os

import numpy as np

from process.retina_ops import (earned_q, fovea_deg, focal_px, own_error, gather_angles,
                                q_per_px, retina_angles)

#: ЧЕМ ОТВЕЧЕНА ДАЛЬНОСТЬ. Ноль есть «нет ответа», и он ОДИН, а не четыре разных молчания.
#: ⊙ `SRC_PLANE` — НАЙДЕННАЯ поверхность, а не объявленный контракт мира: канал плоскости не видит
#:   вовсе, куски находятся из самой Ψ и читаются этажом выше. Петля разомкнута по построению.
SRC_NONE, SRC_STEREO, SRC_PLANE, SRC_PARALLAX, SRC_CARRIED = 0, 1, 2, 3, 4
#: ЧЕМ ОТВЕЧЕН ВИД. Периферия дальности не даёт — за краем бинокулярной зоны стерео не существует.
VIEW_NONE, VIEW_SHARP, VIEW_WIDE = 0, 1, 2


def _regrid(a, ty_old, tx_old, ty_new, tx_new):
    """Карта с одних углов на другие — линейно по двум осям. Вне прежнего охвата `nan`."""
    a = np.asarray(a, float)
    ty_o, tx_o = np.asarray(ty_old, float), np.asarray(tx_old, float)
    ty_n, tx_n = np.asarray(ty_new, float), np.asarray(tx_new, float)
    if a.shape[:2] != (ty_o.size, tx_o.size):
        return None
    if a.ndim == 3:
        return np.stack([_regrid(a[..., c], ty_o, tx_o, ty_n, tx_n)
                         for c in range(a.shape[2])], axis=-1)
    out = np.empty((ty_o.size, tx_n.size), float)
    for i in range(ty_o.size):
        out[i] = np.interp(tx_n, tx_o, a[i], left=np.nan, right=np.nan)
    res = np.empty((ty_n.size, tx_n.size), float)
    for j in range(tx_n.size):
        res[:, j] = np.interp(ty_n, ty_o, out[:, j], left=np.nan, right=np.nan)
    return res


class Optics:
    """ОПТИКА ОДНОГО ИСТОЧНИКА, объявленная ПОКАДРОВО — потому что всё дышит.

    Горизонт приходит ОТ ИСТОЧНИКА; середину кадра не подставлять никогда (четвёртый случай
    класса: верно для CARLA, ложно для MetaDrive; правка стоила удары 3.7 → 0.0)."""

    __slots__ = ("fov_deg", "horizon_frac", "heading_frac", "eye_h", "baseline", "hw")

    def __init__(self, fov_deg, horizon_frac, heading_frac, eye_h, baseline, hw):
        self.fov_deg = float(fov_deg)
        self.horizon_frac = float(horizon_frac)
        self.heading_frac = float(heading_frac)
        self.eye_h = float(eye_h)
        self.baseline = float(baseline)
        self.hw = (int(hw[0]), int(hw[1]))

    @classmethod
    def of(cls, law, hw):
        """Из закона источника, как его объявил тот, кто камеру ставил."""
        return cls(law["fov_deg"], law["horizon_frac"], law.get("heading_frac", 0.5),
                   law["eye_h"], law.get("baseline", 0.064), hw)

    @property
    def law(self) -> dict:
        """Форма, которую ждут операции сетчатки. Одно объявление, а не копия у каждого."""
        return {"fov_deg": self.fov_deg, "horizon_frac": self.horizon_frac,
                "heading_frac": self.heading_frac, "eye_h": self.eye_h,
                "baseline": self.baseline}

    @property
    def focal(self) -> float:
        return focal_px(self.law, self.hw[1])

    @property
    def step(self) -> float:
        """УГЛОВОЙ ШАГ ОДНОГО ПИКСЕЛЯ В ЦЕНТРЕ, радианы — СОБСТВЕННАЯ МЕРА ЭТОГО ИСТОЧНИКА.

        Ею источник и взвешивается: у острой камеры 6.7 угл.мин на пиксель, у периферии 50.1 — и в
        зоне наложения это обязано ВЗВЕШИВАТЬ, а не побеждать двоично.
        ⚠ Честно `atan(1/f)`, а не `fov/W`: у прямолинейной линзы края сжаты, и среднее по ширине
        ЗАНИЖАЕТ шаг там, где сидит фовея."""
        return math.atan(1.0 / max(self.focal, 1e-9))

    def extents(self, body_half: float = 0.9):
        """Докуда этот источник достаёт по углу — (вверх, вниз, влево, вправо), радианы.
        Низ ограничен ТЕЛОМ: ближе половины своей ширины пола не видно, и это факт тела."""
        h, w, f = self.hw[0], self.hw[1], self.focal
        up = math.atan(self.horizon_frac * h / f)
        dn = min(math.atan((1.0 - self.horizon_frac) * h / f),
                 math.atan(1.0 / max(float(body_half), 1e-3)))
        return (up, dn, math.atan(self.heading_frac * w / f),
                math.atan((1.0 - self.heading_frac) * w / f))


class Act:
    """ПАСПОРТ КАДРА — ЭФФЕРЕНТНАЯ КОПИЯ. Не свойство поля: данные о том, что с полем происходит.

    Игорь 08-27: «указывают потребителю, что с полем происходит и зачем». Отличить «карта поехала,
    потому что я повернулся» от «мир изменился» больше нечем — а без этого потребитель принимает
    свой собственный акт за движение мира.
    ⊙ Она же несёт БАЗУ параллакса, и несёт БЕЗ ошибки измерения: база известна КОМАНДОЙ, а не
    картинкой (тем же сигналом у человека разрешается знак глубины при движении, Nawrot 2003)."""

    __slots__ = ("pose", "d_pose", "travel", "d_yaw", "sway", "age", "sharp", "wide")

    def __init__(self, sharp: Optics, wide: "Optics | None" = None, pose=(0.0, 0.0),
                 d_pose=(0.0, 0.0), travel: float = 0.0, d_yaw: float = 0.0,
                 sway: float = 0.0, age: float = 0.0):
        self.sharp, self.wide = sharp, wide
        self.pose = (float(pose[0]), float(pose[1]))
        self.d_pose = (float(d_pose[0]), float(d_pose[1]))
        self.travel = float(travel)      # высот глаза
        self.d_yaw = float(d_yaw)        # радианы
        self.sway = float(sway)          # метры — БАЗА параллакса от качания головы
        self.age = float(age)            # проезд с последнего ИЗМЕРЕНИЯ, высот глаза

    def turned(self) -> float:
        """Насколько глаз повернулся — в единицах СВОЕЙ ЖЕ ФОВЕИ, а не в долях кадра."""
        return (abs(self.d_pose[0]) + abs(self.d_pose[1])) / math.radians(max(fovea_deg(), 1e-3))


class Psi:
    """Ψ — ЧТО ИЗВЕСТНО О КАЖДОМ НАПРАВЛЕНИИ. Одна угловая сетка, один паспорт, одно прошлое.

    Состояние — ровно паспорт клетки. Всё прочее (дальность, пол, небо, поверхность, обрыв,
    очертания) есть ВОПРОСЫ, считаемые по требованию; кэш живёт один кадр."""

    __slots__ = ("th_y", "th_x", "q", "sigma", "sigma_m", "src_q", "view", "src_view",
                 "res_view", "edge_e", "fig", "fig_sigma", "act",
                 "_prev_q", "_prev_th", "_dt", "_read")

    def __init__(self):
        self.th_y = self.th_x = None
        self.q = self.sigma = self.sigma_m = None
        self.src_q = self.src_view = None
        self.view = self.res_view = self.edge_e = None
        self.fig = self.fig_sigma = None
        self.act: "Act | None" = None
        self._prev_q, self._prev_th, self._dt = None, (None, None), 0.06
        self._read: dict = {}

    # ── СЕТКА ────────────────────────────────────────────────────────────────
    def grid(self, act: Act, body_half: float = 0.9):
        """ОБЪЯВИТЬ УГЛЫ — единственное место, где они рождаются, и оно ОДНО на весь дом.

        Экспонента эксцентриситета от фовеи; протяжённости берутся у того источника, кто ШИРЕ, а
        шаг — у того, кто ОСТРЕЕ. Углы отсчитываются от КУРСА ТЕЛА и включают позу глаза, поэтому
        содержимое Ψ при повороте не движется — движется СЕТКА."""
        wide = act.wide or act.sharp
        up_s, dn_s, lf_s, rt_s = act.sharp.extents(body_half)
        up_w, dn_w, lf_w, rt_w = wide.extents(body_half)
        up, dn = max(up_s, up_w), max(dn_s, dn_w)      # КОНУС ИСТОЧНИКОВ, в углах ТЕЛА
        lf, rt = max(lf_s, lf_w), max(rt_s, rt_w)
        step = math.degrees(math.atan(1.0 / act.sharp.focal))   # острота — у самого острого
        # ⊗⊗⊗⊗ ЛИСТ ГЛАЗА НЕ ТЯНЕТСЯ ТУДА, КУДА ГЛАЗ СМОТРЕТЬ НЕ МОЖЕТ. Протяжённости меряются ОТ
        # ВЗГЛЯДА ДО КРАЁВ КОНУСА, а не от фовеи наружу на постоянную величину: иначе поворот
        # выносит сетку за ±90° от оси источника, а там `tan` ЗАВОРАЧИВАЕТСЯ — угол слева даёт
        # столбец справа, границы следов перестают быть монотонными, и выборка теряет ВСЁ разом,
        # молча. Мерено 08-27: на −20° поворота дальность падала 65.6% → 0.0% за один кадр.
        # ⊙ Фовея при этом ходит ВНУТРИ листа, а сам лист стои́т в углах тела — как и Ψ.
        _p = 1e-3
        self.th_y, self.th_x = retina_angles(
            fovea_deg(), step,
            max(lf + act.pose[1], _p), max(rt - act.pose[1], _p),
            max(up + act.pose[0], _p), max(dn - act.pose[0], _p), pose=act.pose)
        self.act = act
        self._read = {}
        return self

    def _blank(self):
        n = (len(self.th_y), len(self.th_x))
        self.q = np.full(n, np.nan)
        self.sigma = np.full(n, np.nan)
        self.sigma_m = np.full(n, np.nan)
        self.src_q = np.zeros(n, np.uint8)
        self.src_view = np.zeros(n, np.uint8)
        self.view = np.full(n + (3,), np.nan)
        self.res_view = np.full(n, np.nan)   # УГЛОВОЕ РАЗРЕШЕНИЕ вида в этой клетке, радианы
        self.edge_e = np.full(n, np.nan)     # ЭНЕРГИЯ ТОНКОЙ ОКТАВЫ — ответ БАНКА, не вывод
        self.fig = np.full(n, np.nan)
        self.fig_sigma = np.full(n, np.inf)

    # ── ADVECT ───────────────────────────────────────────────────────────────
    def advect(self, act: Act, body_half: float = 0.9):
        """ПЕРЕНЕСТИ Ψ СОБСТВЕННЫМ ДВИЖЕНИЕМ — и пометить перенесённое, а не выдать за измерение.

        Геометрия: проехав `d`, направление стало ближе на `d·cos θ`. Стареет ОШИБКА, а не
        уверенность: за проход своей ширины σ растёт вдвое.
        ⊗⊗⊗⊗ ПЕРЕНЕСЁННОЕ НЕ СМЕШИВАЕТСЯ С ИЗМЕРЕННЫМ И НЕ ЗАПОЛНЯЕТ ЕГО МОЛЧАНИЕ МОЛЧА. Три
        формы построены и убиты замером 08-27 (`honesty`, парно, σ канала вне пола: 0.6533 у HEAD
        против 0.5856 смеси, 0.5816 смеси с честной σ и 0.6570 у заполнения молчания, где цена
        поворота выросла 4.8× → 14×). Ошибка переноса коррелирована со свежей и крупнее её.
        ⇒ клетка остаётся, но говорит о себе `SRC_CARRIED`, и потребитель решает сам."""
        if self.q is None or self.th_y is None:
            return self.grid(act, body_half)
        d = max(float(act.travel), 0.0)   # ⊙ ПРОЕЗД С ПРОШЛОГО ИЗМЕРЕНИЯ, накопленный тиками
        ty0, tx0 = self.th_y, self.th_x
        if d > 0.0:
            cs = np.cos(ty0)[:, None] * np.cos(tx0)[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                zc = 1.0 / np.where(self.q > 0.0, self.q, np.nan) - d * cs
                self.q = 1.0 / np.maximum(np.where(zc > 0.0, zc, np.nan), 1e-9)
            grow = float(np.exp(d / LAM_CARRY))
            self.sigma = np.asarray(self.sigma, float) * grow
            self.sigma_m = np.asarray(self.sigma_m, float) * grow
            self.fig_sigma = np.asarray(self.fig_sigma, float) * grow
        self.src_q = np.where(self.src_q != SRC_NONE, np.uint8(SRC_CARRIED), self.src_q)
        # Глаз повернулся ⇒ поехала СЕТКА. Прошлое приводится к нынешним углам ПО УГЛУ, а не по
        # номеру клетки: иначе собственный поворот войдёт в поток как движение мира.
        self.grid(act, body_half)
        if not (np.array_equal(ty0, self.th_y) and np.array_equal(tx0, self.th_x)):
            for nm in ("q", "sigma", "sigma_m", "view", "res_view", "edge_e", "fig", "fig_sigma"):
                got = _regrid(getattr(self, nm), ty0, tx0, self.th_y, self.th_x)
                setattr(self, nm, got if got is not None else getattr(self, nm))
            # ⊗⊗⊗⊗ НОМЕР — НЕ ВЕЛИЧИНА, И ИНТЕРПОЛИРОВАТЬ ЕГО НЕЛЬЗЯ. Первая редакция гоняла коды
            # через `_regrid` с округлением — и клетка между «перенос» (4) и «плоскость» (2)
            # выдавала 3, то есть ПАРАЛЛАКС, которого не было ни одного (0.5% клеток при
            # `witness=None`, поймано смоуком ядра). У кода нет единицы: он переносится
            # БЛИЖАЙШИМ узлом, а не смешением соседей.
            iy = np.clip(np.searchsorted(ty0, self.th_y), 0, len(ty0) - 1)
            ix = np.clip(np.searchsorted(tx0, self.th_x), 0, len(tx0) - 1)
            iy = np.where((iy > 0) & (np.abs(ty0[iy] - self.th_y)
                                      > np.abs(self.th_y - ty0[iy - 1])), iy - 1, iy)
            ix = np.where((ix > 0) & (np.abs(tx0[ix] - self.th_x)
                                      > np.abs(self.th_x - tx0[ix - 1])), ix - 1, ix)
            out = np.isnan(_regrid(np.zeros((len(ty0), len(tx0))), ty0, tx0,
                                   self.th_y, self.th_x))   # ⊙ вне прежнего охвата — «нет»
            for nm in ("src_q", "src_view"):
                a = np.asarray(getattr(self, nm), np.uint8)[np.ix_(iy, ix)]
                setattr(self, nm, np.where(out, np.uint8(0), a).astype(np.uint8))
        return self

    # ── SETTLE ───────────────────────────────────────────────────────────────
    def settle(self, q, sigma, sigma_m, src_q, view, src_view, res_view, edge_e, fig,
               fig_sigma, dt=0.06):
        """SETTLE — ПРИНЯТЬ ИЗМЕРЕНИЕ.

        ⊗ Операция звалась `absorb`, и это имя УЖЕ занято ВОПРОСОМ «поглощение» (`_READ`), который
        читает поле доступности: метод затенял чтение, и `psi.absorb` отдавал метод вместо карты.
        Имя операции — из контракта, и оно одно.
 Там, где канал ответил, стои́т ОН; где молчит — остаётся перенесённое,
        и оно помечено. Никакой смеси: см. запрет в `advect`."""
        if self.q is None:
            self._blank()
        self._prev_q, self._prev_th = self.q, (self.th_y, self.th_x)
        self._dt = float(dt)
        said = np.isfinite(np.asarray(q, float))
        self.q = np.where(said, q, self.q)
        self.sigma = np.where(said, sigma, self.sigma)
        self.sigma_m = np.where(said, sigma_m, self.sigma_m)
        self.src_q = np.where(said, np.asarray(src_q, np.uint8), self.src_q).astype(np.uint8)
        seen = np.asarray(src_view, np.uint8) != VIEW_NONE
        self.view = np.where(seen[..., None], view, self.view)
        self.res_view = np.where(seen, res_view, self.res_view)
        self.edge_e = np.where(seen, edge_e, self.edge_e)
        self.src_view = np.where(seen, np.asarray(src_view, np.uint8),
                                 self.src_view).astype(np.uint8)
        self.fig = np.where(said, fig, self.fig)
        self.fig_sigma = np.where(said, fig_sigma, self.fig_sigma)
        self._read = {}
        # ⭐ ГДЕ КАНАЛ МОЛЧИТ, ОТВЕЧАЕТ НАЙДЕННАЯ ПОВЕРХНОСТЬ — И ГОВОРИТ ОБ ЭТОМ В ПАСПОРТЕ.
        # Плоскость вышла из сшивки канала (она контракт, а не измерение), но там, где стерео
        # молчит — гладкая даль, ровный асфальт, — ответ у клетки всё же есть: её кусок его
        # предсказывает. Это ЧТЕНИЕ этажом выше, а не свидетель внутри канала, поэтому петля не
        # замыкается: канал плоскости не видит.
        # ⚠ Заполняется ТОЛЬКО там, где клетка ВИДИТ: выдумывать дальность направлению, которого
        #   не наблюдаешь, — это уже не предсказание поверхности, а сочинение мира.
        _pred, _psig, _, _ = self.surfaces()
        if _pred is not None:
            _fill = (~np.isfinite(self.q) & np.isfinite(_pred)
                     & (self.src_view != VIEW_NONE))
            if _fill.any():
                self.q = np.where(_fill, _pred, self.q)
                self.sigma = np.where(_fill, _psig, self.sigma)
                self.sigma_m = np.where(_fill, _psig, self.sigma_m)
                self.src_q = np.where(_fill, np.uint8(SRC_PLANE), self.src_q).astype(np.uint8)
        if self.act is not None:
            self.act.age = 0.0
        self._read = {}
        return self

    # ── ВОПРОСЫ ──────────────────────────────────────────────────────────────
    #: Всякое имя, которого нет в паспорте, есть ВОПРОС к Ψ: считается по требованию, кэш на кадр.
    #: Каждый вопрос — ОДНА операция: сравнение в единицах СОБСТВЕННОЙ неуверенности.
    _READ = {
        # ⭐⭐⭐⭐⭐ ЧТЕНИЕ ЕСТЬ СРАВНЕНИЕ, И КАЖДОЕ ОБЯЗАНО НЕСТИ СВОЙ БИТ. Перепись 08-30
        # (`field_reads_probe`, ранговая мера на живом Ψ) нашла под 31 именем 19 величин: ДВЕНАДЦАТЬ
        # имён были переименованиями, не вопросами, и все двенадцать сняты здесь.
        #   `z`·`near` = `q` (ρ 1.0000/0.9814)   `img`·`view_f` = `view` (1.0000)
        #   `figure`·`absorb` = `fig` (1.0000/0.9620)   `_noise`·`_noise_ch` = σ·σ_m (1.0000)
        #   `ranged` = `src_view` (AUC± 0.9992)   `seen` — истинна в 100% клеток, то есть константа
        # ⊙ Единицу выбирает ПОТРЕБИТЕЛЬ: поле отдаёт `q`, а метры получает делением — своё имя в
        #   поле для этого не нужно. То же и с `−ln(1−fig)`.
        # ⊗ И МЕТКИ УШЛИ ТУДА ЖЕ (`regions` · `cut`): связная область есть уже РЕШЕНИЕ — дискретный
        #   вердикт, а поле отдаёт сравнения. Мерено: `cut` ≡ `edge` (AUC± 0.9967), то есть своего
        #   содержания у него нет вовсе. Тело сегментации осталось на своём этаже
        #   (`figure_ground.regions`), и бар ставит тот, кому нужны метки.
        # ── ЧЕТЫРЕ ЧТЕНИЯ ОДНОЙ ОПЕРАЦИИ, И РАЗНИЦА ТОЛЬКО В ПРЕДСКАЗАТЕЛЕ (`resid`).
        "sky":      lambda s: np.abs(s.resid(None)),         # предсказатель — НОЛЬ
        "eye_over": lambda s: s._q_eye_over(),   # ВЫСОТА ГЛАЗА над поверхностью направления
        "brk":      lambda s: s._q_break(),                   # — ОКРЕСТНОСТЬ
        "edge":     lambda s: s._q_chroma_edge()[1],          # — ОКРЕСТНОСТЬ ВИДА
        # ── и три, у которых предсказатель лежит ВНЕ клетки
        "flow":     lambda s: s._q_flow(),                    # — своё прошлое
        "unlike":   lambda s: s._q_unlike(),                  # — вид пола под колёсами
        "chroma":   lambda s: s._q_chroma_edge()[0],
        "q_model":       lambda s: s.surfaces()[0],
        "q_model_sigma": lambda s: s.surfaces()[1],
        "floor_fit":     lambda s: s.surfaces()[2],
    }

    def __getattr__(self, name):
        fn = Psi._READ.get(name)
        if fn is None:
            raise AttributeError(name)
        cache = self._read
        if name not in cache:
            cache[name] = fn(self)
        return cache[name]

    def resid(self, pred, of=None, sigma=None):
        """⭐⭐⭐⭐⭐ НЕВЯЗКА В ЕДИНИЦАХ СВОЕЙ σ — И БОЛЬШЕ ПОЛЕ НИЧЕГО НЕ УМЕЕТ.

        Закон 29 контракта: «всякое чтение есть СРАВНЕНИЕ В ЕДИНИЦАХ СОБСТВЕННОЙ НЕУВЕРЕННОСТИ».
        Он был записан в доке и НЕ записан в коде: одна и та же строка стояла девятью телами, и
        различались они только тем, КТО ПРЕДСКАЗЫВАЕТ. Предсказателей всего четыре:

            ноль                  ничего там нет            → небо
            кусок поверхности     `surfaces()`              → торчит · пол
            окрестность           сосед                     → обрыв · грань
            своё прошлое          перенесённое `advect`     → чужое движение

        ⊙ Гейта на этот класс не было и быть не могло: `twice_probe` ищет одинаковую ФОРМУ, а здесь
        формы разные при ОДНОЙ операции. Оттого девять тел и жили рядом, не мешая друг другу."""
        v = np.asarray(self.q if of is None else of, float)
        s = np.asarray(self.sigma if sigma is None else sigma, float)
        p = np.zeros_like(v) if pred is None else np.asarray(pred, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (v - p) / np.where(s > 0.0, s, np.nan)
        return np.where(np.isfinite(v) & np.isfinite(s) & np.isfinite(p), r, np.nan)

    def _q_eye_over(self):
        """ВЫСОТА ГЛАЗА НАД ПОВЕРХНОСТЬЮ ЭТОГО НАПРАВЛЕНИЯ, в высотах глаза. → карта, НЕ вердикт.

        ⊗⊗⊗⊗ ЗДЕСЬ БЫЛО ЧТЕНИЕ «ПОЛ», И ОНО СНЕСЕНО КАК ПОСЛЕДНИЙ ВЕРДИКТ В ПОЛЕ. Оно спрашивало
        «пол или не пол» и отвечало ДА почти везде: 98.4% помеченных клеток при истине 57.0%, лифт
        **1.01×** — неотличимо от «метить всё подряд» (мерено 08-30 против геометрической истины).
        Даже починенное критерием касания оно давало лишь 1.35×, а в вождении проигрывало СЫРОЙ
        ДАЛЬНОСТИ вчетверо (ρ 0.0914 против 0.3779) — потому что **вердикт выбрасывает величину**,
        а рулю нужна именно она.
        ⊙ Величина выводится из геометрии: наклон куска против тангенса есть `1/h`, где `h` —
        высота глаза НАД ЭТИМ куском. Пол, ступень, провал и стена суть её чтения у потребителя,
        и ни одно из них полю задавать незачем.
        ⚠ Единицы — ОБЪЯВЛЕННЫЕ высоты глаза, и они смещены (наклон земли 0.981 при законе 1.000,
        промах в 33.2 своих ошибки). Поэтому читать её надо ИЗМЕНЕНИЕМ вдоль пути, а не сравнением
        с единицей: общий множитель в изменении сокращается."""
        return self.surfaces()[3]
    def _q_break(self):
        """ОБРЫВ — НЕВЯЗКА КЛЕТКИ ПРОТИВ ПРЕДСКАЗАНИЯ ЕЁ ЖЕ СОСЕДЯМИ. Та же одна операция
        (`resid`), предсказатель — ОКРЕСТНОСТЬ. → карта, НЕ маска.

        ⊗⊗⊗⊗ БАР `√2·σ`, СТОЯВШИЙ ЗДЕСЬ, ЗАВЫШЕН В 58.2 РАЗА, и причина в допущении, а не в числе:
        `√2` есть σ разности ДВУХ НЕЗАВИСИМЫХ ошибок, а следы соседних клеток НАКЛАДЫВАЮТСЯ ⇒ их
        ошибки коррелированы. Мерено 08-29 вне швов класса: σ разности **0.0001099** против бара
        **0.0063793**. ⇒ величина отдаётся как есть, а во сколько σ считать разрывом — дело того,
        кому нужен вердикт, и он обязан назвать своё число вслух.

        ⊗⊗⊗⊗ И САМА ВЕЛИЧИНА БЫЛА НЕ ТА. Здесь стоял РАЗМАХ ПЕРВОЙ разности — «на сколько ушёл
        сосед», — и он метил КРУПНУЮ КЛЕТКУ, а не разрыв мира: угловой шаг сетки гуляет
        6.8′…119.3′, и на гладком склоне сосед уходит ровно пропорционально шагу. Мерено 08-30
        парно: AUC против настоящего уступа |Δz| — **0.3543 / 0.3542**, то есть ПЕРЕВЁРНУТО на
        обеих записях; против шва класса 0.4827 / 0.4912, то есть ничего.
        ⊙ Предсказание СОСЕДЯМИ снимает это по построению: наклон, сколь угодно крутой на клетку,
        предсказывается точно и в невязку не входит; входит лишь то, что окрестностью НЕ
        объясняется. Опора берётся по УГЛУ, а не по номеру — та же поправка, что 08-28 вернула
        `unlike` (0.5399 → 0.8438).
        ⚠ ЧЕГО ЭТА ВЕЛИЧИНА НЕ ВИДИТ: уступа, легшего РОВНО посередине между соседями, — там
        линейная опора проходит через клетку, и невязки нет."""
        q = np.asarray(self.q, float)
        sg = np.asarray(self.sigma_m, float)
        if q.ndim != 2 or sg.shape != q.shape:
            return None
        out = np.zeros(q.shape)
        for ax, th in ((0, self.th_y), (1, self.th_x)):
            t = np.asarray(th, float)
            if t.size != q.shape[ax]:
                continue
            sh = (-1, 1) if ax == 0 else (1, -1)
            lo, hi = np.take(q, np.arange(0, q.shape[ax] - 2), ax), \
                np.take(q, np.arange(2, q.shape[ax]), ax)
            w = ((t[1:-1] - t[:-2]) / np.maximum(t[2:] - t[:-2], 1e-12)).reshape(sh)
            pred = lo + (hi - lo) * w                  # линейная опора ПО УГЛУ, а не по номеру
            mid = np.take(q, np.arange(1, q.shape[ax] - 1), ax)
            r = np.abs(np.nan_to_num(mid - pred))
            idx = [slice(None), slice(None)]
            idx[ax] = slice(1, -1)
            out[tuple(idx)] = np.maximum(out[tuple(idx)], r)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(np.isfinite(sg) & (sg > 0.0), out / sg, np.nan)

    def _q_flow(self):
        """ХОД. Прошлое лежит на СВОИХ углах и приводится к нынешним — иначе собственный поворот
        глаза войдёт в поток как движение мира. `flow` не переносится: он сравнение двух мигов."""
        pv, (pty, ptx) = self._prev_q, self._prev_th
        if pv is None or pty is None or self.q is None:
            return None
        if not (np.array_equal(pty, self.th_y) and np.array_equal(ptx, self.th_x)):
            pv = _regrid(pv, pty, ptx, self.th_y, self.th_x)
        if pv is None or np.shape(pv) != np.shape(self.q):
            return None
        return (np.asarray(self.q, float) - pv) / max(self._dt, 1e-6)

    def _q_unlike(self):
        """НЕПОХОЖЕСТЬ НА ПОВЕРХНОСТЬ ПОД КОЛЁСАМИ. Опора — низ поля зрения ПО КУРСУ, а не середина
        кадра: при повёрнутом глазе серединой была бы обочина. Медиана по КОНЕЧНЫМ отсчётам."""
        im = self.view
        if im is None or np.ndim(im) != 3:
            return None
        # ⊗⊗⊗⊗ ОПОРА АДРЕСОВАНА УГЛОМ, А НЕ НОМЕРОМ КЛЕТКИ. `[-4:, cc±8]` значило «пол на 2.8-3.1 м»
        # при поле до +29° и «пол на 0.90-1.01 м» при поле до +60° — то есть НОМЕР сменил величину,
        # как только пришла периферия и низ поля стал краем ТЕЛА. Мерено 08-28 парно на одних
        # кадрах: `unlike` 0.8738 → 0.5399, то есть до случайности.
        # ⊗⊗⊗⊗ И ОПОРА БОЛЬШЕ НЕ БЕРЁТСЯ ВЕРДИКТОМ. Стояло «пол по курсовому столбцу», то есть
        # чтение `floor` — а оно снесено как вердикт, отвечавший ДА почти везде (98.4% при истине
        # 57.0%). Игорь 08-30: «может, и `unlike` неправильный, если ему нужен пол». Вопрос его
        # законен — «не похоже на то, по чему еду» есть лучшее наше чтение без глубины, — а вот
        # ОПОРА наследовала дефект вердикта.
        # ⊙ Теперь опора берётся ВЕЛИЧИНОЙ: те клетки курсового столбца, у которых ВЫСОТА ГЛАЗА НАД
        #   ПОВЕРХНОСТЬЮ такая же, как у большинства столбца. Медиана робастна, дорога занимает
        #   бо́льшую часть курса под горизонтом, и никакой категории при этом не спрашивается.
        # ⚠ Допуск — СВОЙ РАЗБРОС столбца (MAD), а не выбранное число; при вырожденном разбросе
        #   берётся всё конечное, и это честнее, чем пустая опора.
        ov = np.asarray(self.eye_over, float) if self.eye_over is not None else None
        cc = int(np.argmin(np.abs(np.asarray(self.th_x, float))))
        if ov is None or ov.shape != np.shape(im)[:2]:
            return None
        col = ov[:, cc]
        fin = np.isfinite(col)
        if not fin.any():
            return None
        med = float(np.median(col[fin]))
        mad = float(np.median(np.abs(col[fin] - med)))
        fl = np.zeros(ov.shape, bool)
        fl[:, cc] = fin & (np.abs(col - med) <= (1.4826 * mad if mad > 0 else np.inf))
        m = fl[:, cc] & np.isfinite(np.asarray(im, float)[:, cc]).all(axis=-1)
        if not m.any():
            return None
        pat = np.asarray(im, float)[m, cc]
        return np.linalg.norm(np.asarray(im, float)
                              - np.median(pat, axis=0)[None, None, :], axis=2)

    def _q_chroma_edge(self):
        """ЦВЕТ И ГРАНИЦА — одно поле, два вопроса: разрыв против плавного.
        ⚠ NaN вне поля источника убивает грань ЦЕЛИКОМ и тихо (медиана от NaN есть NaN). Честная
        замена — медиана СВОЕГО канала, а не ноль: ноль есть чёрный, то есть выдуманный контраст.
        ⊘ ГРАНЬ МОЛЧИТ (0.4% клеток против 10.9% у прежнего тракта), и причина НЕ в величине:
        гипотеза «дело в `q` против `z`» проверена и убита — с `z` вышло 0.5% при том же лифте."""
        from process.retina_ops import _feature_edge, _opponent_field
        im = self.view
        if im is None or np.ndim(im) != 3 or self.q is None:
            return None, None
        a3 = np.asarray(im, float)
        fin = np.isfinite(a3)
        if not fin.all():                 # молчание — медианой СВОЕГО канала, а не нулём
            a3 = np.where(fin, a3, np.nanmedian(a3) if fin.any() else 0.0)
        ca, cb = _opponent_field(a3)
        e = _feature_edge(a3, cue=self.edge_e)
        return np.stack([ca, cb], axis=-1), (None if e is None else np.asarray(e, float))

    def surfaces(self, block: int = 8):
        """Обёртка КЭША: сам расчёт — в `_surfaces`. Куски — самый дорогой вопрос к Ψ, и его
        спрашивают пятеро (`floor` · `q_model` · его σ · `floor_fit` · заполнение молчания); без
        кэша он считался ПЯТЬ раз за тик, и `redundancy_probe` поймал это как 45% → 85%."""
        got = self._read.get("surfaces")
        if got is None:
            got = self._read["surfaces"] = self._surfaces(block)
        return got

    def _surfaces(self, block: int = 8):
        """КУСКИ ПОВЕРХНОСТИ — и ПОЛ ЕСТЬ ЧАСТНЫЙ СЛУЧАЙ, а не отдельный орган.
        → (предсказание по клеткам, его σ, (смещение, наклон, ошибка наклона) у ПОЛА)

        ⭐ `q` АФФИННА В ТАНГЕНСАХ ⇒ ВСЯКАЯ плоскость есть ПРЯМАЯ `q = a + b·tanθy + c·tanθx`, три
        числа на кусок вместо ~590 тысяч независимых. Прежде ядро подгоняло ровно ОДНУ плоскость —
        землю, — и оттого пол был отдельным вопросом с отдельным правилом. Здесь подгоняются ВСЕ
        куски, а пол оказывается тем из них, у кого **наклон против тангенса РОВНО ЕДИНИЦА**:
        закон дома, который до сих пор только ПРОВЕРЯЛСЯ, теперь ВЫБИРАЕТ.

        Как куски находятся, без единого бара в единицах мира:
          ① блок клеток даёт свою плоскость МНК — три числа и невязка;
          ② соседние блоки сливаются, если каждый предсказывает центр другого ВНУТРИ σ — то же
             сравнение в единицах собственной неуверенности, что и всякое чтение;
          ③ кусок пере-подгоняется целиком, и его σ есть невязка ПРЕДСКАЗАНИЯ, а не подгонки:
             подгонка к своему же сносу ложится идеально и заявляет высокую точность.
        ⚠ Небо в подгонку не пускается ТОЙ ЖЕ разрешимостью (`q > σ`), а не баром."""
        q = np.asarray(self.q, float)
        if q.ndim != 2 or self.th_y is None:
            return (None, None, None, None)
        sg = np.asarray(self.sigma, float)
        H, W = q.shape
        ty = np.tan(np.asarray(self.th_y, float))[:, None] * np.ones((1, W))
        tx = np.tan(np.asarray(self.th_x, float))[None, :] * np.ones((H, 1))
        ok = np.isfinite(q) & np.isfinite(sg) & (self.sky >= 1.0)
        nby, nbx = (H + block - 1) // block, (W + block - 1) // block
        cf = np.full((nby, nbx, 3), np.nan)
        rs = np.full((nby, nbx), np.nan)
        for by in range(nby):
            for bx in range(nbx):
                sl = (slice(by * block, (by + 1) * block), slice(bx * block, (bx + 1) * block))
                m = ok[sl]
                k = int(m.sum())
                if k < 6:                      # из трёх точек плоскость выходит без остатка
                    continue
                A = np.stack([np.ones(k), ty[sl][m], tx[sl][m]], axis=1)
                try:
                    c, *_ = np.linalg.lstsq(A, q[sl][m], rcond=None)
                except np.linalg.LinAlgError:
                    continue
                cf[by, bx] = c
                rs[by, bx] = float(np.sqrt(np.mean((q[sl][m] - A @ c) ** 2)))
        # ── ② СЛИЯНИЕ: сосед той же поверхности предсказывает меня ВНУТРИ моей σ
        lab = np.full((nby, nbx), -1, np.int32)
        _cy = (np.arange(nby) * block + block * 0.5).clip(0, H - 1).astype(int)
        _cx = (np.arange(nbx) * block + block * 0.5).clip(0, W - 1).astype(int)

        def _pred(c, r, cc):
            return c[0] + c[1] * ty[_cy[r], _cx[cc]] + c[2] * tx[_cy[r], _cx[cc]]

        def _edge_pt(r, c0, r2, c2):
            """ОБЩАЯ ГРАНИЦА ДВУХ БЛОКОВ — точка, где их поверхности КАСАЮТСЯ.

            ⭐⭐⭐⭐⭐ СОГЛАСИЕ СПРАШИВАЕТСЯ ЗДЕСЬ, А НЕ В ЦЕНТРЕ СОСЕДА. У гладкой поверхности две
            касательные плоскости совпадают ТАМ, ГДЕ КАСАЮТСЯ, и расходятся КВАДРАТИЧНО по мере
            удаления. Значит в центре соседа меряется кривизна × расстояние², а на границе —
            СКАЧОК. Прежний вопрос спрашивал «это ровно ОДНА И ТА ЖЕ плоскость?», и настоящая
            дорога честно отвечала НЕТ: мерено 08-30, кусок под колёсами занимал 0.6% поля при
            ЧЕТЫРЁХ разных допусках, включая честно ИЗМЕРЕННЫЙ разброс разности соседей.
            ⊙ «Одна поверхность» ≠ «одна плоскость»: соседние куски делят КАСАТЕЛЬНУЮ.
            ⚠ Нового числа не вводится — меняется ТОЧКА, в которой задан вопрос."""
            return (0.5 * (ty[_cy[r], _cx[c0]] + ty[_cy[r2], _cx[c2]]),
                    0.5 * (tx[_cy[r], _cx[c0]] + tx[_cy[r2], _cx[c2]]))

        def _at(c, pt):
            return c[0] + c[1] * pt[0] + c[2] * pt[1]

        nxt = 0
        for by in range(nby):
            for bx in range(nbx):
                if not np.isfinite(cf[by, bx]).all() or lab[by, bx] >= 0:
                    continue
                lab[by, bx] = nxt
                stack = [(by, bx)]
                while stack:
                    r, c0 = stack.pop()
                    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                        r2, c2 = r + dr, c0 + dc
                        if not (0 <= r2 < nby and 0 <= c2 < nbx) or lab[r2, c2] >= 0:
                            continue
                        if not np.isfinite(cf[r2, c2]).all():
                            continue
                        tol = max(rs[r, c0], rs[r2, c2], 1e-9)
                        # ⊙окно ЗАМЕРА `BADDLE_MERGE=centre` — вернуть прежний вопрос («каждый
                        #   предсказывает ЦЕНТР другого»), чтобы двусторонний судья разметки
                        #   (`honesty`, ранг `eye_over` с истиной `z·tan θy`) мерил ОБА конца на
                        #   одних кадрах, а не по памяти о вчерашнем прогоне.
                        _pt = _edge_pt(r, c0, r2, c2)
                        if os.environ.get("BADDLE_MERGE") == "centre":
                            _ok = (abs(_pred(cf[r, c0], r2, c2) - _pred(cf[r2, c2], r2, c2)) < tol
                                   and abs(_pred(cf[r2, c2], r, c0)
                                           - _pred(cf[r, c0], r, c0)) < tol)
                        else:
                            _ok = abs(_at(cf[r, c0], _pt) - _at(cf[r2, c2], _pt)) < tol
                        if _ok:
                            lab[r2, c2] = nxt
                            stack.append((r2, c2))
                nxt += 1
        if nxt == 0:
            return (None, None, None, None)
        # ── ③ ПЕРЕ-ПОДГОНКА КУСКА ЦЕЛИКОМ, и σ — невязка ПРЕДСКАЗАНИЯ
        cell = np.repeat(np.repeat(lab, block, 0), block, 1)[:H, :W]
        # ⊙ МОЯ КЛЕТКА — низ поля зрения ПО КУРСУ ТЕЛА, а не середина кадра: при повёрнутом глазе
        #   серединой была бы обочина. Тот кусок, которому она принадлежит, и есть пол.
        _cc = int(np.argmin(np.abs(np.asarray(self.th_x, float))))
        # ⚠ Низ поля зрения телом ЗАГОРОЖЕН, и там измерения может не быть вовсе: ищется САМАЯ
        #   НИЖНЯЯ ИЗМЕРЕННАЯ клетка по курсу, без ограничения на сколько строк смотреть — иначе
        #   ограничение стало бы тем же баром, только в строках.
        _col = np.flatnonzero((cell[:, _cc] >= 0) & ok[:, _cc])
        _mine = int(cell[_col[-1], _cc]) if _col.size else -1
        pred = np.full((H, W), np.nan)
        psig = np.full((H, W), np.nan)
        eye = np.full((H, W), np.nan)     # ВЫСОТА ГЛАЗА НАД ПОВЕРХНОСТЬЮ, высот глаза
        best = None
        for i in range(nxt):
            m0 = cell == i
            m = m0 & ok
            k = int(m.sum())
            if k < 6:
                continue
            A = np.stack([np.ones(k), ty[m], tx[m]], axis=1)
            try:
                c, *_ = np.linalg.lstsq(A, q[m], rcond=None)
            except np.linalg.LinAlgError:
                continue
            pred[m0] = c[0] + c[1] * ty[m0] + c[2] * tx[m0]
            r = float(np.sqrt(np.mean((q[m] - A @ c) ** 2)))
            _pm = getattr(self, "_prev_q", None)      # невязка ПРЕДСКАЗАНИЯ, а не подгонки
            if _pm is not None and np.shape(_pm) == q.shape:
                _in = np.abs(q[m] - np.asarray(_pm, float)[m])
                _in = _in[np.isfinite(_in)]
                if _in.size >= 4:
                    r = max(float(np.sqrt(np.mean(_in ** 2))), r)
            psig[m0] = r
            # ── ПОЛ: тот кусок, у кого НАКЛОН ПРОТИВ ТАНГЕНСА ЕДИНИЦА. Ни класса, ни семантики.
            # ⭐⭐⭐⭐⭐ И У ЗЕМЛИ НЕТ СВОБОДНОГО ЧЛЕНА: её `q` обязана быть НУЛ�ём НА ГОРИЗОНТЕ, а
            # горизонт даёт ПОСАДКА ТЕЛА (мерено: детектор −18.0 мрад · посадка −1.0 · отвес −85.5),
            # и он уже стои́т в θy = 0. Свободный член у пола есть не степень свободы, а ОШИБКА
            # ГОРИЗОНТА, и подгонять его нельзя.
            # ⊗ Пока он был свободен, он торговался с наклоном: мерено 08-27 на 16 кадрах живого
            #   мира, `corr(наклон, смещение) = +0.880` при `corr(наклон, посадка)` всего +0.310 —
            #   то есть качка авто давала ~10% дисперсии, а вырожденность подгонки ~77%.
            #   Закрепив смещение: СКО наклона **0.0801 → 0.0029 (в 27.7 раза)**, среднее
            #   0.922 → 0.985, и объявленная σ наконец СОВПАЛА с прожитым разбросом.
            # ⊙ Прочие куски — стены, борта, машины — свободный член сохраняют: они горизонта не
            #   касаются, и у них это настоящая степень свободы.
            A1 = ty[m][:, None]
            try:
                c1, *_ = np.linalg.lstsq(A1, q[m], rcond=None)
            except np.linalg.LinAlgError:
                c1 = None
            if c1 is not None:
                r1 = float(np.sqrt(np.mean((q[m] - A1 @ c1) ** 2)))
                sp = float(np.sum(ty[m] ** 2))
                err = (r1 / np.sqrt(sp)) if sp > 0 else float("nan")
                # ⊗⊗⊗⊗ И ВЫБИРАЕТСЯ ПОЛ НЕ БАРОМ, А ТЕМ, ЧТО Я НА НЁМ СТОЮ. Здесь стояло
                # «наклон ближе единицы, чем max(3·err, 0.35), и кусок покрупнее» — а 0.35 есть
                # подобранное число, и оно пропускало чужие куски: мерено 08-27, на трёх кадрах
                # из тринадцати выбор перескакивал на кусок с наклоном 1.19-1.21.
                # ⊙ У пола есть признак БЕЗ ЧИСЛА: это поверхность, на которой стои́т ТЕЛО. Клетка
                #   под колёсами — низ поля зрения по КУРСУ, — и кусок, которому она принадлежит,
                #   и есть пол. Ни бара, ни класса, ни семантики.
                # ⚠ Наклон при этом НЕ ПОДГОНЯЕТСЯ под единицу: он остаётся ЗАМЕРОМ, и его
                #   отклонение от закона есть то, что судят. Выбор куска и проверка закона —
                #   разные вещи, и смешивать их значило бы подтверждать себя.
                # ⭐⭐⭐⭐⭐ ВЫСОТА ГЛАЗА НАД ПОВЕРХНОСТЬЮ — ВЕЛИЧИНА, А НЕ ВЕРДИКТ «ПОЛ».
                # Глаз на высоте `h` над поверхностью с уклоном `α` видит
                # `q = tan θy/h + tan α/h` ⇒ НАКЛОН против тангенса есть в точности `1/h`, и он
                # ОДИН И ТОТ ЖЕ у ровной дороги и у пандуса, по которому я еду (вопрос Игоря
                # 08-30: «а как же езда по наклонной области? это тоже пол»). Свободный член при
                # этом есть ТАНГЕНС УКЛОНА, а не «ошибка горизонта».
                # ⊙ Отсюда всё, и одной величиной: моя высота ⇒ та же поверхность · меньше ⇒
                #   ступень вверх · больше ⇒ провал · наклон к нулю ⇒ стена (высота к ∞).
                # ⚠ ПОТРЕБИТЕЛЬ НЕ СРАВНИВАЕТ С ЕДИНИЦЕЙ. Систематика жива — подо мной читается
                #   1/0.981 = 1.019, и сверяющий с 1.000 объявил бы свою дорогу двухпроцентной
                #   ямой. Сравнивать надо ИЗМЕНЕНИЕ вдоль пути: общий множитель в нём сокращается,
                #   и абсолютная калибровка рулю не нужна.
                if np.isfinite(c1[0]) and abs(float(c1[0])) > 1e-9:
                    eye[m0] = 1.0 / float(c1[0])
                if i == _mine:
                    best = (k, 0.0, float(c1[0]), err)
        fit = None if best is None else (best[1], best[2], best[3])
        return (pred, psig, fit, eye)


#: МЕРКА СТАРЕНИЯ ПЕРЕНОСА — СВОЯ ШИРИНА: проехав её, я вижу другую сцену.
LAM_CARRY = 2.0 * 0.6


def evidence(psi: Psi, left, right, wide, act: Act, verge=None, witness=None):
    """EVIDENCE — задержать ⊕ сравнить. ДВА ГЛАЗА ВСЕГДА, ПЕРИФЕРИЯ ВСЕГДА.

    Возвращает то, что кладётся в паспорт: `q` ⊕ две σ ⊕ ЧЕМ отвечено ⊕ вид ⊕ ЧЕМ отвечен вид ⊕
    вердикт канала со своей σ. Запасных путей нет: не подали источник — клетки, которые он кормит,
    говорят «нет», а не отвечают худшим телом.

    ⊙ Габоры и сшивка свидетелей ЗОВУТСЯ КАК ЕСТЬ (`_earned_disparity`) — они не энтропия, а
    измеренная физика с паспортом 0.042 px. Ядро принимает у них то, что они уже знают поклеточно
    и до сих пор выбрасывали: ЧЕМ отвечена клетка.
    ⊙ Периферия даёт ВИД и не даёт ДАЛЬНОСТЬ — это анатомия, а не экономия: за краем бинокулярной
    зоны стерео не существует."""
    from process.video import _earned_disparity, _sample_angles, phase_noise_px
    law = act.sharp.law
    ty, tx = psi.th_y, psi.th_x
    n = (len(ty), len(tx))
    # ⭐⭐⭐⭐⭐ ПРИОР БЕРЁТСЯ У СВОЕГО ПРОШЛОГО, А НЕ У КОНТРАКТА МИРА. Приором канала служила
    # ОБЪЯВЛЕННАЯ ПЛОСКОСТЬ ПОЛА — единственное место, где контракт мира входит ВНУТРЬ измерения,
    # и мерено 08-30, сколько он диктует: сдвиг приора на 10% двигает дальность на ~4%
    # (смещение `z` при приоре ×0.9 · ×1.0 · ×1.1 = **−1.3% · +2.6% · +7.4%**).
    # ⊙ А прошлое уже лежит здесь: `advect` идёт ДО `evidence` и держит Ψ, перенесённую движением
    #   тела. Это и есть ВЕРГЕНЦИЯ: глаз сводится туда, где по СВОЕЙ удержанной модели ждёт
    #   поверхность, а вход правит разность фаз (`vision-and-motor.md` §2б).
    # ⊙ Смешивать не надо руками: `verge` принимает ПАРУ (значение, σ), и канал складывает её с
    #   плоскостью ПО ТОЧНОСТИ — где поле знает, побеждает его прошлое; где молчит, плоскость
    #   подхватывает. Ни нового закона, ни нового числа.
    # ⚠ ПЕТЛЯ НАЗВАНА: поле может подтверждать себя. Ловит её СМЕЩЕНИЕ `z` против ИСТИНЫ МИРА —
    #   при самоподтверждении оно уезжает, а компетентность растёт ложно.
    if verge is None and psi.q is not None and psi.th_y is not None:
        from process.video import _pixel_cells
        _hw = np.shape(left)[:2]
        _kq = q_per_px(_hw[1])
        _jy, _jx = _pixel_cells(law, ty, tx, _hw)
        _qp = np.asarray(psi.q, float)[_jy[:, None], _jx[None, :]]
        _sp = np.asarray(psi.sigma, float)[_jy[:, None], _jx[None, :]]
        with np.errstate(invalid="ignore", divide="ignore"):
            verge = (np.where(np.isfinite(_qp), _qp / _kq, np.nan),
                     np.where(np.isfinite(_sp) & (_sp > 0.0), _sp / _kq, np.nan))
    got = _earned_disparity(np.asarray(left), np.asarray(right), with_conf=True,
                            verge=verge, witness=witness)
    if got is None:
        blank = np.full(n, np.nan)
        _v, _sv, _rv = _view_on_angles(psi, left, None, wide, act)
        return (blank, blank, blank, np.zeros(n, np.uint8), _v, _sv, _rv,
                blank, blank, np.full(n, np.inf))
    d_px, sig_px, fig_px, figsig_px = got[0], got[1], got[2], got[3]
    src_px = got[4] if len(got) > 4 else None
    q_src, sq_src = earned_q(d_px, sig_px if sig_px is not None else phase_noise_px())
    # КЛЕТКА ОТВЕЧАЕТ ПИКОМ СВОЕЙ ПОПУЛЯЦИИ, а не средним по следу; популяция стои́т на ОСТАТКЕ от
    # поверхности, поэтому приором идёт профиль пола — та же геометрия, что у самого канала.
    from adapters.phase_visual import SPATIAL_FREQS as _SF
    kq = q_per_px(np.shape(q_src)[1])
    q = gather_angles(q_src, law, ty, tx,
                      weight=1.0 / np.maximum(np.asarray(sq_src, float), 1e-6) ** 2,
                      # ⊗⊗⊗⊗ ОБЪЯВЛЕННОГО ПРОФИЛЯ ПОЛА ЗДЕСЬ БОЛЬШЕ НЕТ. Он стоял ПРИОРОМ
                      # популяции: остаток брался ОТ него и он же возвращался обратно — то есть
                      # контракт мира входил в дальность и после того, как его вынесли из сшивки.
                      # ⊗ И он ПОДТВЕРЖДАЛ САМ СЕБЯ: с ним найденная земля давала наклон 1.000,
                      #   без него — 0.754, что в точности равно исторически записанному
                      #   0.760 ± 0.070. «Ровно единица» была не измерением, а эхом приора.
                      # ⊙ Популяция теперь стои́т вокруг СВОЕЙ МЕДИАНЫ (`gather_angles` умеет это
                      #   сам), и `honesty` вне пола — колонка, которую гейт и судит, — от этого
                      #   выигрывает: σ 0.6350 → 0.6403 при сопернике 0.6365 → 0.6315.
                      prior=None,
                      tune=(0.5 / max(_SF)) * kq, span=(0.5 / min(_SF)) * kq)
    sm = _sample_angles(np.asarray(sq_src, float), law, ty, tx)
    _m = float(np.nanmedian(sm)) if np.isfinite(sm).any() else 0.0
    sm = np.where(np.isfinite(sm), sm, _m)
    sig = own_error(q, sm)          # σ полная: невязка с ОКРЕСТНОСТЬЮ, две ступени (шкала 1.29)
    src = (np.zeros(n, np.uint8) if src_px is None
           else np.nan_to_num(_sample_angles(np.asarray(src_px, float), law, ty, tx, order=0),
                              nan=0.0).astype(np.uint8))
    src = np.where(np.isfinite(q), np.maximum(src, np.uint8(SRC_STEREO)),
                   np.uint8(SRC_NONE)).astype(np.uint8)
    fig = _sample_angles(np.asarray(fig_px, float), law, ty, tx, order=0)
    fsg = _sample_angles(np.asarray(figsig_px, float), law, ty, tx, order=0)
    view, src_view, res_view = _view_on_angles(
        psi, left, _align_right(right, d_px), wide, act)
    # ⭐⭐⭐⭐⭐ ЭНЕРГИЯ ГРАНИ ПРИХОДИТ ОТ БАНКА, А НЕ ВЫВОДИТСЯ ЗАНОВО ИЗ ВИДА.
    # ⊗ `edge_energy` (тонкая октава, полное разрешение входа) построена давно и зрительным трактом
    #   НЕ ЗВАЛАСЬ НИ РАЗУ — её звал один `letters`. А грань тракт считал `sobel`-ом по УЖЕ
    #   ПЕРЕ-СЭМПЛИРОВАННОМУ виду, то есть ВЫВОДИЛ СВОЙ ВХОД вместо того, чтобы получить его.
    # ⊙ Мерено 08-28 (AUC против шва класса, на ОДНИХ И ТЕХ ЖЕ клетках Ψ, допуск 2):
    #   энергия банка **0.7606** против **0.6409** у нынешнего признака, при случайном 0.5000.
    #   Банк уже ответил; вид пересчитывал ответ заново и хуже на 0.12.
    from adapters.phase_visual import default_adapter as _pa
    _ee = _pa().edge_energy(np.asarray(left, np.float32))
    edge_e = (np.full(n, np.nan) if _ee is None
              else _sample_angles(np.asarray(_ee, float), law, ty, tx))
    return (q, sig, sm, src, view, src_view, res_view, edge_e, fig,
            np.where(np.isfinite(fsg), fsg, np.inf))


def _align_right(right, d_px):
    """ПРАВЫЙ КАДР В СИСТЕМУ ЛЕВОГО — по ИЗМЕРЕННОМУ диспаритету, а не наложением как есть.

    ⊗⊗⊗⊗ ТОЧКА МИРА ВИДНА ДВУМ ГЛАЗАМ ПОД РАЗНЫМИ УГЛАМИ, и разница эта и ЕСТЬ диспаритет. Сэмплить
    правый кадр законом ЛЕВОЙ камеры значит класть каждый его пиксель не туда, где он на самом
    деле, — и промах тем больше, чем ближе предмет. Бинокулярная суммация, купленная таким
    наложением, платит за √2 рассовмещением у всего ближнего плана.
    ⊙ Диспаритет уже измерен ЭТИМ ЖЕ кадром (`_earned_disparity`), поэтому сведение ничего не стои́т
    и ничего не выдумывает: `выровненный[y, x] = правый[y, x − d(y, x)]`.
    ⊙ Где диспаритета нет (канал молчит), правого глаза в виде НЕТ ВОВСЕ — свести его нечем, а
    класть несведённым значит вносить ошибку под видом второго свидетеля."""
    from scipy.ndimage import map_coordinates
    a = np.asarray(right, np.float32)
    d = np.asarray(d_px, float)
    if a.ndim == 2:
        a = a[..., None]
    if d.shape[:2] != a.shape[:2]:
        return None
    h, w = a.shape[0], a.shape[1]
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    xr = xx - d
    ok = np.isfinite(xr) & (xr >= 0) & (xr <= w - 1)
    out = np.full(a.shape, np.nan)
    for c in range(a.shape[2]):
        v = map_coordinates(a[..., c], [yy, np.nan_to_num(xr)], order=1,
                            mode="constant", cval=np.nan)
        out[..., c] = np.where(ok, v, np.nan)
    return out


def _view_on_angles(psi: "Psi", sharp, right, wide, act: "Act"):
    """ВИД НА УГЛАХ — ИНТЕГРАЛОМ ПО СЛЕДУ, И ИСТОЧНИКИ СКЛАДЫВАЮТСЯ ТОЧНОСТЬЮ.
    → (вид, ЧЕМ отвечен преимущественно, УГЛОВОЕ РАЗРЕШЕНИЕ клетки)

    ⊗⊗⊗⊗ ТРИ ВЕЩИ, КОТОРЫЕ ЗДЕСЬ БЫЛИ СДЕЛАНЫ НЕВЕРНО, И ВСЕ ТРИ ПРО ОДНО — про то, что четыре
    зоны сетчатки (фовея · периферия острого · зона наложения · край) различались только тем, кто
    выиграл ПЕРЕКЛЮЧАТЕЛЬ:
      ① вид брался ТОЧКОЙ (`map_coordinates`), а дальность — ИНТЕГРАЛОМ по следу: два закона
        выборки на одной сетке. Цена точки мерена и растёт наружу (p90 12.8%, на 10° — 21.4%);
      ② источники складывались двоично («острая где конечна, широкая где nan»), при том что закон
        дома — `p = 1/σ²`, каждый источник про себя. У острой шаг 6.7 угл.мин/px, у широкой 50.1;
      ③ у клетки не было ПАСПОРТА РАЗРЕШЕНИЯ — она знала, ЧЕМ отвечена, но не знала, с какой
        угловой плотностью, а именно это и отличает фовею от края.
    ⊙ Теперь: след интегрируется, вклад источника есть доля его точности, и клетка отдаёт свою
    итоговую разрешающую способность `1/√Σ(1/шаг²)` — величину, которой её потребитель сможет
    взвешивать всё остальное.
    ⚠ `nan` вне поля источника не участвует и не отравляет: вес там ноль, а не «чёрное»."""
    from process.retina_ops import gather_mean
    ty, tx = psi.th_y, psi.th_x
    n = (len(ty), len(tx))
    # ⊗⊗⊗⊗ ВТОРОЙ ГЛАЗ ДАВАЛ ТОЛЬКО ДИСПАРИТЕТ, А ЕГО ВИД ВЫБРАСЫВАЛСЯ ЦЕЛИКОМ. В зоне
    # наложения оба глаза видят одно и то же с ОДИНАКОВОЙ оптикой — значит по закону дома они
    # обязаны складываться, и это даёт √2 по шуму даром. Пара строилась ради глубины, и половина
    # того, что она приносит, уходила в никуда.
    # ⚠ Правый глаз смещён базой, и на УГЛАХ это смещение зависит от дальности — параллакс. Здесь
    #   он входит той же оптикой, что и левый: на дальнем плане (где база ничтожна против `z`) это
    #   верно с точностью до диспаритета, а вблизи внесёт размытие. Цена названа, и её судит σ.
    srcs = [(np.asarray(sharp, np.float32), act.sharp, VIEW_SHARP)]
    # ⊙окно ЗАМЕРА `BADDLE_VIEW_RIGHT=0` — отнять правый глаз У ВИДА (глубину он даёт по-прежнему).
    #   Цена неснятого параллакса названа тремя строками ниже и НИ РАЗУ НЕ МЕРЕНА: правый глаз
    #   входит сюда оптикой ЛЕВОГО, значит вблизи его вид сдвинут на диспаритет и размывает.
    if right is not None and os.environ.get("BADDLE_VIEW_RIGHT") != "0":
        srcs.append((np.asarray(right, np.float32), act.sharp, VIEW_SHARP))
    if wide is not None and act.wide is not None:
        srcs.append((np.asarray(wide, np.float32), act.wide, VIEW_WIDE))
    num = np.zeros(n + (3,), float)
    den = np.zeros(n, float)
    best = np.zeros(n, float)
    code = np.zeros(n, np.uint8)
    for a, op, cd in srcs:
        if a.ndim == 2:
            a = a[..., None]
        v = np.stack([gather_mean(a[..., c], op.law, ty, tx)
                      for c in range(min(3, a.shape[2]))], axis=-1)
        ok = np.isfinite(v).all(axis=-1)
        w = np.where(ok, 1.0 / max(op.step, 1e-9) ** 2, 0.0)
        num += np.where(ok[..., None], np.nan_to_num(v), 0.0) * w[..., None]
        den += w
        take = w > best
        code = np.where(take, np.uint8(cd), code)
        best = np.maximum(best, w)
    live = den > 0.0
    view = np.where(live[..., None], num / np.maximum(den, 1e-300)[..., None], np.nan)
    res = np.where(live, 1.0 / np.sqrt(np.maximum(den, 1e-300)), np.nan)
    return view, code.astype(np.uint8), res
