"""Внутренний глаз: стоячее поле — память о мире, которой у глаза нет (`Sight` считается заново каждый кадр). Поле стоит
там, где стоит сетчатка, — на ВЗГЛЯДЕ МИГА (один взгляд на миг, как у человека: MT/MST ретинотопны): свой поворот головы и
глаза (каналы ⊕ шея ⊕ копия команды глазу) и свой ход вперёд (отолиты ⊕ прожитый ход) входят приором, ход тела течёт от
фокуса расширения — оттуда, куда тело идёт, а не от центра взгляда; на саккаде магно молчит, и поле переносится на скачок
глаза (предсказательное переназначение). Карта одна, классов клеток два (`vision.eye`): крупные (магно) — путь ДВИЖЕНИЯ,
мелкие (парво) — путь ФОРМЫ. Раз на кадр ход мира (поворот ⊕ ход клетки от фокуса) читается крупными клетками из биения во
времени остатком против предсказания; перенесённое им поле мод есть предсказание; толкает остаток, а не вход (где
предсказание право, клетка не шевелится); наверх идёт необъяснённое. Мелкие клетки ходом не держатся — фаза мелкой клетки
заворачивается на ходе мира за кадр, чей бы ход её ни предсказывал. Но в ЭНЕРГИИ мелкой клетки по ориентациям и в её
ЦВЕТЕ фаз нет, и поле держит их ПЛОТНЫМ СЛОЕМ на сетке самих мелких клеток (Игорь 09-29: «поле, основное для внутреннего
глаза, слепое»; «вживую поле меняется непрерывно, а у нас скачками — должно стать более плотное поле, и читать с него»): тот
же ход мира везёт слой — поворот, ход вперёд от фокуса (набегание родительской крупной клетки) — и переназначает на
скачке глаза, а впитывает он прочитанное законом мод. Цвет поверхности слой пишет в меру чистоты колбочек клетки, и
периферия держит цвет, увиденный ближе к центру: она достраивается переносом (у человека цветна лишь фовеа — Otten и др.
2017; переназначение — Duhamel, Colby & Goldberg 1992); с него узнаются вещи и места, и раскладка с глазом не прыгает.
НАБЕГАНИЕ — чтение самого поля (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»): у каждой клетки —
какую долю пути до её содержимого тело прошло за шаг (Lee 1976: обратное время до касания), популяцией этой доли: близкое
набегает быстро, далёкое медленно, едущее вместе с телом (свой капот, машина впереди на том же ходу) — не набегает вовсе.
Дальности и метров поле не знает. Всякое чтение поля есть ландшафт по своей степени свободы против предсказания, осевший к
вершине: поворот мира, набегание клетки, ход тела. Крупные клетки тоже живут там, где их читают (на устройстве, рядом с картой): шаг
мира — одна запись на кадр (`house.device`), наружу едут лишь чтения — и в направлениях (`shift_at`, `unexplained_at`,
`residual`): ими живут метки осмотра и ландшафт взгляда (`vision.colliculus`) и файлы вещей. Потребительского поле не держит:
память актов взгляда — у взгляда, карта головы — у этажа мест (`memory.places.head_view`). Имени поле не знает. Законы — `docs/eye.md` §5.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import TWO_PI
from vision.eye import _BAND_EDGES, cell_dirs, default_eye
from house.laws import HALF_SATURATED

#: лестница чтения поворота — от крупных клеток к мелким, полосами самой сетчатки
_LADDER = ((_BAND_EDGES[2], _BAND_EDGES[3]), (_BAND_EDGES[1], _BAND_EDGES[2]), (_BAND_EDGES[0], _BAND_EDGES[1]))
#: узлов популяции ходов тела на полуось охвата (густо у нуля, где тело стоит и трогается): популяция голосует разом, и
#: вершина её ландшафта — парабола через пик и соседей; мерено 09-25 на `carla_live20` против оседания вершины с допуском в
#: тысячную разноса — при 24 та же вершина (p90 0.004 разноса, при ошибке хода против позы ~0.18), при 12 — p90 0.014
_LAND_N = 24
class InnerEye:
    """Стоячее поле в системе головы: моды крупных клеток прямого взгляда (второй разметки нет; фиксация читает поле своей
    сеткой через ту же карту сбора) ⊕ набегание клеток (`loom`). Поле живёт там, где его читают (на устройстве, рядом с
    картой): шаг мира — одна запись на кадр (`_recorded`), и наружу едут лишь чтения — поворот, ход тела, объяснённое,
    радиальный ход и набегание клеток, необъяснённое и остаток; ими живут метки осмотра, файлы вещей, ландшафт взгляда и
    звенья тела (`vision.look`)."""

    __slots__ = ("eye", "V", "n", "_ecc", "_edge", "_alpha", "_width", "_theta", "_sig", "_c", "_rec",
                 "_mu0", "_e0", "_g0", "_rot", "_rot_g", "_d0", "_foe", "_u", "_area", "_P0", "loom", "tex",
                 "lum", "col", "slip")

    def __init__(self):
        self.eye = default_eye()
        sp = self.eye.spokes
        self.V = None                                             # что поле держит = предсказание — на устройстве, с первого взгляда
        self.loom = None                                          # набегание клетки — доля пути до содержимого за шаг (0 — не набегает)
        self.tex = None                                           # плотный слой: энергия мелкой клетки по ориентациям
        self.lum = None                                           # плотный слой: светлота мелкой клетки (уровни серого)
        self.col = None                                           # плотный слой: цвет мелкой клетки в единицах камеры
        self.n = 0                                                # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye._alpha, dtype=float)
        self._edge = np.asarray(self.eye._ang[1], dtype=float)     # края колец, рад: клетка лежит между своими краями
        self._width = np.diff(self._edge)
        self._area = 2.0 * np.pi * (np.cos(self._edge[:-1]) - np.cos(self._edge[1:])) / float(sp)   # телесный угол клетки
        self._theta = np.asarray(self.eye._theta, dtype=float)
        self._sig = None                                          # σ клетки, рад — с первого взгляда
        self._c = None                                            # геометрия поля на устройстве — на σ источника
        self._rec = {}                                            # записанные шаги поля — на окно поворота (σ и фокус источника)
        self._mu0 = None                                          # необъяснённое последнего шага мира, на клетку
        self._e0 = None                                           # остаток последнего шага мира, энергией клетки
        self._g0 = (0.0, 0.0)                                     # куда смотрел взгляд этого шага (рад, система головы)
        self._rot = (0.0, 0.0)                                    # поворот мира прошлого шага в системе головы — приор следующего
        self._rot_g = (0.0, 0.0)                                  # сдвиг содержимого прошлого шага в системе ВЗГЛЯДА (свой поворот глаза не вычтен; на саккаде — скачок)
        self._d0 = None                                           # ход вперёд этого шага на клетках-целях (от фокуса расширения)
        self._foe = (0.0, 0.0)                                    # фокус расширения этого шага в системе взгляда, рад
        self._u = None                                            # направление хода от фокуса у клеток этого взгляда (x, y)
        self._P0 = None                                           # что поле ждало на этом шаге (перенос прошлого) — на устройстве
        self.slip = np.zeros(2)                                   # куда за шаг сдвинулся кусок, на котором стоит фовея, рад; 0 — шаг не судил

    # ── несущая клетки — у глаза, а не из ширины кольца ───────────
    def _take_sig(self, sight) -> None:
        """Взять σ каждого кольца на этом источнике, рад — раз на источник (его фокус): несущая клетки — `π/σ` её габора
        (`vision.eye._ring_kernels`), и σ задаёт глаз на источнике (в фовее её зажимает пиксель, `_SIGMA_MIN`), а не ширина кольца. В
        углах σ клетки от взгляда не зависит — клетка сетчатки та же, куда бы глаз ни смотрел (у взгляда в сторону пиксельный
        след кольца растянут перспективой ровно во столько, во сколько там больше пикселей на радиан): берётся у первого
        взгляда источника.
        Источник узнаётся своей остротой (`Sight.acuity`, в угле); его смена пересобирает геометрию поля на устройстве и его
        записи."""
        a = float(sight.acuity)
        if self._sig is not None and self._sig.size == len(sight.sigma) and self._c is not None and self._c.acuity == a:
            return
        self._sig = np.arctan(np.asarray(sight.sigma, dtype=float))
        self._c, self._rec = None, {}
        self._dev().acuity = a

    def _k(self) -> np.ndarray:
        """(RINGS,) — несущая кольца, рад⁻¹: `π/σ`, как у ядра клетки (не `π / ширина кольца`: несущая у клетки
        одна — та, что в её ядре)."""
        return np.pi / np.maximum(self._sig, 1e-9)

    def _dev(self) -> SimpleNamespace:
        """Геометрия поля там, где поле живёт, — раз на σ источника: эксцентриситеты, азимуты спиц, ширины колец, ориентации,
        несущие и телесные углы клеток; float32 — сбору (как считал сбор всегда), float64 — чтениям."""
        if self._c is not None:
            return self._c
        torch, dev = torch_device()
        from vision.eye import parvo_eye

        def t(a, dt):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        f32, f64 = torch.float32, torch.float64
        k = self._k()
        # МЕЛКАЯ СЕТКА плотного слоя: её углы и ширины колец; у каждой мелкой клетки — родитель, крупная клетка, в чьё кольцо
        #   и на чью спицу (± полшага) она легла: набегание мелкой клетки — набегание родителя (сетки подобны, у крупной ~49 мелких)
        fe = np.asarray(parvo_eye().ecc_of(), dtype=float)
        fa = np.asarray(parvo_eye()._alpha, dtype=float)
        fw = np.diff(np.asarray(parvo_eye()._ang[1], dtype=float))
        # ФОВЕЯ СТАБИЛИЗАТОРА — мелкие клетки внутри фовеи, взятые изотропно: на кольце спицы шагом его же ширины (клетка так же
        #   широка по кругу, как по радиусу — увеличение коры); иначе центр фовеи считался бы сотнями копий одной точки
        hr, hs = [], []
        for r in np.flatnonzero(fe <= float(self.eye.thf)):
            spk = np.arange(0, fa.size, max(1, int(np.floor(fw[r] / (fe[r] * TWO_PI / fa.size)))))
            hr.append(np.full(spk.size, r))
            hs.append(spk)
        hr, hs = np.concatenate(hr), np.concatenate(hs)
        edge = self._edge
        sp = self._alpha.size
        step = TWO_PI / float(sp)
        parent = (np.clip(np.searchsorted(edge, fe, side="right") - 1, 0, self._ecc.size - 1)[:, None] * sp
                  + (np.floor((fa + 0.5 * step) / step).astype(int) % sp)[None, :])
        fine = SimpleNamespace(ecc32=t(fe, f32), cos_al32=t(np.cos(fa), f32), sin_al32=t(np.sin(fa), f32),
                               rim=parvo_eye().ext,                  # край поля — полуполе глаза (внешний край внешнего кольца)
                               cos_al64=t(np.cos(fa)[None, :], f64), sin_al64=t(np.sin(fa)[None, :], f64),
                               px64=t(fe[:, None] * np.cos(fa)[None, :], f64), py64=t(fe[:, None] * np.sin(fa)[None, :], f64),
                               width32=t(fw, f32), width64=t(fw, f64), parent=t(parent, torch.long),
                               edge64=t(np.asarray(parvo_eye()._ang[1], dtype=float), f64),
                               # ЧИСТОТА ЦВЕТА — закон остроты самого глаза: колбочек в центре клетки ∝ (1 + e/E₂)², сигнал
                               #   оппонентности падает как 1/√n = E₂/(E₂ + e) (Lennie, Haake & Williams 1991)
                               purity32=t(self.eye.thf / (self.eye.thf + fe), f32),
                               hold_r=t(hr, torch.long), hold_s=t(hs, torch.long), hold_w64=t(fw[hr], f64),
                               hold=SimpleNamespace(px64=t(fe[hr] * np.cos(fa[hs]), f64), py64=t(fe[hr] * np.sin(fa[hs]), f64),
                                                    cos_al64=t(np.cos(fa[hs]), f64), sin_al64=t(np.sin(fa[hs]), f64)),
                               shape=(fe.size, fa.size))
        q = np.linspace(0.0, 1.0, _LAND_N + 1) ** 2               # популяция ходов на охват: густо у нуля, реже к охвату
        self._c = SimpleNamespace(
            ecc32=t(self._ecc, f32), rim=self.eye.ext,     # край поля — полуполе глаза (внешний край внешнего кольца)
            cos_al32=t(np.cos(self._alpha), f32), sin_al32=t(np.sin(self._alpha), f32),
            cos_al64=t(np.cos(self._alpha)[None, :], f64), sin_al64=t(np.sin(self._alpha)[None, :], f64),
            px64=t(self._ecc[:, None] * np.cos(self._alpha)[None, :], f64),
            py64=t(self._ecc[:, None] * np.sin(self._alpha)[None, :], f64),
            width32=t(self._width, f32), width64=t(self._width, f64),
            cos_th32=t(np.cos(self._theta), f32), sin_th32=t(np.sin(self._theta), f32),
            cos_th64=t(np.cos(self._theta), f64), sin_th64=t(np.sin(self._theta), f64),
            k32=t(k, f32), k64=t(k, f64), area64=t(self._area, f64),
            pop=t(np.concatenate((-q[:0:-1], q)), f64), win={}, acuity=None, fine=fine)
        return self._c

    def _geo_t(self, foe) -> SimpleNamespace:
        """ГЕОМЕТРИЯ ШАГА на устройстве — где клетки взгляда стоят против хода тела. Сетчатка стоит там, куда смотрит глаз, а
        тело идёт туда, куда идёт: ход вперёд течёт от ФОКУСА РАСШИРЕНИЯ (`foe` — куда идёт тело, в системе взгляда; Gibson 1950)
        вдоль луча от него через клетку, а не по спице взгляда; у фокуса в центре сетчатки это прежние спицы. Плоскость углов —
        тот же закон, каким поле везёт поворот. → (положения клеток px · py, направление хода от фокуса там ux · uy и угол от
        фокуса psi; фокус fx · fy)."""
        return self._geo_cells(self._dev(), foe)

    @staticmethod
    def _geo_cells(c, foe) -> SimpleNamespace:
        """Геометрия шага (`_geo_t`) для клеток сетки `c` — крупной или мелкой (плотный слой)."""
        torch, _dev = torch_device()
        px, py = c.px64, c.py64

        def away(x, y):
            vx, vy = x - foe[0], y - foe[1]
            psi = torch.hypot(vx, vy)
            at = psi > 1e-12                          # клетка в самом фокусе не течёт — ей направление её спицы
            one = torch.where(at, psi, torch.ones_like(psi))
            return (torch.where(at, vx / one, c.cos_al64.expand_as(vx)), torch.where(at, vy / one, c.sin_al64.expand_as(vy)),
                    psi)
        ux, uy, psi = away(px, py)
        return SimpleNamespace(px=px, py=py, ux=ux, uy=uy, psi=psi, fx=foe[0], fy=foe[1])

    def _flow_of(self, q, geo):
        """Ход клетки от фокуса расширения при набегании `q` (доля пути до содержимого за шаг): до шага содержимое было на
        луче ближе к фокусу — `ψ − atan2(sin ψ, cos ψ + q)` (Gibson 1950: мир течёт от точки, куда идёт тело). → (RINGS,
        SPOKES), рад."""
        torch, _dev = torch_device()
        return geo.psi - torch.atan2(torch.sin(geo.psi), torch.cos(geo.psi) + q)

    def _carry(self, F, d, geo, delta=None):
        """Поле по клеткам (`F`, одно число на клетку), перенесённое с содержимым на сдвиг `d` (скачок глаза, поворот мира) ⊕ ход
        вперёд `delta` — `_plain`."""
        ring, spoke, _rw, w = self._shift_map(d, geo, delta)
        return self._plain(F, ring, spoke, w)

    @staticmethod
    def _plain(F, ring, spoke, w):
        """Поле по клеткам `F` (число или вектор на клетку, без несущей), собранное картой сбора (`ring`, `spoke`, вес без
        несущей `w`): СРЕДНИМ соседей-источников — цвет, фактура и набегание не энергия и с долей перекрытия не слабеют;
        источника нет — ноль."""
        torch, _dev = torch_device()
        src = F[ring, spoke]
        ww = w.to(src.real.dtype if src.is_complex() else src.dtype)
        tot = ww.sum(dim=2)
        tail = (1,) * (src.dim() - ww.dim())
        some = (tot > 0.0).reshape(tot.shape + tail)
        num = (ww.reshape(ww.shape + tail) * src).sum(dim=2)
        return torch.where(some, num / torch.where(some, tot.reshape(tot.shape + tail), torch.ones_like(num.real)),
                           torch.zeros_like(num))

    @staticmethod
    def _absorb(P, R, share):
        """Впитать прочитанное `R` в перенесённое `P` законом мод (`_residual`): толкает остаток — доля необъяснённого
        `|R − P| / |R|`, зажатая единицей (пустое прочтение — единица), — и только в меру доли следа, что его читала
        (`share`): где глаз не читал, клетка держит перенесённое."""
        torch, _dev = torch_device()
        E = R - P
        vec = E.dim() == 3
        rn = R.abs().sum(dim=-1) if vec else R.abs()
        en = E.abs().sum(dim=-1) if vec else E.abs()
        mu = torch.where(rn > 1e-9, torch.clamp(en / torch.clamp(rn, min=1e-12), 0.0, 1.0), torch.ones_like(rn))
        g = (share * mu).to(rn.dtype)
        return P + (g[..., None] if vec else g) * E

    def _surface(self, fine, d, args, q) -> None:
        """ПЛОТНЫЙ СЛОЙ ЗА ШАГ — МИР, КАКИМ ЕГО ДЕРЖИТ ПОЛЕ: у мелкой клетки энергия по ориентациям, светлота и цвет её
        поверхности, перенесённые ходом мира — сдвигом `d` (поворот мира шага или скачок глаза; None — первый шаг, переносить
        нечего) и ходом вперёд от фокуса расширения (набегание родительской крупной клетки, `q`; фокус — `args` шага), —
        впитывают то, что видят мелкие клетки этого взгляда (`fine` — моды, видит ли мелкая клетка, светлота, цвет
        поверхности; цвет не читан — nan). Светлота и цвет поверхности — в меру чистоты колбочек у клетки: фовея пишет,
        периферийное прочтение их почти не трогает, и периферия держит увиденное фовеей — достроенное памятью, а не серое."""
        torch, _dev = torch_device()
        fz, fseen, flum, fcol = fine
        pt, pl, pc = self.tex, self.lum, self.col
        if d is not None:
            c = self._dev().fine
            geo = self._geo_cells(c, args[2:4])
            delta = self._flow_of(q.reshape(-1)[c.parent], geo)
            rings, spokes, w, _dx, _dy = self._nb(geo.px - d[0] - delta * geo.ux, geo.py - d[1] - delta * geo.uy,
                                                  c.width64[:, None], c)
            pt = self._plain(self.tex, rings, spokes, w)
            pl, pc = self._plain(self.lum, rings, spokes, w), self._plain(self.col, rings, spokes, w)
        seen = fseen.to(torch.float32)
        self.tex.copy_(self._absorb(pt, fz.real * fz.real + fz.imag * fz.imag, seen))
        # ПОВЕРХНОСТЬ — свет и цвет есть у фовеи (Игорь 10-02: «не нужен цвет там, где его нет, не нужны лишние данные там, где
        #   их нет; цвет и свет точно есть в фовеа»): светлота и цвет пишутся в меру чистоты колбочек клетки (`purity32`), и
        #   периферия держит память фовеи, а не свет своего кадра — периферия у человека несёт контраст и движение
        pur = self._dev().fine.purity32[:, None]
        cl = seen * pur
        self.lum.copy_(pl + cl * (flum - pl))
        #   (цвет не читан — nan, а не ноль: ровно серое прочтение — тоже прочтение и стирает цвет)
        cs = cl * torch.isfinite(fcol.real).to(torch.float32)
        self.col.copy_(torch.where(cs > 0.0, pc + cs * (fcol - pc), pc))

    def _slip_t(self, flum, fseen, d, args):
        """СТАБИЛИЗАТОР — куда за шаг сдвинулся кусок мира, на котором стоит фовея (Игорь 10-01: «взяв в прицел взгляд, я могу
        перемещаться сколько угодно — взгляд чётко стоит на предмете… глазница как стаб в сочетании с мышцами»): светлота мелких
        клеток фовеи этого взгляда против прежней светлоты поля, перенесённой поворотом мира `d` (`args` шага — фокус) — без
        набегания клетки: ход держимой вещи и её ход вперёд под взглядом читаются, а не предполагаются, — при каждом
        сдвиге-кандидате: центрах тех же клеток фовеи (густо у нуля, как острота; окно — сама фовея, дальше — догоняющая
        саккада). Ландшафт — средняя невязка светлоты видящих клеток; чтение — его вершина (ноль — первый кандидат: ровный
        ландшафт сдвига не даёт). Положение, не фаза: перескок фазы у фовеи (шаг вещи больше σ её клетки) его не касается —
        слежение (MT/MST: Rashbass 1961; Lisberger 2010). Мерено 10-01 на столе с точкой: шаг жетона читается наклоном 0.89 ·
        0.96, r 0.98 · 0.96, ошибка p50 0.11° при шаге 0.55°. Индекс вершины — тензором из одного числа (скалярный рвёт запись
        устройства). → (2,) рад, плоскость взгляда."""
        torch, _dev = torch_device()
        c = self._dev().fine
        geo = self._geo_cells(c.hold, args[2:4])
        cx = torch.cat((geo.px.new_zeros(1), c.hold.px64))
        cy = torch.cat((geo.py.new_zeros(1), c.hold.py64))
        rings, spokes, w, _dx, _dy = self._nb(geo.px[None, :] - d[0] - cx[:, None], geo.py[None, :] - d[1] - cy[:, None],
                                              c.hold_w64[None, :].expand(cx.numel(), -1), c)
        was = self._plain(self.lum, rings, spokes, w)
        ok = (w.sum(dim=2) > 0.0) & fseen[c.hold_r, c.hold_s][None, :]
        mis = (torch.where(ok, (flum[c.hold_r, c.hold_s][None, :] - was) ** 2, torch.zeros_like(was)).sum(dim=1)
               / torch.clamp(ok.sum(dim=1), min=1))
        b = torch.argmin(mis).reshape(1)
        return torch.cat((cx[b], cy[b]))

    def view(self):
        """ВИД ВЕЩИ ДЛЯ УЗНАВАНИЯ — с поля, не с мига: плотный слой у взгляда (сетка мелких клеток стоит там, куда смотрит глаз,
        и гуще всего у фовеи) — фактура клеток (√tex — контраст по ориентациям, каким его держит поле) модулем спектра по
        кольцам (сдвиг по кольцам — масштаб вещи — прощён; поворот по спицам нет: «Ь»/«Ъ») ⊕ цвет поверхности (в единицах
        камеры, впитанный чистотой колбочек: цвет вещи — цвет, какой видела фовея), каждый единичным вектором, — на устройстве:
        его читают знакомость (`Familiar`) и проекции в ядро (`Projector`). Мерено 10-01 (`name_laps_probe`, `carla_live2048`):
        на следующих кругах своё 114 · чужое 21 из 1070 взглядов в названное против 75 · 85 у вида сырого взгляда."""
        torch, _dev = torch_device()
        env = torch.fft.rfft(torch.sqrt(torch.clamp(self.tex, min=0.0)), dim=0).abs().reshape(-1)
        col = torch.cat([self.col.real.reshape(-1), self.col.imag.reshape(-1)])

        def unit(v):
            v = v.double()
            m = torch.linalg.vector_norm(v)
            return torch.where(m > 1e-9, v / torch.clamp(m, min=1e-12), v)
        return torch.cat([unit(env), unit(col)])

    def coarse_col(self) -> np.ndarray:
        """(RINGS, SPOKES) complex — цвет поверхности поля, собранный по крупным клеткам (среднее мелких клеток, легших в
        крупную): цвет, увиденный фовеей и перенесённый, — на карте головы им различаются места."""
        torch, _dev = torch_device()
        c = self._dev().fine
        par = c.parent.reshape(-1)
        n = self._ecc.size * self._alpha.size
        cnt = torch.zeros(n, dtype=torch.float32, device=par.device).index_add_(0, par, torch.ones_like(par, dtype=torch.float32))
        s = torch.zeros(n, dtype=self.col.dtype, device=par.device).index_add_(0, par, self.col.reshape(-1))
        return (s / torch.clamp(cnt, min=1.0)).reshape(self._ecc.size, self._alpha.size).cpu().numpy()

    def _fine_t(self, sight) -> tuple:
        """Мелкие клетки того же взгляда (`Sight.fine`) там, где их читали, на всю их сетку: колец, которых взгляд не читал,
        и цвета у серого источника нет — нули."""
        torch, dev = torch_device()
        fr, fs = self._dev().fine.shape
        fz = torch.zeros((fr, fs, self._theta.size), dtype=torch.complex64, device=dev)
        fn = torch.zeros((fr, fs), dtype=torch.bool, device=dev)
        fl = torch.zeros((fr, fs), dtype=torch.float32, device=dev)
        fc = torch.full((fr, fs), complex(float("nan"), float("nan")), dtype=torch.complex64, device=dev)   # цвет не читан
        form = sight.fine
        if form is not None:
            n = int(form.z.shape[0])
            fz[:n] = form.z.to(torch.complex64)
            fn[:n] = form.seen
            fl[:n] = form.lum.to(torch.float32)
            if form.col is not None:
                fc[:n] = form.col.to(torch.complex64)
        return fz, fn, fl, fc

    # ── карта сбора — одна для хода мира, хода тела и чтения фиксацией ─────────────────────────
    def _shift_map(self, d, geo, delta=None, rows=None):
        """Откуда каждая клетка берёт содержимое при сдвиге содержимого на `d`, рад, ⊕ ходе вперёд `delta` (RINGS, SPOKES) —
        своём у клетки, вдоль луча от фокуса расширения (`geo` — геометрия шага, `_geo_t`); `rows` — только эта полоса колец
        → (кольца, спицы, комплексный вес, вес без несущей), см. `_gather_at`.

        Собирание, а не рассеивание: клетка, смотрящая теперь в θ, спрашивает ту, что держала θ − d (рассеивание
        оставляет дыры там, где цель плотнее источника, — в фовее). Одна карта на два вопроса: мир уехал на `d` и
        взгляд ушёл на `−d`. Ход вперёд собирается той же картой: сетчатка лог-полярна, и на плоскости земли
        источник на луче ближе к фокусу грубее ровно во столько, во сколько мир к клетке увеличился."""
        c = self._dev()
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        sx, sy = geo.px[lo:hi] - d[0], geo.py[lo:hi] - d[1]
        if delta is not None:
            sx, sy = sx - delta[lo:hi] * geo.ux[lo:hi], sy - delta[lo:hi] * geo.uy[lo:hi]
        return self._gather_at(sx, sy, c.width64[lo:hi, None])

    def _gather_at(self, sx, sy, width):
        """Источник точки (`sx`, `sy`), рад, для клетки-цели ширины `width`: четыре соседние клетки вокруг точки (два
        кольца × две спицы) → (кольца (…, 4), спицы (…, 4), комплексный вес (…, 4, ORIENTS), вес без несущей (…, 4));
        потребитель складывает по оси соседей. Вес — поворот несущей соседа к той же точке × билинейная доля × согласие масштабов × внутри поля:
        так едут и несущая, и огибающая (одна ближайшая клетка несла бы только несущую). Один закон для карты хода
        мира (`_shift_map`) и кандидатов набегания (`_looming`); сбор считает во float32."""
        torch, _dev = torch_device()
        c = self._dev()
        rings, spokes, w, dx, dy = self._nb(sx, sy, width, c)
        # поправка фазы несущей источника (закон измерен): `k·(−ε_x·cosθ + ε_y·sinθ)`, k = π/σ источника; знак по x
        # обратен наивному (сбор «откуда берёт» переворачивает разности), по y прямой (ядро считает y вниз, поле — вверх)
        phase = c.k32[rings][..., None] * (dy[..., None] * c.sin_th32 - dx[..., None] * c.cos_th32)
        return rings, spokes, torch.complex(torch.cos(phase), torch.sin(phase)) * w[..., None], w

    @staticmethod
    def _nb(sx, sy, width, c):
        """Четыре соседние клетки сетки `c` (крупной или мелкой) вокруг точки (`sx`, `sy`), рад, для клетки-цели ширины
        `width` → (кольца, спицы, вес — билинейная доля × согласие масштабов × внутри поля, промах точки мимо центров
        соседей dx · dy)."""
        torch, _dev = torch_device()
        ex = c.ecc32
        sx, sy = sx.to(torch.float32), sy.to(torch.float32)
        ecc_s = torch.hypot(sx, sy)
        ang_s = torch.remainder(torch.atan2(sy, sx), float(TWO_PI))
        n_r, n_s = ex.numel(), c.cos_al32.numel()
        r_lo = torch.clamp(torch.searchsorted(ex, ecc_s.contiguous(), right=True) - 1, 0, n_r - 1)
        r_hi = torch.clamp(r_lo + 1, max=n_r - 1)
        e_lo, e_hi = ex[r_lo], ex[r_hi]
        span = e_hi - e_lo
        t_r = torch.clamp((ecc_s - e_lo) / torch.clamp(span, min=1e-12), 0.0, 1.0) * (span > 0)
        f = ang_s * float(n_s / TWO_PI)                                 # спицы равномерны от нуля
        fl = torch.floor(f)
        s_lo = torch.remainder(fl.long(), n_s)
        s_hi = torch.remainder(s_lo + 1, n_s)
        t_a = f - fl
        rings = torch.stack((r_lo, r_lo, r_hi, r_hi), dim=-1)
        spokes = torch.stack((s_lo, s_hi, s_lo, s_hi), dim=-1)
        u_r, u_a = 1.0 - t_r, 1.0 - t_a
        bw = torch.stack((u_r * u_a, u_r * t_a, t_r * u_a, t_r * t_a), dim=-1)
        # ВНУТРИ ПОЛЯ — до внешнего края внешнего кольца (`rim`), не до его центра: клетка покрывает своё кольцо до края; край по
        #   центру резал внешние клетки пополам, и округление float32 выбрасывало их собственный центр при нулевом сдвиге (8 из 26
        #   крупных, 64 из 181 мелких: предсказание 0, остаток — вся энергия, вечный разрыв у края поля)
        inside = (ecc_s <= c.rim)[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * c.cos_al32[spokes]                # промах точки мимо центра каждого соседа
        dy = sy[..., None] - e_nb * c.sin_al32[spokes]
        # вес по согласию масштабов — отношение ширин колец источника и цели: грубое в тонкое целиком раздувает остаток
        w_nb = c.width32[rings]
        wid = width.to(torch.float32)[..., None]
        w = torch.minimum(w_nb, wid) / torch.maximum(w_nb, wid) * bw * inside
        return rings, spokes, w, dx, dy

    def _transport(self, F, d, geo, delta=None, rows=None):
        """`F`, собранное после сдвига содержимого на `d` ⊕ хода `delta` (`geo`), — утверждение о том, что увидит
        сетчатка; `rows` — только эта полоса колец (лестница поворота), соседи из всего `F`."""
        ring, spoke, rw, _w = self._shift_map(d, geo, delta, rows)
        return (F[ring, spoke] * rw).sum(dim=-2)

    # ── ход мира, прочитанный из самого поля ────────────────────────────────────────────
    def flow(self, z, against, k):
        """Поворот из биения во времени: `z` против `against` полосы колец с несущими `k` → ((δx, δy), уверенность). Сдвиг
        поворачивает фазу клетки на `k·(δx·cosθ − δy·sinθ)`, k = π/σ; восемь ориентаций дают обе неизвестные взвешенным
        МНК замкнутой формой (вес — модуль биения). Нечего читать — нуль."""
        torch, _dev = torch_device()
        c = self._dev()
        b = z * torch.conj(against)
        amp, ph = torch.abs(b).double(), torch.angle(b).double()
        a1 = (k[:, None, None] * c.cos_th64).expand_as(amp)
        a2 = (-k[:, None, None] * c.sin_th64).expand_as(amp)
        s11, s12, s22 = (amp * a1 * a1).sum(), (amp * a1 * a2).sum(), (amp * a2 * a2).sum()
        t1, t2 = (amp * a1 * ph).sum(), (amp * a2 * ph).sum()
        det = s11 * s22 - s12 * s12
        ok = (amp.max() > 1e-12) & (det.abs() >= 1e-12)
        det = torch.where(ok, det, torch.ones_like(det))
        # зажим шириной внешнего кольца — однозначность фазы: дальше ответ заворачивается
        lim = float(self._width[-1])
        dxy = torch.stack((torch.clamp((t1 * s22 - t2 * s12) / det, -lim, lim),
                           torch.clamp((t2 * s11 - t1 * s12) / det, -lim, lim)))
        return torch.where(ok, dxy, torch.zeros_like(dxy))

    def _window_grid(self, live) -> SimpleNamespace:
        """Кандидаты окна поворота (`_window`) — от σ крупнейшей и мельчайшей живой клетки полосы (живые — кольца, которые
        источник видит: у источника у́же полуполя сетчатки внешнее кольцо слепо); раз на σ и живость."""
        torch, dev = torch_device()
        c = self._dev()
        key = tuple(bool(v) for v in live)
        if key in c.win:
            return c.win[key]
        lo, hi = _LADDER[0]
        sig = self._sig[lo:hi]
        lv = np.asarray(key, dtype=bool) if any(key) else np.ones(hi - lo, dtype=bool)
        step = 0.5 * float(sig[lv].min())
        n = int(np.ceil(float(sig[lv].max()) / step))
        g = step * np.arange(-n, n + 1)
        dx, dy = np.meshgrid(g, g, indexing="ij")
        w = SimpleNamespace(g=torch.as_tensor(g, device=dev), n=g.size,
                            vote=torch.as_tensor(np.hypot(dx, dy)[..., None] < sig[None, None, :], device=dev))
        c.win[key] = w
        return w

    def _window(self, z, start, geo, w, own):
        """Поворот из окна вокруг приора — вершиной интерференции крупных колец. Приор (каналы тела или прошлый
        поворот) ставит центр окна: он вектор, а не точное число, и лестница от точки дочитала бы лишь часть промаха.
        Ширина окна — σ крупнейшей живой клетки, шаг кандидатов — половина σ мельчайшей в той же ступени (оттуда
        лестница дочитывает без завёртки). Кольцо складывает биение своих клеток (радиальный ход по спицам гасит себя
        сам) и голосует фазой несущей в своей однозначности ±σ; вершина суммы — начало лестницы; голосовать некому —
        окно остаётся у приора."""
        torch, _dev = torch_device()
        c = self._dev()
        lo, hi = _LADDER[0]
        b = z[lo:hi] * torch.conj(self._transport(self.V, start, geo, delta=own, rows=(lo, hi)))
        live = torch.abs(b).sum(dim=(1, 2)) > 1e-12
        # e^{−ik(dx·cosθ − dy·sinθ)} = e^{−ik·dx·cosθ}·e^{+ik·dy·sinθ}: экспоненты по осям порознь, сумма по ориентациям
        #   одним einsum — 2·G экспонент вместо G² на кольцо-ориентацию
        arg = c.k64[lo:hi][None, :, None] * w.g[:, None, None]
        px, py = -arg * c.cos_th64, arg * c.sin_th64
        ex = b.sum(dim=1).to(torch.complex128)[None] * torch.polar(torch.ones_like(px), px)
        ey = torch.polar(torch.ones_like(py), py)
        e = torch.einsum("iro,jro->ijr", ex, ey).real                              # (кандидаты², кольца)
        # индекс — тензором из одного числа, не скаляром: скалярный индекс устройство отдаёт хосту, и запись рвётся
        i = torch.argmax((e * (w.vote & live[None, None, :])).sum(dim=2).reshape(-1)).reshape(1)
        return torch.where(live.any(), start + torch.cat((w.g[i // w.n], w.g[i % w.n])), start)

    def _motion(self, z, start, geo, w, own):
        """Поворот мира за кадр, прочитанный остатком → (2,). Находится в окне приора (`_window`) и дочитывается лестницей
        полос от крупных клеток к мелким, каждая ступень против накопленного предсказания. Ход клеток от фокуса расширения
        (`own` — набегание прошлого шага, `_flow_of`) везётся при всяком кандидате поворота: у взгляда в сторону поток хода
        однороден по сетчатке, и лестница читала бы его поворотом."""
        c = self._dev()
        rot = self._window(z, start, geo, w, own)
        for rows in _LADDER:
            lo, hi = rows
            r = self.flow(z[lo:hi], self._transport(self.V, rot, geo, delta=own, rows=rows), c.k64[lo:hi])
            rot = rot + r
        return rot

    def _looming(self, z, rot, geo):
        """НАБЕГАНИЕ КЛЕТКИ — популяцией: кандидат `q` (доля пути до содержимого за шаг, та же популяция, что у хода тела, —
        густо у нуля, ±1: до касания за шаг — и прочь) везёт поле тем же законом сбора, что ход мира: до шага содержимое
        клетки было на луче от фокуса расширения ближе к нему (`_flow_of`); голос кандидата — согласие вида клетки с
        предсказанием (косинус мод при её энергии: судит фаза, не громкость). Набегание клетки — вершина её ландшафта
        (парабола через пик и соседей; сетка неравномерна) — если ландшафт её знает: вершина внутри популяции и пик стоит над
        серединой ландшафта не меньше чем на половину энергии клетки (у гладкого — небо — вершина случайна), и фокус
        расширения лежит дальше своей ширины от клетки (у самого фокуса рычага нет: все кандидаты говорят одно). Ни дальности, ни хода тела: близкое набегает быстро, далёкое медленно,
        едущее с телом — ноль. → (RINGS, SPOKES), доля за шаг; `nan` — клетка набегания не знает."""
        torch, _dev = torch_device()
        c = self._dev()
        x = c.pop
        src = torch.atan2(torch.sin(geo.psi)[None], torch.cos(geo.psi)[None] + x[:, None, None])   # (канд., кольца, спицы)
        wd = c.width64[:, None].expand_as(geo.psi)
        ring, spoke, rw, _w = self._gather_at(geo.fx + src * geo.ux - rot[0], geo.fy + src * geo.uy - rot[1], wd)
        P = (self.V[ring, spoke] * rw).sum(dim=-2)                                  # (канд., кольца, спицы, ор.)
        agree = (z[None] * torch.conj(P)).sum(dim=-1).real
        nrm = torch.clamp(torch.sqrt((P.real * P.real + P.imag * P.imag).sum(dim=-1)), min=1e-12)
        y = (agree / nrm).double()
        n = x.numel()
        j = torch.argmax(y, dim=0)
        jm, jp = torch.clamp(j - 1, min=0), torch.clamp(j + 1, max=n - 1)
        x0, x1, x2 = x[jm], x[j], x[jp]
        y0, y1, y2 = (y.gather(0, k[None])[0] for k in (jm, j, jp))
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        den = torch.where(den == 0.0, torch.ones_like(den), den)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        hump = (a < 0.0) & (j > 0) & (j < n - 1)
        zn = torch.sqrt((z.real * z.real + z.imag * z.imag).sum(dim=-1)).double()
        knows = hump & (y1 - torch.sort(y, dim=0).values[n // 2] >= HALF_SATURATED * zn) & (geo.psi >= c.width64[:, None])
        top = torch.minimum(torch.maximum(-b / (2.0 * torch.where(hump, a, -torch.ones_like(a))), x0), x2)
        return torch.where(knows, top, torch.full_like(top, float("nan")))

    # ── остаток при взгляде ─────────
    def _residual(self, z, seen, P):
        """Остаток шага мира → (необъяснённое на клетку μ, остаток на клетку энергией, впитанное поле, доля объяснённого,
        неожиданность)."""
        torch, _dev = torch_device()
        c = self._dev()
        E = z - P                                              # остаток — то, чего предсказание не объяснило
        # доля остатка — относительно самого измерения `|z − P| / |z|`: относительно суммы обоих новизна занижена
        # по построению (два несвязанных поля дают ≈ 0.7), а когерентность у восьми ориентаций даёт ≈ 1/√8 и
        # случайным векторам. Своё предсказание даёт 0, чужое ≥ 1 зажимается в единицу, пустое — ровно 1.
        zz, ee = torch.abs(z).sum(dim=2), torch.abs(E).sum(dim=2)
        mu = torch.where(zz > 1e-9, torch.clamp(ee / torch.clamp(zz, min=1e-12), 0.0, 1.0), torch.ones_like(zz))
        A = torch.where(seen[..., None], P + mu[..., None] * E, P)
        # неожиданность безразмерна энергией вида (иначе зависела бы от контраста кадра); 1.0 — «предсказание
        # бесполезно». Доля мира — по телесному углу клетки, не по счёту: треть клеток лежит в фовее, которую
        # всякий поворот шире её заменяет целиком, и счёт по клеткам мерил бы поворот, а не мир.
        a = c.area64[:, None] * seen
        tot = a.sum()
        some = tot > 0.0
        explained = torch.where(some, 1.0 - (mu.double() * a).sum() / torch.where(some, tot, torch.ones_like(tot)),
                                torch.zeros_like(tot))
        surprise = torch.where(some, (ee.double() * a).sum() / torch.clamp((zz.double() * a).sum(), min=1e-12),
                               torch.zeros_like(tot))
        return mu, ee, A, explained, surprise

    @staticmethod
    def _readings(rot, explained, surprise, delta, mu, ee, slip):
        """Чтения шага одной строкой — то, что едет наружу: поворот · объяснённое · неожиданность · радиальный ход ·
        необъяснённое · остаток клеток · сдвиг куска под фовеей (набегание клеток наружу не едет: его читает путь в той же записи,
        `reader`)."""
        torch, _dev = torch_device()
        return torch.cat((rot, torch.stack((explained, surprise)), delta.reshape(-1),
                          mu.double().reshape(-1), ee.double().reshape(-1), slip.double().reshape(-1)))

    def _step_t(self, io) -> tuple:
        """Шаг поля на устройстве — одна запись на кадр (`_recorded`): геометрия шага (фокус расширения), поворот мира окном и
        лестницей (ход клеток — набегание прошлого шага), набегание клеток популяцией, перенос, остаток, впитывание мод → (что
        поле ждало, строка чтений). `io.args`: приор поворота (2) · фокус расширения (2) — в системе взгляда · идёт ли тело.
        Клетка, которой источник не видит или чей ландшафт набегания не знает, держит своё прежнее; наружу едет чтение шага — там
        nan (аудит 10-03: заполненное прежним проходило мимо фильтров читателей, и прежний шаг читался снова)."""
        torch, _dev = torch_device()
        prior = io.args[:2]
        geo = self._geo_t(io.args[2:4])
        rot = self._motion(io.z, prior, geo, io.win, self._flow_of(self.loom, geo))
        read = self._looming(io.z, rot, geo) * io.args[4]
        q = torch.where(io.seen & torch.isfinite(read), read, self.loom)
        delta = self._flow_of(q, geo)
        P = self._transport(self.V, rot, geo, delta=delta)
        mu, ee, A, explained, surprise = self._residual(io.z, io.seen, P)
        self.V.copy_(A)
        self.loom.copy_(q)
        slip = self._slip_t(io.flum, io.fseen, rot, io.args)          # до впитывания: прежняя светлота поля ещё та, что держали
        cells = None if io.reader is None else io.reader.fn(self, io, read, mu, rot, geo, delta)   # до впитывания слоя
        self._surface((io.fz, io.fseen, io.flum, io.fcol), rot, io.args, q)
        row = self._readings(rot, explained, surprise, delta, mu, ee, slip)
        if cells is None:
            return P, row, None
        return P, torch.cat((row, cells[0])), cells[1]

    def _saccade_t(self, io) -> tuple:
        """Шаг саккады на устройстве — одна запись: МАГНО МОЛЧИТ, поле переносится на скачок глаза ⊕ свой ход (предсказательное
        переназначение), набегание едет со своим содержимым, взгляд впитывается, плотный слой переназначается; путь читает клетки
        (глаза пары читают и на саккаде) без набегания и необъяснённого. → (что поле ждало, ход вперёд клеток ⊕ строка соседа,
        края соседа)."""
        torch, _dev = torch_device()
        t = io.args
        geo = self._geo_t(t[2:4])
        self.loom.copy_(self._carry(self.loom, t[:2], geo))   # набегание едет со своим содержимым на скачок глаза
        P = self._transport(self.V, t[:2], geo, delta=self._flow_of(self.loom, geo))
        own_t = self._flow_of(self.loom, geo)
        _mu, _ee, A, _ex, _sp = self._residual(io.z, io.seen, P)
        cells = None
        if io.reader is not None:
            shape = tuple(io.z.shape[:2])
            cells = io.reader.fn(self, io, torch.full(shape, float("nan"), dtype=torch.float64, device=io.z.device),
                                 torch.zeros(shape, dtype=torch.float64, device=io.z.device), t[:2], geo, own_t)
        self.V.copy_(A)
        self._surface((io.fz, io.fseen, io.flum, io.fcol), t[:2], t, self.loom)   # плотный слой переназначается на скачок
        row = own_t.reshape(-1).double()
        return (P, row, None) if cells is None else (P, torch.cat((row, cells[0])), cells[1])

    def _recorded(self, sight, z, seen, fine, pair, reader, rargs, saccade: bool = False) -> SimpleNamespace:
        """Шаг поля записан (граф устройства, `house.device`) — на σ источника, живость окна и фокус: входы кадра кладутся в
        буферы записи, запись повторяется, назад едет одна строка чтений. В ту же запись — чтения клеток соседа, который их
        читает (`reader`: путь тела читает стоящее, края и землю из клеток этого шага, `body.witnesses.cells_t`) со своими входами
        (`rargs`) и своим состоянием. Разогрев поля не двигает. Без видеокарты — тот же шаг прямо."""
        from house.device import capture
        torch, dev = torch_device()
        lo, hi = _LADDER[0]
        w = None if saccade else self._window_grid(np.asarray(sight.seen, dtype=bool)[lo:hi].any(axis=1))
        key = ("saccade" if saccade else id(w), reader is not None)
        io = self._rec.get(key)                                   # запись на окно: взгляд в сторону видит иные кольца
        if io is not None:
            return io
        cuda = dev.type == "cuda"
        nr = 0 if rargs is None else len(rargs)
        io = SimpleNamespace(z=z.clone(), seen=seen.clone(), win=w,
                             fz=fine[0].clone(), fseen=fine[1].clone(), flum=fine[2].clone(), fcol=fine[3].clone(),
                             disp=pair[0].clone(), fuse=pair[1].clone(), reader=reader,
                             rargs=torch.zeros(nr, dtype=torch.float64, device=dev),
                             rhost=torch.zeros(nr, dtype=torch.float64, pin_memory=cuda),
                             args=torch.zeros(5, dtype=torch.float64, device=dev),
                             host=torch.zeros(5, dtype=torch.float64, pin_memory=cuda), out=None, graph=None,
                             body=self._saccade_t if saccade else self._step_t)
        self._rec[key] = io
        capture(io, io.body, (self.V, self.loom, self.tex, self.lum, self.col) + (() if reader is None else reader.held))
        return io

    @staticmethod
    def _pair_t(sight, shape) -> tuple:
        """Диспаритет и слияние пары там, где их читали (`Sight.dev`); без пары — nan."""
        torch, dev = torch_device()
        if sight.dev is not None and len(sight.dev) > 2 and sight.dev[2] is not None:
            return sight.dev[2].to(torch.float64), sight.dev[3].to(torch.float64)
        nan = torch.full(shape, float("nan"), dtype=torch.float64, device=dev)
        return nan, nan.clone()

    @staticmethod
    def _sight_t(sight) -> tuple:
        """Прямой взгляд там, где его читали (`Sight.dev`: моды, видит ли клетка); у взгляда, собранного не глазом, — одна
        передача туда."""
        torch, dev = torch_device()
        if sight.dev is not None:
            z, seen = sight.dev[0], sight.dev[1]
        else:
            z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
            seen = torch.as_tensor(np.asarray(sight.seen, dtype=bool), device=dev)
        return z.to(torch.complex64), seen

    def step(self, sight, turn=None, eye=(0.0, 0.0), saccade: bool = False,
             forward=(0.0, 0.0), reader=None, rargs=None) -> dict:
        """Шаг мира, раз на кадр ВЗГЛЯДОМ МИГА (сетчатка там, куда смотрит глаз): прочесть ход мира остатком → перенести →
        сравнить → толкнуть остатком → отдать наверх необъяснённое. Поле шагает там, где живёт (`_recorded`); назад едут
        чтения; им в направлениях (`shift_at`, `unexplained_at`) едут метки осмотра и файлы вещей.

        `turn` — поворот ГОЛОВЫ за кадр, рад (каналы тела ⊕ шея ⊕ кивок; без него — поворот прошлого шага); `eye` — поворот
        ГЛАЗА в голове за кадр, рад (копия команды: встречный поворот, слежение, поправки посадки) — вместе они приор хода мира
        на сетчатке. `saccade` — глаз прыгнул (акт взгляда дальше фовеи): МАГНО МОЛЧИТ — поле берёт взгляд заново, хода мира
        этот шаг не читает и неожиданности не знает (Burr, Morrone & Ross 1994: при саккаде подавлен именно магно-путь;
        перенос на скачок подменил бы фовею грубой периферией). `forward` — куда идёт тело в системе головы, рад (−шея ⊕ кивок):
        фокус расширения хода; None — тела, которое идёт, нет (у источника без отолитов): набегания поле не читает, q = 0.
        Крена у головы нет (шея поворачивает и кивает). `reader` ⊕ `rargs` — сосед, читающий клетки этого шага там же (путь тела,
        `Cone.reader`), и его входы. → {`shift` — поворот
        мира в системе ГОЛОВЫ (свой поворот глаза вычтен); `explained` — доля объяснённого (`nan` — магно молчало); `surprise`;
        `suppressed` — магно молчало; `cells` — чтения соседа (строка, края) или None}. Фокус расширения шага — `_foe`: им путь кладёт клетки в
        пространство тела (`body.path`)."""
        torch, dev = torch_device()
        self._take_sig(sight)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        self._g0 = g
        z, seen = self._sight_t(sight)
        fine = self._fine_t(sight)
        pair = self._pair_t(sight, tuple(z.shape[:2]))
        head = (float(turn[0]), float(turn[1])) if turn is not None else (-self._rot[0], -self._rot[1])
        ex, ey = float(eye[0]), float(eye[1])
        prior = (-(head[0] + ex), -(head[1] + ey))            # свой поворот — сдвиг содержимого с обратным знаком
        going = 0.0 if forward is None else 1.0                # набегает только на тело, которое идёт
        foe = (0.0 - g[0], 0.0 - g[1]) if forward is None else (float(forward[0]) - g[0], float(forward[1]) - g[1])
        # направление хода от фокуса у клеток этого взгляда — им едут метки и файлы (`shift_at`)
        px, py = cell_dirs(self._ecc, self._alpha)
        vx, vy = px - foe[0], py - foe[1]
        n = np.hypot(vx, vy)
        at = n > 1e-12
        one = np.where(at, n, 1.0)
        self._u = (np.where(at, vx / one, np.cos(self._alpha)[None, :]), np.where(at, vy / one, np.sin(self._alpha)[None, :]))
        shape = (self._ecc.size, self._alpha.size)
        cells = shape[0] * shape[1]
        self._foe = foe
        if self.n == 0 or (saccade and (self.V is None or tuple(self.V.shape) != tuple(z.shape))):
            # САККАДА: ПРЕДСКАЗАТЕЛЬНОЕ ПЕРЕНАЗНАЧЕНИЕ (Duhamel, Colby & Goldberg 1992) — копия команды переносит поле на скачок
            #   глаза ⊕ свой ход, и оно ждёт то, что глаз увидит; магно при этом молчит (хода не читает, неожиданности не знает).
            #   Где перенесённое клетку не держит (грубое в тонкое — вес согласия масштабов, из-за края поля), взгляд впитывается
            #   как новое; продолжение при этом нигде не рвётся — шаг не судил ничего.
            if self.V is None or tuple(self.V.shape) != tuple(z.shape):
                self.V, self._rec = torch.zeros_like(z), {}
                self.loom = torch.zeros(tuple(z.shape[:2]), dtype=torch.float64, device=dev)
                self.tex = torch.zeros(self._dev().fine.shape + (int(z.shape[2]),), dtype=torch.float32, device=dev)
                self.lum = torch.zeros(self._dev().fine.shape, dtype=torch.float32, device=dev)
                self.col = torch.zeros(self._dev().fine.shape, dtype=torch.complex64, device=dev)
            t = torch.as_tensor(np.array([prior[0], prior[1], foe[0], foe[1]]), dtype=torch.float64, device=dev)
            geo = self._geo_t(t[2:4])
            if self.n == 0:
                P = torch.zeros_like(z)
            else:
                self.loom.copy_(self._carry(self.loom, t[:2], geo))   # набегание едет со своим содержимым на скачок глаза
                P = self._transport(self.V, t[:2], geo, delta=self._flow_of(self.loom, geo))
            own_t = self._flow_of(self.loom, geo)
            _mu, _ee, A, _ex, _sp = self._residual(z, seen, P)
            cells = None
            if reader is not None:
                # магно молчало: набегания нет, необъяснённого нет — глаза пары читают и на саккаде
                rio = SimpleNamespace(seen=seen, disp=pair[0], fuse=pair[1], fz=fine[0], fseen=fine[1], flum=fine[2], args=t,
                                      rargs=torch.as_tensor(np.asarray(rargs, dtype=float), device=dev))
                row, lines = reader.fn(self, rio, torch.full(tuple(z.shape[:2]), float("nan"), dtype=torch.float64, device=dev),
                                       torch.zeros(tuple(z.shape[:2]), dtype=torch.float64, device=dev), t[:2], geo, own_t)
                cells = (row.cpu().numpy(), lines.cpu().numpy())
            self.V.copy_(A)
            self._surface(fine, t[:2] if self.n else None, t, self.loom)   # плотный слой переназначается на скачок глаза
            self._P0 = P
            self.n += 1
            self._rot, self._rot_g = (prior[0] + ex, prior[1] + ey), prior
            self._d0, mu = own_t.cpu().numpy(), np.zeros(shape)    # ничего не судилось: метки и файлы не тают остатком,
            self._e0 = mu                                          #   и продолжение нигде не порвалось
            self._mu0 = mu
            self.slip = np.zeros(2)                                # шаг саккады не судил: держимое не сдвигалось
            return {"shift": self._rot, "explained": float("nan"), "surprise": 0.0,
                    "suppressed": True, "cells": cells}
        io = self._recorded(sight, z, seen, fine, pair, reader, rargs, saccade=bool(saccade))
        io.z.copy_(z)
        io.seen.copy_(seen)
        io.fz.copy_(fine[0])
        io.fseen.copy_(fine[1])
        io.flum.copy_(fine[2])
        io.fcol.copy_(fine[3])
        io.disp.copy_(pair[0])
        io.fuse.copy_(pair[1])
        io.host.numpy()[:] = (prior[0], prior[1], foe[0], foe[1], going)
        io.args.copy_(io.host, non_blocking=True)
        if reader is not None:
            io.rhost.numpy()[:] = rargs
            io.rargs.copy_(io.rhost, non_blocking=True)
        from house.device import replay
        P, out, lines = replay(io)
        got = out.cpu().numpy()                                  # одна передача назад — чтения шага (⊕ строка соседа)
        if saccade:
            # САККАДА (записью): магно молчало — хода этот шаг не читал, ничего не судилось: метки и файлы не тают остатком
            self._P0 = P
            self.n += 1
            self._rot, self._rot_g = (prior[0] + ex, prior[1] + ey), prior
            self._d0, mu = got[:cells].reshape(shape), np.zeros(shape)
            self._e0 = self._mu0 = mu
            self.slip = np.zeros(2)
            return {"shift": self._rot, "explained": float("nan"), "surprise": 0.0, "suppressed": True,
                    "cells": None if lines is None else (got[cells:], lines.cpu().numpy())}
        base = 4 + 3 * cells + 2
        cells_out = None if lines is None else (got[base:], lines.cpu().numpy())
        got = got[:base]
        rot = (float(got[0]) + ex, float(got[1]) + ey)           # поворот мира в системе головы: свой поворот глаза вычтен
        self._P0 = P
        self.n += 1
        self._rot, self._rot_g, self._d0 = rot, (float(got[0]), float(got[1])), got[4:4 + cells].reshape(shape)
        mu = got[4 + cells:4 + 2 * cells].reshape(shape)
        self._mu0 = mu
        self._e0 = got[4 + 2 * cells:4 + 3 * cells].reshape(shape)
        self.slip = got[4 + 3 * cells:]
        return {"shift": rot, "explained": float(got[2]), "surprise": float(got[3]),
                "suppressed": False, "cells": cells_out}

    # ── чтения поля в направлениях — им едут метки осмотра взгляда и файлы вещей ────────────────────
    def residual(self) -> np.ndarray:
        """(RINGS, SPOKES) — остаток последнего шага мира энергией клетки (чего поле здесь не объяснило): где продолжение порвалось
        (`vision.colliculus.saccade_field`); шаг саккады не судил — нули."""
        return self._e0

    def _cells(self, dirs) -> tuple:
        """Клетки головы, держащие направления `dirs` (k × 2, рад) → (кольца, спицы)."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        ex, ey = a[:, 0] - self._g0[0], a[:, 1] - self._g0[1]
        ring = np.clip(np.searchsorted(self._edge, np.hypot(ex, ey), side="right") - 1, 0, self._ecc.size - 1)
        spoke = np.abs((((np.arctan2(ey, ex) % TWO_PI)[:, None] - self._alpha[None, :] + np.pi) % TWO_PI)
                       - np.pi).argmin(axis=1)
        return ring, spoke

    def _turned(self, a) -> np.ndarray:
        """Поворот мира последнего шага в системе головы в направлениях `a` (k × 2, рад) — ход точки мира без её хода
        вперёд."""
        out = np.zeros_like(a)
        out[:, 0] += self._rot[0]
        out[:, 1] += self._rot[1]
        return out

    def held_shift(self, d0) -> np.ndarray:
        """Ход держимой точки за шаг (система головы, рад): поворот мира в её направлении, как у всякой точки мира, ⊕ куда
        сдвинулся кусок, на котором стоит фовея (`slip`, стабилизатор) — свой ход вещи и её набегание под взглядом прочитаны, а
        не предположены набеганием клетки (мерено 10-01: набегание клетки у фовеи, q до −0.93, уносило держимую точку дальше 5° в
        59 из 407 держимых кадров detour0929_own и в 155 из 657 tjunc0929_own; со стабилизатором — ни разу)."""
        return self._turned(np.asarray(d0, dtype=float).reshape(1, 2))[0] + self.slip

    def shift_at(self, dirs) -> np.ndarray:
        """Ход мира последнего шага в направлениях `dirs` (k × 2, рад, система головы) → (k × 2): поворот мира в системе головы
        ⊕ ход вперёд клетки взгляда, что держит направление. Им едут метки осмотра и файлы вещей (`memory/visual`)."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        out = self._turned(a)
        if self._d0 is not None and a.shape[0]:
            ring, spoke = self._cells(a)
            d = self._d0[ring, spoke]
            out[:, 0] += d * self._u[0][ring, spoke]                 # ход вперёд — вдоль луча от фокуса расширения
            out[:, 1] += d * self._u[1][ring, spoke]
        return out

    def moved(self, sight) -> "tuple | None":
        """ЧТО СДВИНУЛОСЬ САМО — ход содержимого клетки, которого поле не ждало: биение вида против предсказания поля своим
        движением (`_P0`) по ориентациям клетки, тем же взвешенным МНК, что ход мира (`flow`), но у каждой клетки порознь; вес —
        необъяснённое клетки в её биении (что поле объяснило, своим ходом не двигалось). Шаг саккады хода не судил. → (dx, dy,
        вес, x, y) — (RINGS, SPOKES) каждое, ход в рад за шаг, место — направление клетки в системе головы; None — шага нет."""
        torch, _dev = torch_device()
        if self._P0 is None or self._mu0 is None or sight.dev is None:
            return None
        c = self._dev()
        b = sight.dev[0].to(torch.complex128) * torch.conj(self._P0.to(torch.complex128))
        amp, ph = torch.abs(b), torch.angle(b)
        k = c.k64[:, None, None]
        a1, a2 = k * c.cos_th64, -k * c.sin_th64
        s11, s12, s22 = (amp * a1 * a1).sum(-1), (amp * a1 * a2).sum(-1), (amp * a2 * a2).sum(-1)
        t1, t2 = (amp * a1 * ph).sum(-1), (amp * a2 * ph).sum(-1)
        det = s11 * s22 - s12 * s12
        ok = det.abs() > 1e-12
        det = torch.where(ok, det, torch.ones_like(det))
        dx = torch.where(ok, (t1 * s22 - t2 * s12) / det, torch.zeros_like(det)).cpu().numpy()
        dy = torch.where(ok, (t2 * s11 - t1 * s12) / det, torch.zeros_like(det)).cpu().numpy()
        w = np.asarray(self._mu0, dtype=float) * amp.sum(-1).cpu().numpy() * np.asarray(sight.seen, dtype=float)
        cx, cy = cell_dirs(self._ecc, self._alpha, self._g0)
        return dx, dy, w, cx, cy

    def unexplained_at(self, dirs) -> np.ndarray:
        """Доля необъяснённого последнего шага мира в направлениях `dirs` (k × 2, рад) — у клетки, что держит
        направление (так тают метки осмотра и файлы вещей). До первого шага — единица."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        if self._mu0 is None or a.shape[0] == 0:
            return np.ones(a.shape[0])
        ring, spoke = self._cells(a)
        return np.asarray(self._mu0, dtype=float)[ring, spoke]
