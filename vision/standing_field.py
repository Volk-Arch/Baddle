"""Внутренний глаз: стоячее поле на взгляде мига (MT/MST ретинотопны) — память о мире, которой у `Sight` нет. Магно: ход мира
(поворот ⊕ ход от фокуса расширения) — остаток против предсказания; толкает остаток, наверх — необъяснённое; на своём скачке
магно гасит копия скачка (Burr, Morrone & Ross 1994), поле переназначается копией поворота (Duhamel, Colby & Goldberg 1992) —
закон шага один. Парво ходом не держится (фаза заворачивается за кадр) — плотный
слой того, в чём фаз нет: фактура, светлота, цвет в меру чистоты колбочек (цветна лишь фовеа — Otten и др. 2017). Набегание —
доля пути до содержимого за шаг (Lee 1976), без дальности; едущее с телом — 0. Всякое чтение — ландшафт своей степени свободы
против предсказания, осевший к вершине. СВОЙ ХОД — перенос глаза, при котором мир пары стоит: мелкие клетки пары против
прошлого взгляда (`_travel_t`; фаза держится один шаг — прошлым взглядом, не слоем). Потребительского и имени поле не держит.
`docs/eye.md` §5."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI, cancellation_gain
from memory.core import TAU_S
from vision.eye import _BAND_EDGES, ORIENTS, beat_table, cell_of, default_eye

#: Дальние кольца читают общий поворот, центральная полоса — ход цели относительно него.
_LADDER = (_BAND_EDGES[2:4], _BAND_EDGES[1:3])
_CENTRE = _BAND_EDGES[:2]
#: узлов популяции ходов на полуось (густо у нуля); вершина — парабола через пик и соседей; выбрано по оседанию вершины
_LAND_N = 24
#: свой ход: узлов остатка диспаритета на ±σ мелкой клетки (бинокулярная клетка — `_disparity_t`); полуокно сдвигов вокруг
#:   набегания родителя, шагов σ/2 (остаток читает мелкая клетка, крупный ход везёт родитель — Menz & Freeman 2003)
_U_N = 13
_SHIFT_K = 8
#: степеней свободы на мелкую клетку: две квадратуры × ориентации на перекрытие огибающих π (σ = ½√(ширина × хорда))
_DOF = 2.0 * ORIENTS / np.pi
#: узлы хода s, баз глаз за шаг: s₀·sh(t), шаг t — гладко в нуле и редко вдали; в обе стороны от фокуса (глаз не знает
#:   наперёд, вперёд ли идёт тело), до 64 баз за шаг — 7.7 м пары CARLA
_S_GRID = 0.005 * np.sinh(np.arange(np.ceil(np.arcsinh(-64.0 / 0.005) / 0.06), np.floor(np.arcsinh(64.0 / 0.005) / 0.06) + 1)
                          * 0.06)


def turned(xp, tx, ty, a, b, pitch=None) -> tuple:
    """Перенос луча (tg tx, tg ty, 1) между позами головы. a, b — поворот сцены (против движения головы),
    pitch — наклон исходной камеры вверх. Ось рыскания вертикальна при любом наклоне: возвращаем луч в
    горизонтальную систему, поворачиваем вокруг вертикали, переводим в конечную камеру с наклоном pitch − b.
    Обратный ход той же функцией с −a, −b и конечным наклоном. xp — numpy или torch."""
    X, Y = xp.tan(tx), xp.tan(ty)
    Z = 1.
    if pitch is not None:
        cp, sp = xp.cos(pitch), xp.sin(pitch)
        Y, Z = Y * cp + sp, cp - Y * sp
        b = b - pitch
    ca, sa, cb, sb = xp.cos(a), xp.sin(a), xp.cos(b), xp.sin(b)
    x1, z1 = X * ca + Z * sa, Z * ca - X * sa
    y2, z2 = Y * cb + z1 * sb, z1 * cb - Y * sb
    return xp.arctan2(x1, z2), xp.arctan2(y2, z2)


def away(xp, x, y, foe, ca, sa) -> tuple:
    """ОТ ФОКУСА РАСШИРЕНИЯ (Gibson 1950): в точке (`x`, `y`) — единичное направление от фокуса `foe` и угловая даль ψ до
    него, рад; в самом фокусе — по спице (`ca`, `sa`). `xp` — numpy или torch. → (ux, uy, ψ)."""
    vx, vy = x - foe[0], y - foe[1]
    psi = xp.hypot(vx, vy)
    at = psi > 1e-12
    one = xp.where(at, psi, xp.ones_like(psi))
    return xp.where(at, vx / one, ca), xp.where(at, vy / one, sa), psi


def _carried(tx, ty, d, eye, pitch) -> tuple:
    """Сдвиг клетки карты взгляда к источнику её содержимого при сдвиге содержимого `d` (рад, карта взгляда) и своём
    повороте глаза `eye` за шаг: клетка лежит в карте головы в (`tx`, `ty`); глаз двигает карту, голова — сферу (`turned`).
    Первым порядком −d. → (ox, oy), рад."""
    torch, _dev = torch_device()
    qx, qy = turned(torch, tx, ty, -d[0] - eye[0], -d[1] - eye[1], pitch)
    return qx - tx + eye[0], qy - ty + eye[1]


def _trapezoid(s):
    """Веса трапеций узлов `s` (по возрастанию): полусумма соседних шагов, у краёв — полшага."""
    torch, _dev = torch_device()
    w = torch.zeros_like(s)
    w[1:-1] = 0.5 * (s[2:] - s[:-2])
    w[0], w[-1] = 0.5 * (s[1] - s[0]), 0.5 * (s[-1] - s[-2])
    return w


class InnerEye:
    """Стоячее поле в системе головы: моды крупных клеток ⊕ набегание (`loom`) ⊕ плотный слой мелких; шаг — одна запись на кадр,
    наружу — лишь чтения."""

    __slots__ = ("eye", "V", "_ecc", "_alpha", "_width", "_theta", "_sig", "_fsig", "_c", "_rec", "_graph_pool",
                 "_mu0", "_e0", "_g0", "_rot", "_pitch", "_d0", "_foe", "_area", "_P0", "loom", "tex",
                 "lum", "col", "color_rest", "alive", "zl0", "seen0", "slip", "magno", "travel", "look_out", "unabsorbed")

    def __init__(self):
        self.eye = default_eye()
        self.V = None  # предсказание (на устройстве)
        self.loom = None  # доля пути до содержимого за шаг; 0 — не набегает
        self.tex = None  # слой: энергия по ориентациям
        self.lum = None  # слой: светлота, уровни серого
        self.col = None  # слой: цвет, единицы камеры
        self.color_rest = None
        self.alive = None  # ретинотопный след самодвижущихся агентов (едет с миром, тает с TAU_S)
        self.zl0 = None  # прошлый взгляд мелких клеток левого глаза: моды, нормированные порознь (сравнение — свой ход)
        self.seen0 = None
        self._fsig = None  # σ мелкой клетки, рад
        self.travel = (float("nan"), float("nan"))  # свой ход за шаг, баз глаз: (среднее, дисперсия); nan — не читан
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye.alpha, dtype=float)
        edge = np.asarray(self.eye.edge, dtype=float)  # края колец, рад
        self._width = np.diff(edge)
        self._area = self.eye.area()  # телесный угол клетки
        self._theta = np.asarray(self.eye.theta, dtype=float)
        self._sig = None  # σ клетки, рад
        self._c = None
        self._rec = {}  # записи шага по окну
        self._graph_pool = None  # общий пул CUDA-графов для всех окон взгляда (ограниченная VRAM)
        self._mu0 = None  # необъяснённое последнего шага
        self._e0 = None  # остаток последнего шага, энергией
        self._g0 = (0.0, 0.0)  # взгляд шага, рад, система головы
        self._rot = (0.0, 0.0)  # поворот мира, система головы — приор следующего
        self._pitch = 0.0       # наклон камеры в конце шага
        self._d0 = None  # ход вперёд клеток шага
        self._foe = (0.0, 0.0)  # фокус расширения, рад, система взгляда
        self._P0 = None  # что поле ждало
        self.slip = np.zeros(2)  # сдвиг под фовеей, рад; 0 — не судил
        self.magno = 0.0  # усиление магно последнего шага, 0…1: доля, в которой читались ход и вспышки
        self.unabsorbed = 1.0  # невпитанная холстом доля вида под фовеей последнего шага (не шагало — всё)
        self.look_out = None            # взгляд мига, прочитанный в записи мига: строку снимает глаз (`Eye.sight_of`)

    def _take_sig(self, geo) -> None:
        """σ колец источника `geo`, рад, раз на источник — каким глаз читает его камеру (`Eye._map_sig`: факт источника ×
        сетчатки, известный до первого взгляда): несущая клетки — `π/σ` её габора, не ширина кольца. Смена источника
        пересобирает геометрию и записи."""
        if self._c is not None and self._c.key == geo.key:
            return
        from vision.eye import parvo_eye
        self._sig = self.eye._map_sig(geo).host
        self._fsig = parvo_eye()._map_sig(geo).host
        self._c, self._rec = None, {}
        self._dev().key = geo.key

    def _dev(self) -> SimpleNamespace:
        """Геометрия поля на устройстве, раз на σ: float32 — сбору, float64 — чтениям."""
        if self._c is not None:
            return self._c
        torch, dev = torch_device()
        from vision.eye import parent_cells, parvo_eye

        def t(a, dt):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        f32, f64 = torch.float32, torch.float64
        k = np.pi / np.maximum(self._sig, 1e-9)                # несущая π/σ, рад⁻¹
        # мелкая сетка; родитель — крупная клетка её кольца и спицы (± полшага): набегание мелкой — набегание родителя
        fe = np.asarray(parvo_eye().ecc_of(), dtype=float)
        fa = np.asarray(parvo_eye().alpha, dtype=float)
        fw = np.diff(np.asarray(parvo_eye().edge, dtype=float))
        # фовея стабилизатора: спицы шагом ширины кольца (изотропно)
        hr, hs = [], []
        for r in np.flatnonzero(fe <= float(self.eye.thf)):
            spk = np.arange(0, fa.size, max(1, int(np.floor(fw[r] / (fe[r] * TWO_PI / fa.size)))))
            hr.append(np.full(spk.size, r))
            hs.append(spk)
        hr, hs = np.concatenate(hr), np.concatenate(hs)
        parent = parent_cells(self.eye, parvo_eye())
        fine = SimpleNamespace(ecc32=t(fe, f32), cos_al32=t(np.cos(fa), f32), sin_al32=t(np.sin(fa), f32),
                               rim=parvo_eye().ext,
                               cos_al64=t(np.cos(fa)[None, :], f64), sin_al64=t(np.sin(fa)[None, :], f64),
                               px64=t(fe[:, None] * np.cos(fa)[None, :], f64), py64=t(fe[:, None] * np.sin(fa)[None, :], f64),
                               width32=t(fw, f32), width64=t(fw, f64), parent=t(parent, torch.long),
                               sig64=t(self._fsig, f64), k32=t(np.pi / np.maximum(self._fsig, 1e-9), f32),
                               edge64=t(np.asarray(parvo_eye().edge, dtype=float), f64),
                               # чистота цвета 1/√n = E₂/(E₂ + e), колбочек n ∝ (1 + e/E₂)² (Lennie, Haake & Williams 1991)
                               purity32=t(self.eye.thf / (self.eye.thf + fe), f32),
                               hold_r=t(hr, torch.long), hold_s=t(hs, torch.long), hold_w64=t(fw[hr], f64),
                               hold=SimpleNamespace(px64=t(fe[hr] * np.cos(fa[hs]), f64), py64=t(fe[hr] * np.sin(fa[hs]), f64),
                                                    cos_al64=t(np.cos(fa[hs]), f64), sin_al64=t(np.sin(fa[hs]), f64)),
                               shape=(fe.size, fa.size))
        uu, beat = beat_table(_U_N)
        fine.beat_t = torch.as_tensor(beat, dtype=torch.complex64, device=dev)
        fine.u64 = t(uu, f64)
        fine.s_grid32 = t(_S_GRID, f32)
        q = np.linspace(0.0, 1.0, _LAND_N + 1) ** 2
        self._c = SimpleNamespace(
            ecc32=t(self._ecc, f32), rim=self.eye.ext,  # край — внешний край внешнего кольца
            cos_al32=t(np.cos(self._alpha), f32), sin_al32=t(np.sin(self._alpha), f32),
            cos_al64=t(np.cos(self._alpha)[None, :], f64), sin_al64=t(np.sin(self._alpha)[None, :], f64),
            px64=t(self._ecc[:, None] * np.cos(self._alpha)[None, :], f64),
            py64=t(self._ecc[:, None] * np.sin(self._alpha)[None, :], f64),
            width32=t(self._width, f32), width64=t(self._width, f64),
            cos_th32=t(np.cos(self._theta), f32), sin_th32=t(np.sin(self._theta), f32),
            cos_th64=t(np.cos(self._theta), f64), sin_th64=t(np.sin(self._theta), f64),
            k32=t(k, f32), k64=t(k, f64), area64=t(self._area, f64),
            pop=t(np.concatenate((-q[:0:-1], q)), f64), win={}, key=None, fine=fine)
        return self._c

    @staticmethod
    def _geo_cells(c, io) -> SimpleNamespace:
        """Геометрия шага `io` на сетке `c`: ход течёт от фокуса расширения (`io.args[2:4]`, система взгляда; Gibson
        1950); клетка лежит в карте головы у взгляда (`io.inp[:2]`), свой поворот глаза за шаг — `io.args[6:8]` → px,
        py, ux, uy, psi, fx, fy, tx, ty, eye."""
        torch, _dev = torch_device()
        px, py = c.px64, c.py64
        foe = io.args[2:4]
        ux, uy, psi = away(torch, px, py, foe, c.cos_al64.expand_as(px), c.sin_al64.expand_as(py))
        return SimpleNamespace(px=px, py=py, ux=ux, uy=uy, psi=psi, fx=foe[0], fy=foe[1], tx=io.inp[0] + px,
                               ty=io.inp[1] + py, eye=io.args[6:8], pitch=io.args[9])

    def _flow_of(self, q, geo):
        """Ход клетки от фокуса при набегании `q` (до шага содержимое было на луче ближе к фокусу): `ψ − atan2(sin ψ, cos ψ + q)`,
        рад."""
        torch, _dev = torch_device()
        return geo.psi - torch.atan2(torch.sin(geo.psi), torch.cos(geo.psi) + q)

    def _carry(self, F, d, geo):
        """`F` (число на клетку), перенесённое на сдвиг `d` — средним соседей источника (несущей у числа нет)."""
        c = self._dev()
        ring, spoke, w, _dx, _dy = self._nb(*self._source(geo, d, None), c.width64[:, None], c)
        return self._plain(F, ring, spoke, w)

    @staticmethod
    def _plain(F, ring, spoke, w):
        """`F` по карте сбора средним соседей (не энергия — с перекрытием не слабеет); нет источника — 0."""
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
    def _absorb(P, R, seen):
        """ОДИН ЗАКОН ВПИТЫВАНИЯ всякого чтения: остаток E = R − P толкает долей μ = Σ|E|/Σ|R| (не к сумме обоих — та занижает
        новизну; своё — 0, чужое зажато в 1, пустое — 1) там, где клетку видели (`seen`); прежнее держится (иконическая
        память, её стирает неожиданность) → (впитанное A = P + μE, μ, Σ|E|, Σ|R|)."""
        torch, _dev = torch_device()
        E = R - P
        rn, en = R.abs().sum(dim=-1), E.abs().sum(dim=-1)
        mu = torch.where(rn > 1e-9, torch.clamp(en / torch.clamp(rn, min=1e-12), 0.0, 1.0), torch.ones_like(rn))
        return torch.where(seen[..., None], P + mu[..., None] * E, P), mu, en, rn

    @staticmethod
    def _unabsorbed(e, pt, seen):
        """На видимых клетках сравниваем фактуру |z|² с перенесённой фактурой холста."""
        torch, _ = torch_device()
        x, p = e * seen[..., None], pt * seen[..., None]
        gain = cancellation_gain((x * p).sum(), p.square().sum())
        tot = x.square().sum()
        left = torch.where(tot > 1e-30, (x - gain * p).square().sum() / tot.clamp_min(1e-30), torch.ones_like(tot))
        return left.clamp(0.0, 1.0)

    def _surface(self, fine, d, geo, delta, share):
        """ХОЛСТ — плотный слой: перенос сдвигом `d` ⊕ уходом родителя от фокуса `delta` по мелкой сетке шага `geo`;
        фактура впитывает вид ВО ВРЕМЕНИ — долю `share` (1 − e^(−Δt/τ) прожитого, в мере магно: свой скачок не впитывается —
        саккадическое подавление). Светлота и цвет — в меру чистоты колбочек, периферия держит увиденное фовеей.
        Возвращает долю квадрата нормы фактуры, оставшуюся после встречного отклика холста до записи."""
        torch, _dev = torch_device()
        fz, fseen, flum, fcol = fine
        c = self._dev().fine
        rings, spokes, w, _dx, _dy = self._nb(*self._source(geo, d, delta), c.width64[:, None], c)
        pt = self._plain(self.tex, rings, spokes, w)
        pl, pc = self._plain(self.lum, rings, spokes, w), self._plain(self.col, rings, spokes, w)
        seen = fseen.to(torch.float32)
        e = fz.real * fz.real + fz.imag * fz.imag
        left = self._unabsorbed(e, pt, seen)
        self.tex.copy_(pt + (seen * share.float())[..., None] * (e - pt))
        pur = self._dev().fine.purity32[:, None]
        cl = seen * pur
        self.lum.copy_(pl + cl * (flum - pl))
        # цвет не читан — nan, не 0: серое — тоже прочтение и стирает цвет
        cs = cl * torch.isfinite(fcol.real).to(torch.float32)
        # Оппонентные фазы сравниваются с перенесённым цветом до записи.
        # Канал работает и при подавлении движения копией скачка глаза.
        gain = cancellation_gain((fcol * pc.conj()).real, pc.abs().square())
        self.color_rest.copy_(torch.where(cs > 0., (fcol - gain * pc).abs(), 0.))
        self.col.copy_(torch.where(cs > 0.0, pc + cs * (fcol - pc), pc))
        return left

    def _slip_t(self, flum, fseen, d, io):
        """Стабилизатор: сдвиг куска мира под фовеей — доля объяснённого контраста против поля, перенесённого поворотом `d` без
        набегания, по кандидатам (центры клеток фовеи, 0 первым); положение, не фаза (Rashbass 1961; Lisberger 2010) → (2,) рад,
        плоскость взгляда."""
        torch, _dev = torch_device()
        c = self._dev().fine
        geo = self._geo_cells(c.hold, io)
        cx = torch.cat((geo.px.new_zeros(1), c.hold.px64))
        cy = torch.cat((geo.py.new_zeros(1), c.hold.py64))
        ox, oy = _carried(geo.tx, geo.ty, d, geo.eye, geo.pitch)
        rings, spokes, w, _dx, _dy = self._nb((geo.px + ox)[None, :] - cx[:, None], (geo.py + oy)[None, :] - cy[:, None],
                                              c.hold_w64[None, :].expand(cx.numel(), -1), c)
        was = self._plain(self.lum, rings, spokes, w)
        ok = (w.sum(dim=2) > 0.0) & fseen[c.hold_r, c.hold_s][None, :]
        # Сдвиг измерим по пространственному контрасту. Равномерное освещение и радиальный профиль
        # чувствительности самого холста направления не задают. Нулевая общая мощность оставляет нулевой ход.
        n = ok.sum(dim=1, keepdim=True).clamp_min(1)
        def contrast(values):
            mean = (values * ok).sum(dim=1, keepdim=True) / n
            return (values - mean) * ok
        x, p = contrast(flum[c.hold_r, c.hold_s][None, :]), contrast(was)
        dot, power = (x * p).sum(dim=1), p.square().sum(dim=1)
        gain = cancellation_gain(dot, power)
        explained = gain * (2 * dot - gain * power) / x.square().sum(dim=1).clamp_min(1e-30)
        b = torch.argmax(explained).reshape(1)  # тензор, не скаляр — иначе рвётся запись
        return torch.cat((cx[b], cy[b]))

    def _travel_t(self, io, rot, gf, delta, g):
        """СВОЙ ХОД — перенос глаза, при котором мир пары стоит (Longuet-Higgins & Prazdny 1980: перенос растёт с близостью,
        поворот — нет; масштаб — база глаз: Richards 1985): мелкая клетка, видимая обоими глазами сейчас и левым прошлым
        взглядом, свидетельствует о ходе s (баз глаз за шаг) своим биением — ландшафт остатка диспаритета у сдвига, что дала
        крупная пара (`Eye._read_form`), λ(u) = −(m/2)·ln(1 − B(u)) — и согласием с прошлым взглядом, перенесённым поворотом
        поля `rot` и уходом от фокуса, какой дал бы ход s при её близости n(u): τ(s) = −(m/2)·ln(1 − a); голос клетки —
        маргинал по близости (logsumexp), поле — сумма голосов весом энергии × слияния (бинокулярные клетки движения —
        Anzai, Ohzawa & Freeman 2001); клетка, что движется сама, голоса за ход не даёт — разбор потока (смесь «стоит в мире ⊕
        движется сама» на клетку). Голосуют клетки через одну по кольцу и спице: огибающие соседей перекрываются, через
        клетку голоса почти независимы; сдвиги — окном вокруг набегания родителя `q` (большой ход везёт родитель, остаток —
        мелкая); магно `g` гасит на своём скачке. Ход интегрируется на сетке s и уточняется у вершины (численно, не выбор).
        Дисперсия — разброс хода, прочитанного восемью смежными секторами сетчатки (блочный джекнайф — Künsch 1989: соседи
        скоррелированы, и ширина общего правдоподобия — не точность; перемежённые группы делят одни вещи, сектор — свой кусок
        мира). → (среднее, дисперсия) s под плоским приором; читать нечего — nan."""
        torch, _dev = torch_device()
        c = self._dev()
        fc = c.fine
        ev = (slice(None, None, 2), slice(None, None, 2))
        zall = io.fzl.to(torch.complex64)
        zl, zr = zall[ev], io.fzr.to(torch.complex64)[ev]
        both = (io.flseen & io.frseen & self.seen0)[ev]
        b = zl * torch.conj(zr)
        amp = b.abs().sum(dim=-1)
        Bu = (b @ fc.beat_t).real / torch.clamp(amp, min=1e-12)[..., None]
        lam = -0.5 * _DOF * torch.log(torch.clamp(1.0 - Bu, min=1e-6))
        lam = lam - torch.logsumexp(lam, dim=-1, keepdim=True)
        fuse = torch.clamp(Bu, min=0.0).mean(dim=-1)
        w = (zl.real * zl.real + zl.imag * zl.imag).sum(dim=-1) * fuse * both
        # близость клетки, B/Z тангенсом: азимут левой клетки в голове ⊕ сдвиг глаз ⊕ остаток u·σ
        sig = fc.sig64[ev[0]]
        axl = io.inp[0] + 0.5 * io.inp[2] + fc.px64[ev]
        ayl = io.inp[1] + fc.py64[ev]
        tl = torch.tan(axl)
        n = (tl[..., None] - torch.tan(axl[..., None] - io.fshift.double()[ev][..., None] - sig[:, None, None] * fc.u64)).float()
        kap = (1.0 / torch.sqrt(1.0 + tl * tl + torch.tan(ayl) ** 2)).float()   # Z/R — глубина против дальности луча
        px, py, ux, uy, psi = gf.px[ev], gf.py[ev], gf.ux[ev], gf.uy[ev], gf.psi[ev]
        ox, oy = _carried(axl, ayl, rot, gf.eye, gf.pitch)                     # левый глаз, его прошлый взгляд
        step = 0.5 * sig[:, None]
        dpar = delta[ev]                                                        # уход родителя от фокуса (`_flow_of`)
        zn = torch.sqrt((zl.real * zl.real + zl.imag * zl.imag).sum(dim=-1))
        th = torch.arange(zl.shape[-1], device=zl.device, dtype=torch.float32) * float(np.pi / zl.shape[-1])
        cth, sth = torch.cos(th), torch.sin(th)
        wid = fc.width64[ev[0]][:, None, None]
        # все сдвиги окна одним сбором: (кольца, спицы, 2K+1)
        d = dpar[..., None] + torch.arange(-_SHIFT_K, _SHIFT_K + 1, device=zl.device, dtype=dpar.dtype) * step[..., None]
        rings, spokes, ww, dx, dy = self._nb(px[..., None] + ox[..., None] - d * ux[..., None],
                                             py[..., None] + oy[..., None] - d * uy[..., None], wid, fc)
        ww = ww * self.seen0[rings, spokes].to(ww.dtype)
        ph = fc.k32[rings][..., None] * (dy[..., None] * sth - dx[..., None] * cth)
        Pk = (self.zl0[rings, spokes] * torch.polar(ww[..., None], ph)).sum(dim=-2)
        pn = torch.sqrt((Pk.real * Pk.real + Pk.imag * Pk.imag).sum(dim=-1))
        a = (zl[..., None, :] * torch.conj(Pk)).sum(dim=-1).real / torch.clamp(zn[..., None] * pn, min=1e-12)
        Af = torch.where((ww.sum(dim=-1) > 0.0) & (zn[..., None] * pn > 1e-12), a,
                         torch.zeros_like(a)).reshape(-1, 2 * _SHIFT_K + 1)     # (элементы, 2K+1)
        tot = w.sum()
        neff = tot * tot / torch.clamp((w * w).sum(), min=1e-30)
        om = (w * neff / torch.clamp(tot, min=1e-30)).reshape(-1)
        nk = (n * kap[..., None]).reshape(-1, n.shape[-1])
        lamf = lam.reshape(-1, lam.shape[-1])
        psf, dpf = psi.reshape(-1, 1).float(), dpar.reshape(-1, 1).float()
        stf = step.expand_as(dpar).reshape(-1, 1).float()

        ss = torch.arange(zl.shape[1], device=zl.device)[None, :].expand(zl.shape[:2])
        groups = torch.nn.functional.one_hot(((ss * 8) // zl.shape[1]).reshape(-1), 8).float()   # (элементы, 8 секторов)

        def votes(sg):
            """Голоса клеток за ход `sg` (узлы, баз глаз за шаг) → (узлы, элементы), лог-правдоподобие «клетка стоит в мире»."""
            qq = sg[:, None, None] * nk[None]                                    # (s, элементы, u)
            dd = psf[None] - torch.atan2(torch.sin(psf)[None], torch.cos(psf)[None] + qq)
            kk = (dd - dpf[None]) / stf[None] + _SHIFT_K
            inside = (kk >= 0.0) & (kk <= 2.0 * _SHIFT_K)
            kk = torch.clamp(kk, 0.0, 2.0 * _SHIFT_K - 1e-4)
            lo = kk.floor().long()
            fr = kk - lo
            Ae = Af[None].expand(sg.numel(), -1, -1)
            a = Ae.gather(2, lo) * (1.0 - fr) + Ae.gather(2, lo + 1) * fr
            tau = torch.where(inside, -0.5 * _DOF * torch.log(torch.clamp(1.0 - a, min=1e-6)), torch.zeros_like(a))
            return torch.logsumexp(lamf[None] + tau, dim=-1)
        # РАЗБОР ПОТОКА (Rushton & Warren 2005): клетка либо стоит в мире (голос за ход s), либо движется сама — её
        #   правдоподобие, усреднённое по всем ходам; поровну — незнание: ни одна клетка не накладывает вето на ход поля
        coarse = fc.s_grid32[::4]
        pc = votes(coarse)
        wc = _trapezoid(coarse)
        moves = torch.logsumexp(pc + torch.log(wc)[:, None], dim=0) - torch.log(wc.sum())   # (элементы,)

        def field_l(per):
            """Голоса клеток → голос поля (всё поле ⊕ 8 групп): смесь «стоит ⊕ движется сама» весом клетки."""
            mix = (torch.logaddexp(per, moves[None]) - float(np.log(2.0))) * om[None]
            return torch.cat((mix.sum(dim=-1, keepdim=True), mix @ groups), dim=-1)
        Lc = field_l(pc)
        top = torch.argmax(Lc[:, 0]) * 4
        idx = torch.clamp(top + torch.arange(-8, 9, device=top.device), 0, fc.s_grid32.numel() - 1)
        Lf = field_l(votes(fc.s_grid32[idx]))
        sg, order = torch.sort(torch.cat((coarse, fc.s_grid32[idx])).double())
        L = g * torch.cat((Lc, Lf)).double()[order]                             # (узлы, 1 + 8)
        sw = _trapezoid(sg)
        p = torch.exp(L - L.max(dim=0, keepdim=True).values) * sw[:, None]
        p = p / torch.clamp(p.sum(dim=0, keepdim=True), min=1e-300)
        means = (p * sg[:, None]).sum(dim=0)
        m = means[0]
        mg = means[1:]
        var = torch.maximum(((mg - mg.mean()) ** 2).sum() / (8.0 * 7.0), (p[:, 0] * (sg - m) ** 2).sum())
        some = (tot > 0.0) & (g > 0.0)
        nan = torch.full_like(m, float("nan"))
        self.zl0.copy_(zall)
        self.seen0.copy_(io.flseen)
        return torch.stack((torch.where(some, m, nan), torch.where(some, var, nan)))

    def grouping(self):
        """ВЕЩЬ ПОД ВЗГЛЯДОМ — ГРУППИРОВКА ВОЛНОЙ ОТ ФОВЕИ (метка растекается по связной поверхности — Roelfsema 2006; Jolicoeur,
        Ullman & Mackay 1986): по каждой спице мелкого слоя (√tex ⊕ цвет) волна идёт от фовеи наружу и проходит меж соседними
        кольцами долей 1 − край; край — скачок признаков, делённый на их сумму, сверх обычного скачков поля в мере ширины его
        бара (`out_of_ordinary`: граница сред, не краска; обычный скачок фактуры волну не гасит); фовея — целиком. Маска —
        Π(1 − край) от фовеи, мягкая: ни первого края, ни медианы спиц (⊗ сходство каждой клетки с фовеей, 10-08: вещь выходила
        в фовею). → маска (кольца × спицы) на устройстве: фовея входит целиком."""
        from house.laws import OUT_OF_ORDINARY
        torch, _dev = torch_device()
        f = self._dev().fine
        feat = torch.cat([torch.sqrt(torch.clamp(self.tex, min=0.0)), self.col.real[..., None], self.col.imag[..., None]],
                         dim=-1)
        nrm = torch.linalg.vector_norm(feat, dim=-1)
        jump = torch.linalg.vector_norm(feat[1:] - feat[:-1], dim=-1) / (nrm[1:] + nrm[:-1]).clamp_min(1e-12)
        med = jump.median()
        wide = (OUT_OF_ORDINARY * (jump - med).abs().median()).clamp_min(1e-12)
        edge = torch.clamp((jump - med - wide) / wide, 0.0, 1.0)
        through = torch.where((f.ecc32[1:] <= float(self.eye.thf))[:, None], torch.ones_like(edge), 1.0 - edge)
        return torch.cat([torch.ones_like(through[:1]), torch.cumprod(through, dim=0)])

    def coarse_col(self) -> np.ndarray:
        """(RINGS, SPOKES) цвет поля по крупным клеткам (среднее мелких) — им карта головы различает места."""
        torch, _dev = torch_device()
        c = self._dev().fine
        par = c.parent.reshape(-1)
        n = self._ecc.size * self._alpha.size
        cnt = torch.zeros(n, dtype=torch.float32, device=par.device).index_add_(0, par, torch.ones_like(par, dtype=torch.float32))
        s = torch.zeros(n, dtype=self.col.dtype, device=par.device).index_add_(0, par, self.col.reshape(-1))
        return (s / torch.clamp(cnt, min=1.0)).reshape(self._ecc.size, self._alpha.size).cpu().numpy()

    # ── карта сбора ──
    def _shift_map(self, d, geo, delta=None, rows=None):
        """Откуда клетка берёт содержимое при сдвиге `d` ⊕ ходе `delta` от фокуса (`geo`); `rows` — полоса колец → как
        `_gather_at`. Собирание, не рассеивание (то дырявит фовею): клетка спрашивает державшую источник её содержимого —
        свой поворот глаза сдвигает карту, поворот головы везёт луч по сфере (`_carried`). Ход вперёд — той же картой:
        лог-полярный источник ближе к фокусу грубее ровно во столько, во сколько мир вырос."""
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        return self._gather_at(*self._source(geo, d, delta, lo, hi), self._dev().width64[lo:hi, None])

    @staticmethod
    def _source(geo, d, delta, lo=None, hi=None) -> tuple:
        """ИСТОЧНИК СОДЕРЖИМОГО клеток `geo` (кольца `lo:hi`): куда смотрела клетка до шага — свой поворот глаза сдвигает
        карту, поворот головы везёт луч по сфере (`_carried`), ход `delta` тянет к фокусу вдоль луча → (x, y), рад."""
        ox, oy = _carried(geo.tx[lo:hi], geo.ty[lo:hi], d, geo.eye, geo.pitch)
        sx, sy = geo.px[lo:hi] + ox, geo.py[lo:hi] + oy
        if delta is None:
            return sx, sy
        return sx - delta[lo:hi] * geo.ux[lo:hi], sy - delta[lo:hi] * geo.uy[lo:hi]

    def _gather_at(self, sx, sy, width):
        """Источник точки (`sx`, `sy`), рад, для цели ширины `width` → (кольца, спицы, вес с несущей (…, 4, ORIENTS), вес без
        несущей): едут и несущая, и огибающая."""
        torch, _dev = torch_device()
        c = self._dev()
        rings, spokes, w, dx, dy = self._nb(sx, sy, width, c)
        # фаза несущей (закон измерен): знак x обратен (сбор «откуда»), y прямой (ядро — y вниз, поле — вверх)
        phase = c.k32[rings][..., None] * (dy[..., None] * c.sin_th32 - dx[..., None] * c.cos_th32)
        return rings, spokes, torch.complex(torch.cos(phase), torch.sin(phase)) * w[..., None], w

    @staticmethod
    def _nb(sx, sy, width, c):
        """Четыре соседа сетки `c` вокруг точки → (кольца, спицы, вес: билинейно × согласие масштабов × внутри поля, dx, dy)."""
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
        f = ang_s * float(n_s / TWO_PI)  # спицы равномерны от нуля
        fl = torch.floor(f)
        s_lo = torch.remainder(fl.long(), n_s)
        s_hi = torch.remainder(s_lo + 1, n_s)
        t_a = f - fl
        rings = torch.stack((r_lo, r_lo, r_hi, r_hi), dim=-1)
        spokes = torch.stack((s_lo, s_hi, s_lo, s_hi), dim=-1)
        u_r, u_a = 1.0 - t_r, 1.0 - t_a
        bw = torch.stack((u_r * u_a, u_r * t_a, t_r * u_a, t_r * t_a), dim=-1)
        # до внешнего края кольца, не до центра
        inside = (ecc_s <= c.rim)[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * c.cos_al32[spokes]
        dy = sy[..., None] - e_nb * c.sin_al32[spokes]
        # грубое в тонкое раздувает остаток
        w_nb = c.width32[rings]
        wid = width.to(torch.float32)[..., None]
        w = torch.minimum(w_nb, wid) / torch.maximum(w_nb, wid) * bw * inside
        return rings, spokes, w, dx, dy

    def _transport(self, F, d, geo, delta=None, rows=None):
        """`F` после сдвига `d` ⊕ хода `delta` — что увидит сетчатка; `rows` — полоса колец."""
        ring, spoke, rw, _w = self._shift_map(d, geo, delta, rows)
        return (F[ring, spoke] * rw).sum(dim=-2)

    # ── ход мира ──
    def _lsq(self, b, k, dims):
        """ОДИН МНК ФАЗЫ (Fleet & Jepson 1990): биение `b` (кольца × спицы × ориентации) сдвигает фазу на
        `k·(δx·cosθ − δy·sinθ)`, k = π/σ кольца (`k` — (кольца,)); вес — модуль биения; нормальные уравнения суммируются по
        осям `dims` (None — по всем) → (δx, δy, решаемо ли)."""
        torch, _dev = torch_device()
        c = self._dev()
        amp, ph = torch.abs(b).double(), torch.angle(b).double()
        a1 = (k[:, None, None] * c.cos_th64).expand_as(amp)
        a2 = (-k[:, None, None] * c.sin_th64).expand_as(amp)

        def s(x):
            return x.sum() if dims is None else x.sum(dims)
        s11, s12, s22 = s(amp * a1 * a1), s(amp * a1 * a2), s(amp * a2 * a2)
        t1, t2 = s(amp * a1 * ph), s(amp * a2 * ph)
        det = s11 * s22 - s12 * s12
        ok = det.abs() > 1e-12
        det = torch.where(ok, det, torch.ones_like(det))
        return (t1 * s22 - t2 * s12) / det, (t2 * s11 - t1 * s12) / det, ok

    def flow(self, z, against, k):
        """Поворот из биения `z` против `against` — `_lsq` по всем клеткам → (2,) рад, не дальше однозначности фазы; нечего
        читать — 0."""
        torch, _dev = torch_device()
        dx, dy, ok = self._lsq(z * torch.conj(against), k, None)
        lim = float(self._width[-1])  # однозначность фазы: дальше ответ заворачивается
        dxy = torch.stack((torch.clamp(dx, -lim, lim), torch.clamp(dy, -lim, lim)))
        return torch.where(ok, dxy, torch.zeros_like(dxy))

    def _window_grid(self, live) -> SimpleNamespace:
        """Кандидаты окна поворота: ширина — σ крупнейшей живой клетки полосы, шаг — σ/2 мельчайшей."""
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
        """Поворот в окне вокруг приора — вершина интерференции крупных колец; голосовать некому — приор."""
        torch, _dev = torch_device()
        c = self._dev()
        lo, hi = _LADDER[0]
        b = z[lo:hi] * torch.conj(self._transport(self.V, start, geo, delta=own, rows=(lo, hi)))
        live = torch.abs(b).sum(dim=(1, 2)) > 1e-12
        # экспоненты по осям порознь: 2·G вместо G²
        arg = c.k64[lo:hi][None, :, None] * w.g[:, None, None]
        px, py = -arg * c.cos_th64, arg * c.sin_th64
        ex = b.sum(dim=1).to(torch.complex128)[None] * torch.polar(torch.ones_like(px), px)
        ey = torch.polar(torch.ones_like(py), py)
        e = torch.einsum("iro,jro->ijr", ex, ey).real  # (кандидаты², кольца)
        # тензор, не скаляр — иначе рвётся запись
        i = torch.argmax((e * (w.vote & live[None, None, :])).sum(dim=2).reshape(-1)).reshape(1)
        return torch.where(live.any(), start + torch.cat((w.g[i // w.n], w.g[i % w.n])), start)

    def _motion(self, z, start, geo, w, own):
        """Поворот мира за кадр → (2,): окно, затем лестница от крупных к мелким; ход от фокуса `own` везётся при всяком
        кандидате."""
        c = self._dev()
        rot = self._window(z, start, geo, w, own)
        for rows in _LADDER:
            lo, hi = rows
            r = self.flow(z[lo:hi], self._transport(self.V, rot, geo, delta=own, rows=rows), c.k64[lo:hi])
            rot = rot + r
        return rot

    def _looming(self, z, rot, geo):
        """Набегание клетки → (RINGS, SPOKES) доля за шаг: вершина популяции кандидатов q ∈ [−1, 1] (1 — касание за шаг, < 0 —
        прочь; голос — согласие мод с предсказанием: судит фаза, не громкость); nan — ландшафт не знает (вершина на краю, пик
        над медианой ниже полэнергии, клетка у фокуса)."""
        torch, _dev = torch_device()
        c = self._dev()
        x = c.pop
        src = torch.atan2(torch.sin(geo.psi)[None], torch.cos(geo.psi)[None] + x[:, None, None])  # (канд., кольца, спицы)
        wd = c.width64[:, None].expand_as(geo.psi)
        ox, oy = _carried(geo.tx, geo.ty, rot, geo.eye, geo.pitch)
        ring, spoke, rw, _w = self._gather_at(geo.fx + src * geo.ux + ox, geo.fy + src * geo.uy + oy, wd)
        P = (self.V[ring, spoke] * rw).sum(dim=-2)  # (канд., кольца, спицы, ор.)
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

    def _step_t(self, io) -> tuple:
        """Шаг поля одной записью → (что поле ждало, строка чтений); `io.args`: приор (2) — копия своего поворота · фокус (2) —
        система взгляда · идёт ли тело · усиление магно `g` (0…1). Набегание едет со своим содержимым по копии; чтения хода —
        поворот, набегание, сдвиг под фовеей — и вспышки — необъяснённое, остаток, неожиданность — входят долей `g` (свой
        скачок их гасит — Burr, Morrone & Ross 1994), остальное — копией; вид поле впитывает всегда. Клетка не видящая или
        чьё набегание не знает держит прежнее `loom`; в чтении набегания у неё nan."""
        torch, _dev = torch_device()
        prior, g = io.args[:2], io.args[5]
        geo = self._geo_cells(self._dev(), io)
        loom = self._carry(self.loom, prior, geo)
        # поток не различает поворот и ход из фокуса вне поля (Adiv 1989): зрение о повороте по оси — долей 1 − ρ², ρ —
        #   косинус поля поворота по оси (ровного) с полем единичного хода от фокуса (sin ψ вдоль луча) по видимым клеткам
        #   их энергией; прочее — копия своего поворота (Royden, Banks & Crowell 1992); у стоящего тела хода нет
        w = (io.z.real * io.z.real + io.z.imag * io.z.imag).sum(dim=-1).double() * io.seen
        sp = torch.sin(geo.psi)
        tot, ss = w.sum(), (w * sp * sp).sum()
        rho2 = torch.stack(((w * sp * geo.ux).sum() ** 2, (w * sp * geo.uy).sum() ** 2)) / torch.clamp(tot * ss, min=1e-30)
        gv = g * (1.0 - io.args[4] * rho2)
        rot = prior + gv * (self._motion(io.z, prior, geo, io.win, self._flow_of(loom, geo)) - prior)
        read = self._looming(io.z, rot, geo) * io.args[4]
        known = io.seen & torch.isfinite(read)
        read = torch.where(known, loom + g * (read - loom), torch.full_like(read, float("nan")))
        q = torch.where(known, read, loom)
        delta = self._flow_of(q, geo)
        P = self._transport(self.V, rot, geo, delta=delta)
        A, mu, ee, zz = self._absorb(P, io.z, io.seen)
        # неожиданность — доля энергии вида, не объяснённая предсказанием, по телесному углу, не по счёту клеток (1 —
        #   предсказание бесполезно)
        a = self._dev().area64[:, None] * io.seen
        tot = a.sum()
        surprise = g * torch.where(tot > 0.0, (ee.double() * a).sum() / torch.clamp((zz.double() * a).sum(), min=1e-12),
                                   torch.zeros_like(tot))
        # Положение по светлоте разрешает неоднозначность фазы. Уточнение
        # центральными кольцами двигает цель, не поворачивая остальной мир.
        offset = self._slip_t(io.flum, io.fseen, rot, io)
        lo, hi = _CENTRE
        local = self._transport(self.V, rot + offset, geo, delta=delta, rows=_CENTRE)
        slip = g * (offset + self.flow(io.z[lo:hi], local, self._dev().k64[lo:hi]))
        # Память независимого движения на сетчатке (`alive` — аналог `isIndependent` из Несотри):
        # едет со своим содержимым (поворотом `rot` ⊕ уходом от фокуса `delta`), тает за время TAU_S
        # и питается энергетическим остатком `g * ee` сверх обычного фона шага (по аналогии с `saccade_field`:
        # `mu` даёт 1.0 на пустых/малоконтрастных клетках сетки, а `ee` — реальная энергия перемен).
        # Так остановившийся у перекрёстка/доски агент ещё несколько секунд помнится взглядом как «живая» сущность.
        c_dev = self._dev()
        a_ring, a_spoke, a_w, _adx, _ady = self._nb(*self._source(geo, rot, delta), c_dev.width64[:, None], c_dev)
        alive_carried = self._plain(self.alive, a_ring, a_spoke, a_w)
        seen_f = io.seen.to(torch.float32)
        ee_g = (g * ee).to(torch.float32) * seen_f
        zz_g = zz.to(torch.float32) * seen_f
        zz_mean = zz_g.sum() / seen_f.sum().clamp_min(1.0)
        rel_e = ee_g / zz_mean.clamp_min(1e-12)
        e_med = rel_e.median()
        e_mad = (rel_e - e_med).abs().median()
        # Сигнал независимого движения: остаток энергии клетки выше обычного фона (med + 3·1.4826·MAD) и выше 0.25·средней энергии
        e_bar = torch.maximum(e_med + 4.5 * e_mad, torch.full_like(e_med, 0.25))
        e_exc = torch.clamp((rel_e - e_bar) / e_bar.clamp_min(1e-6), 0.0, 1.0) * seen_f
        keep_a = io.args[8].to(torch.float32)
        self.alive.copy_(torch.clamp(torch.maximum(alive_carried * keep_a, e_exc), 0.0, 1.0))

        self.V.copy_(A)
        self.loom.copy_(q)
        cells = None if io.reader is None else self._ride(io, read, g * mu)  # до впитывания слоя
        fgeo = self._geo_cells(self._dev().fine, io)                         # мелкая сетка шага — одна на оба чтения
        fdelta = self._flow_of(q.reshape(-1)[self._dev().fine.parent], fgeo)  # уход родителя от фокуса
        travel = self._travel_t(io, rot, fgeo, fdelta, g)
        left = self._surface((io.fz, io.fseen, io.flum, io.fcol), rot, fgeo, fdelta, io.args[10] * g)
        # строка чтений наружу: поворот · неожиданность · ход · μ · остаток · сдвиг под фовеей · свой ход · невпитанное
        #   холстом под фовеей (набегание наружу не едет — его читает `reader` в той же записи)
        row = torch.cat((rot, surprise.reshape(1), delta.reshape(-1), (g * mu).double().reshape(-1),
                         (g * ee).double().reshape(-1), slip.double().reshape(-1), travel, left.double().reshape(1)))
        if cells is None:
            return P, row, None
        return P, torch.cat((row, cells[0])), cells[1]

    def _ride(self, io, q, mu):
        """Седок записи (`reader`, путь тела): своих буферов у него нет (что стояло, приносят точки тела в его входах), ему
        отдаются только данные шага — сетка клеток, видимое, пара, слой мелких клеток, фокус, усиление магно, его входы,
        набегание и необъяснённое. → (строка, края)."""
        step = SimpleNamespace(seen=io.seen, disp=io.disp, fuse=io.fuse, fz=io.fz, flum=io.flum, fseen=io.fseen,
                               foe=io.args[2:4], magno=io.args[5], args=io.rargs)
        return io.reader(self._dev(), step, q, mu)

    def _recorded(self, reader, rargs, look, live) -> SimpleNamespace:
        """Запись мига (граф `house.device`) — взгляд (`look`, `Eye.look_spec`) и шаг поля подряд на устройстве, с соседом
        `reader` и его `rargs`, на σ источника и живость окна (`live` — видимое прошлого взгляда этого источника; None — его
        не было, окно на всех кольцах). Пишется, лишь когда раскладка записана (`look.key`), иначе тело идёт прямо; взгляд
        мига освежается на каждом шаге, буферы, что запись читает, она держит сама. Разогрев поля не двигает."""
        from house.device import capture
        torch, dev = torch_device()
        lo, hi = _LADDER[0]
        w = self._window_grid(np.ones(hi - lo, dtype=bool) if live is None else
                              np.asarray(live, dtype=bool)[lo:hi].any(axis=1))
        key = (id(w), reader is not None, look.key)
        io = self._rec.get(key)  # взгляд в сторону видит иные кольца
        if io is None:
            cuda = dev.type == "cuda"
            nr = 0 if rargs is None else len(rargs)
            io = SimpleNamespace(win=w, reader=reader, look=look, hold=look.hold,
                                 rargs=torch.zeros(nr, dtype=torch.float64, device=dev),
                                 rhost=torch.zeros(nr, dtype=torch.float64, pin_memory=cuda),
                                 args=torch.zeros(11, dtype=torch.float64, device=dev),
                                 host=torch.zeros(11, dtype=torch.float64, pin_memory=cuda),
                                 inp=torch.zeros(3, dtype=torch.float64, device=dev),
                                 ihost=torch.zeros(3, dtype=torch.float64, pin_memory=cuda), out=None, graph=None)

            def body(io):
                # взгляд и шаг подряд на устройстве: прочитанное — сразу вход шага
                out = io.look.fn(io.inp)
                nan = complex(float("nan"), float("nan"))
                io.z, io.seen = out["z"].to(torch.complex64), out["seen"]
                io.fz, io.fseen, io.flum = out["fz"].to(torch.complex64), out["fseen"], out["flum"].to(torch.float32)
                io.fzl, io.flseen = out["fzl"], out["flseen"]
                if out["fzr"] is not None:
                    io.fzr, io.frseen, io.fshift = out["fzr"], out["frseen"], out["fshift"]
                else:                                       # без пары своего хода не прочесть: правый — ноль, не видит
                    io.fzr, io.frseen = torch.zeros_like(out["fzl"]), torch.zeros_like(out["flseen"])
                    io.fshift = torch.zeros(tuple(out["flseen"].shape), dtype=torch.float64, device=out["flseen"].device)
                io.fcol = (out["fcol"].to(torch.complex64) if out["fcol"] is not None else
                           torch.full(tuple(out["fseen"].shape), nan, dtype=torch.complex64, device=out["fseen"].device))
                if out["disp"] is not None:
                    io.disp, io.fuse = out["disp"].to(torch.float64), out["fuse"].to(torch.float64)
                else:
                    io.disp = torch.full(tuple(out["seen"].shape), float("nan"), dtype=torch.float64, device=out["seen"].device)
                    io.fuse = io.disp.clone()
                return self._step_t(io) + (out,)
            io.body = body
            self._rec[key] = io
            if look.key is not None:
                if cuda and self._graph_pool is None:
                    self._graph_pool = torch.cuda.graph_pool_handle()
                capture(io, io.body, (self.V, self.loom, self.tex, self.lum, self.col, self.alive, self.zl0, self.seen0),
                        pool=self._graph_pool)
        io.look = look
        return io

    def prepare(self, geo, look, reader, rargs, live):
        """Allocate and capture the device program without replaying a field step."""
        self._take_sig(geo)
        if self.V is None:
            torch, dev = torch_device()
            shape = (self._ecc.size, self._alpha.size)
            self.V = torch.zeros(shape + (self._theta.size,), dtype=torch.complex64, device=dev)
            self.loom = torch.zeros(shape, dtype=torch.float64, device=dev)
            self.tex = torch.zeros(self._dev().fine.shape + (self._theta.size,), dtype=torch.float32, device=dev)
            self.lum = torch.zeros(self._dev().fine.shape, dtype=torch.float32, device=dev)
            self.col = torch.zeros(self._dev().fine.shape, dtype=torch.complex64, device=dev)
            self.color_rest = torch.zeros_like(self.lum)
            self.alive = torch.zeros(shape, dtype=torch.float32, device=dev)
            self.zl0 = torch.zeros(self._dev().fine.shape + (self._theta.size,), dtype=torch.complex64, device=dev)
            self.seen0 = torch.zeros(self._dev().fine.shape, dtype=torch.bool, device=dev)
        return self._recorded(reader, rargs, look, live)

    def step(self, geo, look, gaze, verge: float, turn, eye, saccade: bool, forward, reader, rargs, live,
             step_s: float, *, pitch: float = 0., exposure_s: float | None = None) -> tuple:
        """Шаг мира раз на кадр, ВЗГЛЯД — В НЁМ: глаз читает кадр источника `geo` взглядом `look` (`Eye.look_spec`) у
        `gaze` при сведении `verge` (рад), поле шагает прочитанным — ход мира остатком → перенос → толчок остатком; путь едет
        седоком (`reader`, его входы `rargs`). `turn` ⊕ `eye` — поворот головы и глаза за кадр, рад: копия своего поворота —
        приор хода (крена нет); `saccade` — копия команды скачка глаза; `forward` — куда идёт тело, рад, система головы (None —
        не идёт, набегание 0); `live` — видимое прошлого взгляда этого источника (окно поворота; None — взгляда не было: первый
        шаг рождает поле). МАГНО ГАСИТ КОПИЯ СВОЕГО СКАЧКА — целиком, каков бы ни был размах (Burr, Morrone & Ross 1994;
        микросаккады тоже — Hafed & Krauzlis 2010): поле едет копией; плавный поворот головы и глаза клетка читает, пока её
        огибающая до и после перекрывается, — exp(−J²/4σ²) у крупнейших клеток окна (J — сдвиг по копии, σ — как глаз читает
        источник); прошлого взгляда этого источника нет — сравнивать нечего, 0. След движения затухает всё время между
        кадрами `step_s`. Холст впитывает свет лишь за `exposure_s` в мере магно. Строку взгляда снимает глаз
        (`look_out` → `Eye.sight_of`). →
        (неожиданность шага; чтения соседа (строка, края) или None)."""
        io = self.prepare(geo, look, reader, rargs, live)
        g = (float(gaze[0]), float(gaze[1]))
        self._g0, self._pitch = g, float(pitch)
        head = (float(turn[0]), float(turn[1]))
        ex, ey = float(eye[0]), float(eye[1])
        prior = (-(head[0] + ex), -(head[1] + ey))  # свой поворот — сдвиг содержимого с обратным знаком
        lo, hi = _LADDER[0]
        sw = float(np.max(self._sig[lo:hi]))
        # Перекрытие огибающих зависит от сдвига на сетчатке: при точном встречном ходе глаза он нулевой.
        sx, sy = turned(np, *g, *head, self._pitch)
        jump2 = (sx - g[0] + ex) ** 2 + (sy - g[1] + ey) ** 2
        magno = self.magno = 0.0 if live is None or saccade else float(np.exp(-jump2 / (4.0 * sw * sw)))
        going = 0.0 if forward is None else 1.0  # набегает лишь на идущее тело
        foe = (0.0 - g[0], 0.0 - g[1]) if forward is None else (float(forward[0]) - g[0], float(forward[1]) - g[1])
        shape = (self._ecc.size, self._alpha.size)
        cells = shape[0] * shape[1]
        self._foe = foe
        io.ihost.numpy()[:] = (g[0], g[1], float(verge))
        io.inp.copy_(io.ihost, non_blocking=True)
        exposure = step_s if exposure_s is None else exposure_s
        io.host.numpy()[:] = (prior[0], prior[1], foe[0], foe[1], going, magno, ex, ey,
                              np.exp(-step_s / TAU_S), self._pitch, -np.expm1(-exposure / TAU_S))
        io.args.copy_(io.host, non_blocking=True)
        if reader is not None:
            io.rhost.numpy()[:] = rargs
            io.rargs.copy_(io.rhost, non_blocking=True)
        from house.device import replay
        P, row, lines, self.look_out = replay(io)
        got = row.cpu().numpy()  # одна передача назад
        base = 5 + 3 * cells + 3
        self._P0 = P
        self._rot = (float(got[0]) + ex, float(got[1]) + ey)  # свой поворот глаза вычтен
        self._d0 = got[3:3 + cells].reshape(shape)
        self._mu0 = got[3 + cells:3 + 2 * cells].reshape(shape)
        self._e0 = got[3 + 2 * cells:3 + 3 * cells].reshape(shape)
        self.slip = got[3 + 3 * cells:base - 3]
        self.travel = (float(got[base - 3]), float(got[base - 2]))
        self.unabsorbed = float(got[base - 1])
        return float(got[2]), (None if lines is None else (got[base:], lines.cpu().numpy()))

    # ── чтения наружу ──
    @property
    def unexplained(self) -> "np.ndarray | None":
        """(RINGS, SPOKES) необъяснённое последнего шага, 0…1, в мере магно (свой скачок его гасит); None — поле не шагало."""
        return self._mu0

    @property
    def sigma(self) -> "np.ndarray | None":
        """(RINGS,) σ клетки источника, рад; None — поле не шагало."""
        return self._sig

    @property
    def ecc(self) -> np.ndarray:
        """(RINGS,) эксцентриситет колец, рад."""
        return self._ecc

    @property
    def alpha(self) -> np.ndarray:
        """(SPOKES,) углы спиц, рад."""
        return self._alpha

    @property
    def foe(self) -> tuple:
        """Фокус расширения шага, рад, система взгляда."""
        return self._foe

    # ── чтения в направлениях ──
    def residual(self) -> np.ndarray:
        """(RINGS, SPOKES) остаток последнего шага энергией клетки (`vision.colliculus`), в мере магно."""
        return self._e0

    def moving_trace(self) -> np.ndarray:
        """(RINGS, SPOKES) след недавнего независимого движения (`alive` ∈ [0, 1]): остаётся горячим
        на месте агента, который подошёл и замер, и едет вместе с поворотом головы/глаза."""
        if self.alive is None:
            return np.zeros((self._ecc.size, self._alpha.size), dtype=np.float32)
        return self.alive.detach().cpu().numpy()

    def held_shift(self, direction=None) -> np.ndarray:
        """Ход держимой точки за шаг, рад, система головы: куда поворот головы уносит луч взгляда — по сфере (`turned`,
        вперёд) ⊕ `slip` (стабилизатор, а не набегание клетки)."""
        at = self._g0 if direction is None else direction
        qx, qy = turned(np, *at, *self._rot, self._pitch + self._rot[1])
        return np.array([qx - at[0], qy - at[1]]) + self.slip

    def shift_at(self, dirs) -> np.ndarray:
        """Ход мира в направлениях `dirs` (k × 2, рад, система головы): куда за шаг уходит то, что там было, — поворот головы
        по сфере (`turned`, вперёд) ⊕ ход вперёд клетки, чьё поле направление вмещает (`cell_of`), вдоль её луча от фокуса
        расширения шага (в фокусе — по спице); им едут вещи."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        q = np.stack(turned(np, *a.T, *self._rot, self._pitch + self._rot[1]), axis=1)
        return q - a + self._expansion(q)

    def source_at(self, dirs) -> np.ndarray:
        """Источники нынешних лучей в прошлом кадре, как в _source. Обратный поворот — в обратном порядке осей."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        q = np.stack(turned(np, *a.T, -self._rot[0], -self._rot[1], self._pitch), axis=1)
        return q - self._expansion(a)

    def _expansion(self, rays):
        if self._d0 is None:
            return np.zeros_like(rays)
        x, y = (rays - self._g0).T
        ring, spoke = cell_of(self.eye, x, y)[:2]
        ux, uy, _psi = away(np, x, y, self._foe, np.cos(self._alpha[spoke]), np.sin(self._alpha[spoke]))
        return self._d0[ring, spoke, None] * np.stack((ux, uy), axis=1)

    def moved(self, sight) -> "tuple | None":
        """Что сдвинулось само: МНК `flow` у каждой клетки против `_P0`, вес — необъяснённое в её биении → (dx, dy, вес),
        (RINGS, SPOKES) каждое, ход — рад за шаг; None — шага нет."""
        torch, _dev = torch_device()
        if self._P0 is None or self._mu0 is None or sight.dev is None:
            return None
        b = sight.dev.to(torch.complex128) * torch.conj(self._P0.to(torch.complex128))
        dx, dy, ok = self._lsq(b, self._dev().k64, -1)                    # МНК у каждой клетки — по её ориентациям
        dx = torch.where(ok, dx, torch.zeros_like(dx)).cpu().numpy()
        dy = torch.where(ok, dy, torch.zeros_like(dy)).cpu().numpy()
        w = np.asarray(self._mu0, dtype=float) * torch.abs(b).sum(-1).cpu().numpy() * np.asarray(sight.seen, dtype=float)
        return dx, dy, w
