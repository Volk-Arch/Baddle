"""Внутренний глаз: стоячее поле на взгляде мига (MT/MST ретинотопны) — память о мире, которой у `Sight` нет. Магно: ход мира
(поворот ⊕ ход от фокуса расширения) — остаток против предсказания; толкает остаток, наверх — необъяснённое; на саккаде магно
молчит, поле переназначается (Duhamel, Colby & Goldberg 1992). Парво ходом не держится (фаза заворачивается за кадр) — плотный
слой того, в чём фаз нет: фактура, светлота, цвет в меру чистоты колбочек (цветна лишь фовеа — Otten и др. 2017). Набегание —
доля пути до содержимого за шаг (Lee 1976), без дальности; едущее с телом — 0. Всякое чтение — ландшафт своей степени свободы
против предсказания, осевший к вершине. Потребительского и имени поле не держит. `docs/eye.md` §5."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import TWO_PI
from vision.eye import _BAND_EDGES, cell_dirs, default_eye
from house.laws import HALF_SATURATED

#: лестница чтения поворота — от крупных клеток к мелким, полосами самой сетчатки
_LADDER = ((_BAND_EDGES[2], _BAND_EDGES[3]), (_BAND_EDGES[1], _BAND_EDGES[2]), (_BAND_EDGES[0], _BAND_EDGES[1]))
#: узлов популяции ходов на полуось (густо у нуля); вершина — парабола через пик и соседей; выбрано по оседанию вершины
_LAND_N = 24


class InnerEye:
    """Стоячее поле в системе головы: моды крупных клеток ⊕ набегание (`loom`) ⊕ плотный слой мелких; шаг — одна запись на кадр,
    наружу — лишь чтения."""

    __slots__ = ("eye", "V", "n", "_ecc", "_edge", "_alpha", "_width", "_theta", "_sig", "_c", "_rec",
                 "_mu0", "_e0", "_g0", "_rot", "_rot_g", "_d0", "_foe", "_u", "_area", "_P0", "loom", "tex",
                 "lum", "col", "slip", "look_out")

    def __init__(self):
        self.eye = default_eye()
        sp = self.eye.spokes
        self.V = None  # предсказание (на устройстве)
        self.loom = None  # доля пути до содержимого за шаг; 0 — не набегает
        self.tex = None  # слой: энергия по ориентациям
        self.lum = None  # слой: светлота, уровни серого
        self.col = None  # слой: цвет, единицы камеры
        self.n = 0  # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye.alpha, dtype=float)
        self._edge = np.asarray(self.eye.edge, dtype=float)  # края колец, рад
        self._width = np.diff(self._edge)
        self._area = 2.0 * np.pi * (np.cos(self._edge[:-1]) - np.cos(self._edge[1:])) / float(sp)  # телесный угол клетки
        self._theta = np.asarray(self.eye.theta, dtype=float)
        self._sig = None  # σ клетки, рад
        self._c = None
        self._rec = {}  # записи шага по окну
        self._mu0 = None  # необъяснённое последнего шага
        self._e0 = None  # остаток последнего шага, энергией
        self._g0 = (0.0, 0.0)  # взгляд шага, рад, система головы
        self._rot = (0.0, 0.0)  # поворот мира, система головы — приор следующего
        self._rot_g = (0.0, 0.0)  # сдвиг содержимого в системе взгляда (свой поворот глаза не вычтен)
        self._d0 = None  # ход вперёд клеток шага
        self._foe = (0.0, 0.0)  # фокус расширения, рад, система взгляда
        self._u = None  # направление от фокуса (x, y)
        self._P0 = None  # что поле ждало
        self.slip = np.zeros(2)  # сдвиг под фовеей, рад; 0 — не судил
        self.look_out = None             # взгляд мига, прочитанный в записи мига (`step(look=…)`): строку снимает глаз

    def _take_sig(self, sight) -> None:
        """σ колец источника, рад, раз на источник (узнаётся `Sight.acuity`; в углах от взгляда не зависит): несущая клетки —
        `π/σ` её габора, не ширина кольца. Смена источника пересобирает геометрию и записи."""
        a = float(sight.acuity)
        if self._sig is not None and self._sig.size == len(sight.sigma) and self._c is not None and self._c.acuity == a:
            return
        self._sig = np.arctan(np.asarray(sight.sigma, dtype=float))
        self._c, self._rec = None, {}
        self._dev().acuity = a

    def _k(self) -> np.ndarray:
        """(RINGS,) несущая `π/σ`, рад⁻¹."""
        return np.pi / np.maximum(self._sig, 1e-9)

    def _dev(self) -> SimpleNamespace:
        """Геометрия поля на устройстве, раз на σ: float32 — сбору, float64 — чтениям."""
        if self._c is not None:
            return self._c
        torch, dev = torch_device()
        from vision.eye import parvo_eye

        def t(a, dt):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        f32, f64 = torch.float32, torch.float64
        k = self._k()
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
        edge = self._edge
        sp = self._alpha.size
        step = TWO_PI / float(sp)
        parent = (np.clip(np.searchsorted(edge, fe, side="right") - 1, 0, self._ecc.size - 1)[:, None] * sp
                  + (np.floor((fa + 0.5 * step) / step).astype(int) % sp)[None, :])
        fine = SimpleNamespace(ecc32=t(fe, f32), cos_al32=t(np.cos(fa), f32), sin_al32=t(np.sin(fa), f32),
                               rim=parvo_eye().ext,
                               cos_al64=t(np.cos(fa)[None, :], f64), sin_al64=t(np.sin(fa)[None, :], f64),
                               px64=t(fe[:, None] * np.cos(fa)[None, :], f64), py64=t(fe[:, None] * np.sin(fa)[None, :], f64),
                               width32=t(fw, f32), width64=t(fw, f64), parent=t(parent, torch.long),
                               edge64=t(np.asarray(parvo_eye().edge, dtype=float), f64),
                               # чистота цвета 1/√n = E₂/(E₂ + e), колбочек n ∝ (1 + e/E₂)² (Lennie, Haake & Williams 1991)
                               purity32=t(self.eye.thf / (self.eye.thf + fe), f32),
                               hold_r=t(hr, torch.long), hold_s=t(hs, torch.long), hold_w64=t(fw[hr], f64),
                               hold=SimpleNamespace(px64=t(fe[hr] * np.cos(fa[hs]), f64), py64=t(fe[hr] * np.sin(fa[hs]), f64),
                                                    cos_al64=t(np.cos(fa[hs]), f64), sin_al64=t(np.sin(fa[hs]), f64)),
                               shape=(fe.size, fa.size))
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
            pop=t(np.concatenate((-q[:0:-1], q)), f64), win={}, acuity=None, fine=fine)
        return self._c

    def _geo_t(self, foe) -> SimpleNamespace:
        """Геометрия шага: ход течёт от фокуса расширения `foe` (система взгляда; Gibson 1950) → px, py, ux, uy, psi, fx, fy."""
        return self._geo_cells(self._dev(), foe)

    @staticmethod
    def _geo_cells(c, foe) -> SimpleNamespace:
        """`_geo_t` для сетки `c`."""
        torch, _dev = torch_device()
        px, py = c.px64, c.py64

        def away(x, y):
            vx, vy = x - foe[0], y - foe[1]
            psi = torch.hypot(vx, vy)
            at = psi > 1e-12  # в фокусе — направление спицы
            one = torch.where(at, psi, torch.ones_like(psi))
            return (torch.where(at, vx / one, c.cos_al64.expand_as(vx)), torch.where(at, vy / one, c.sin_al64.expand_as(vy)),
                    psi)
        ux, uy, psi = away(px, py)
        return SimpleNamespace(px=px, py=py, ux=ux, uy=uy, psi=psi, fx=foe[0], fy=foe[1])

    def _flow_of(self, q, geo):
        """Ход клетки от фокуса при набегании `q` (до шага содержимое было на луче ближе к фокусу): `ψ − atan2(sin ψ, cos ψ + q)`,
        рад."""
        torch, _dev = torch_device()
        return geo.psi - torch.atan2(torch.sin(geo.psi), torch.cos(geo.psi) + q)

    def _carry(self, F, d, geo, delta=None):
        """`F` (число на клетку), перенесённое на сдвиг `d` ⊕ ход `delta`."""
        ring, spoke, _rw, w = self._shift_map(d, geo, delta)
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
    def _absorb(P, R, share):
        """Впитать `R` в `P`: остаток толкает долей `|R − P| / |R|` (≤ 1, пустое — 1) в меру доли следа `share`."""
        torch, _dev = torch_device()
        E = R - P
        vec = E.dim() == 3
        rn = R.abs().sum(dim=-1) if vec else R.abs()
        en = E.abs().sum(dim=-1) if vec else E.abs()
        mu = torch.where(rn > 1e-9, torch.clamp(en / torch.clamp(rn, min=1e-12), 0.0, 1.0), torch.ones_like(rn))
        g = (share * mu).to(rn.dtype)
        return P + (g[..., None] if vec else g) * E

    def _surface(self, fine, d, args, q) -> None:
        """Плотный слой: перенос сдвигом `d` (None — первый шаг) ⊕ ходом родителя `q`, впитывание `fine`; светлота и цвет — в
        меру чистоты колбочек, периферия держит увиденное фовеей."""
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
        pur = self._dev().fine.purity32[:, None]
        cl = seen * pur
        self.lum.copy_(pl + cl * (flum - pl))
        # цвет не читан — nan, не 0: серое — тоже прочтение и стирает цвет
        cs = cl * torch.isfinite(fcol.real).to(torch.float32)
        self.col.copy_(torch.where(cs > 0.0, pc + cs * (fcol - pc), pc))

    def _slip_t(self, flum, fseen, d, args):
        """Стабилизатор: сдвиг куска мира под фовеей — минимум невязки светлоты фовеи против поля, перенесённого поворотом `d` без
        набегания, по кандидатам (центры клеток фовеи, 0 первым); положение, не фаза (Rashbass 1961; Lisberger 2010) → (2,) рад,
        плоскость взгляда."""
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
        b = torch.argmin(mis).reshape(1)  # тензор, не скаляр — иначе рвётся запись
        return torch.cat((cx[b], cy[b]))

    def view(self, reach: float):
        """Вид ВЕЩИ с поля — след фовеи там, где вещь: мелкий слой в её протяжённости `reach` (рад) вокруг взгляда, прочее —
        ноль (⊗ вид всего поля, 10-08: сцена вокруг взгляда у всей дороги похожа — вещи сливались): √tex модулем спектра
        по кольцам (масштаб прощён, поворот — нет) ⊕ цвет, оба единичны; волна вида — проекцией (`ThingFloor._perirhinal`)."""
        torch, _dev = torch_device()
        on = (self._dev().fine.ecc32 <= float(reach)).to(torch.float32)
        env = torch.fft.rfft(torch.sqrt(torch.clamp(self.tex, min=0.0)) * on[:, None, None], dim=0).abs().reshape(-1)
        cm = self.col * on[:, None]
        col = torch.cat([cm.real.reshape(-1), cm.imag.reshape(-1)])

        def unit(v):
            v = v.double()
            m = torch.linalg.vector_norm(v)
            return torch.where(m > 1e-9, v / torch.clamp(m, min=1e-12), v)
        return torch.cat([unit(env), unit(col)])

    def reach(self) -> float:
        """Протяжённость ВЕЩИ под взглядом, рад — НЕПРЕРЫВНАЯ ПОВЕРХНОСТЬ от фовеи наружу: по каждой спице мелкого слоя
        (√tex ⊕ цвет) край — первый скачок между соседними кольцами за фовеей, выступивший из ряда вон над обычными скачками
        поля (медиана ⊕ робастные разбросы — граница сред, не краска); вещь доходит до кольца перед краем, спица без края —
        до края поля; протяжённость — медиана спиц (⊗ сходство каждой клетки с фовеей, 10-08: фактура меняется клетка к
        клетке, вещь выходила в фовею, p50 2.6°; ⊗ окно побуждения — окно клетки, не вещь)."""
        from house.laws import OUT_OF_ORDINARY
        torch, _dev = torch_device()
        f = self._dev().fine
        feat = torch.cat([torch.sqrt(torch.clamp(self.tex, min=0.0)), self.col.real[..., None], self.col.imag[..., None]],
                         dim=-1)
        nrm = torch.linalg.vector_norm(feat, dim=-1)
        jump = torch.linalg.vector_norm(feat[1:] - feat[:-1], dim=-1) / (nrm[1:] + nrm[:-1]).clamp_min(1e-12)
        med = jump.median()
        bar = med + OUT_OF_ORDINARY * (jump - med).abs().median()
        ecc = f.ecc32
        edge = (jump > bar) & (ecc[:-1] > float(self.eye.thf))[:, None]
        rows = torch.arange(edge.shape[0], device=edge.device)[:, None].expand_as(edge)
        first = torch.where(edge, rows, torch.full_like(rows, ecc.numel() - 1)).min(dim=0).values
        return float(ecc[first].median())

    def coarse_col(self) -> np.ndarray:
        """(RINGS, SPOKES) цвет поля по крупным клеткам (среднее мелких) — им карта головы различает места."""
        torch, _dev = torch_device()
        c = self._dev().fine
        par = c.parent.reshape(-1)
        n = self._ecc.size * self._alpha.size
        cnt = torch.zeros(n, dtype=torch.float32, device=par.device).index_add_(0, par, torch.ones_like(par, dtype=torch.float32))
        s = torch.zeros(n, dtype=self.col.dtype, device=par.device).index_add_(0, par, self.col.reshape(-1))
        return (s / torch.clamp(cnt, min=1.0)).reshape(self._ecc.size, self._alpha.size).cpu().numpy()

    def _fine_t(self, sight) -> tuple:
        """Мелкие клетки взгляда на всю сетку: не читанное — 0, цвет — nan."""
        torch, dev = torch_device()
        fr, fs = self._dev().fine.shape
        fz = torch.zeros((fr, fs, self._theta.size), dtype=torch.complex64, device=dev)
        fn = torch.zeros((fr, fs), dtype=torch.bool, device=dev)
        fl = torch.zeros((fr, fs), dtype=torch.float32, device=dev)
        fc = torch.full((fr, fs), complex(float("nan"), float("nan")), dtype=torch.complex64, device=dev)
        form = sight.fine
        if form is not None:
            n = int(form.z.shape[0])
            fz[:n] = form.z.to(torch.complex64)
            fn[:n] = form.seen
            fl[:n] = form.lum.to(torch.float32)
            if form.col is not None:
                fc[:n] = form.col.to(torch.complex64)
        return fz, fn, fl, fc

    # ── карта сбора ──
    def _shift_map(self, d, geo, delta=None, rows=None):
        """Откуда клетка берёт содержимое при сдвиге `d` ⊕ ходе `delta` от фокуса (`geo`); `rows` — полоса колец → как
        `_gather_at`. Собирание, не рассеивание (то дырявит фовею): клетка в θ спрашивает державшую θ − d; одна карта — мир
        уехал на `d` ≡ взгляд ушёл на `−d`. Ход вперёд — той же картой: лог-полярный источник ближе к фокусу грубее ровно во
        столько, во сколько мир вырос."""
        c = self._dev()
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        sx, sy = geo.px[lo:hi] - d[0], geo.py[lo:hi] - d[1]
        if delta is not None:
            sx, sy = sx - delta[lo:hi] * geo.ux[lo:hi], sy - delta[lo:hi] * geo.uy[lo:hi]
        return self._gather_at(sx, sy, c.width64[lo:hi, None])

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
    def flow(self, z, against, k):
        """Поворот из биения `z` против `against`: фаза сдвигается на `k·(δx·cosθ − δy·sinθ)`, k = π/σ; МНК по ориентациям, вес —
        модуль биения → (2,) рад; нечего читать — 0."""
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
        lim = float(self._width[-1])  # однозначность фазы: дальше ответ заворачивается
        dxy = torch.stack((torch.clamp((t1 * s22 - t2 * s12) / det, -lim, lim),
                           torch.clamp((t2 * s11 - t1 * s12) / det, -lim, lim)))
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
        ring, spoke, rw, _w = self._gather_at(geo.fx + src * geo.ux - rot[0], geo.fy + src * geo.uy - rot[1], wd)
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

    def _residual(self, z, seen, P):
        """→ (μ, остаток энергией, впитанное поле, доля объяснённого, неожиданность)."""
        torch, _dev = torch_device()
        c = self._dev()
        E = z - P
        # μ = |z − P| / |z| (не к сумме обоих — та занижает новизну): своё — 0, чужое зажато в 1, пусто — 1
        zz, ee = torch.abs(z).sum(dim=2), torch.abs(E).sum(dim=2)
        mu = torch.where(zz > 1e-9, torch.clamp(ee / torch.clamp(zz, min=1e-12), 0.0, 1.0), torch.ones_like(zz))
        A = torch.where(seen[..., None], P + mu[..., None] * E, P)
        # доля мира — по телесному углу, не по счёту клеток; неожиданность — доля энергии вида (1 — предсказание бесполезно)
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
        """Строка чтений наружу: поворот · объяснённое · неожиданность · ход · μ · остаток · сдвиг под фовеей (набегание наружу
        не едет — его читает `reader` в той же записи)."""
        torch, _dev = torch_device()
        return torch.cat((rot, torch.stack((explained, surprise)), delta.reshape(-1),
                          mu.double().reshape(-1), ee.double().reshape(-1), slip.double().reshape(-1)))

    def _step_t(self, io) -> tuple:
        """Шаг поля одной записью → (что поле ждало, строка чтений); `io.args`: приор (2) · фокус (2) — система взгляда · идёт ли
        тело. Клетка не видящая или чьё набегание не знает держит прежнее `loom`; в чтении набегания у неё nan."""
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
        slip = self._slip_t(io.flum, io.fseen, rot, io.args)  # до впитывания светлоты
        cells = None if io.reader is None else self._ride(io, read, mu, rot, geo, delta)  # до впитывания слоя
        self._surface((io.fz, io.fseen, io.flum, io.fcol), rot, io.args, q)
        row = self._readings(rot, explained, surprise, delta, mu, ee, slip)
        if cells is None:
            return P, row, None
        return P, torch.cat((row, cells[0])), cells[1]

    def _saccade_t(self, io) -> tuple:
        """Шаг саккады одной записью: магно молчит, поле переносится на скачок ⊕ свой ход → (что ждало, ход клеток ⊕ строка
        соседа, края)."""
        torch, _dev = torch_device()
        t = io.args
        geo = self._geo_t(t[2:4])
        self.loom.copy_(self._carry(self.loom, t[:2], geo))  # набегание едет со своим содержимым
        P = self._transport(self.V, t[:2], geo, delta=self._flow_of(self.loom, geo))
        own_t = self._flow_of(self.loom, geo)
        _mu, _ee, A, _ex, _sp = self._residual(io.z, io.seen, P)
        cells = None
        if io.reader is not None:
            shape = tuple(io.z.shape[:2])
            cells = self._ride(io, torch.full(shape, float("nan"), dtype=torch.float64, device=io.z.device),
                               torch.zeros(shape, dtype=torch.float64, device=io.z.device), t[:2], geo, own_t)
        self.V.copy_(A)
        self._surface((io.fz, io.fseen, io.flum, io.fcol), t[:2], t, self.loom)
        row = own_t.reshape(-1).double()
        return (P, row, None) if cells is None else (P, torch.cat((row, cells[0])), cells[1])

    def _ride(self, io, q, mu, rot, geo, delta):
        """Седок записи (`reader`, путь тела): его буферы поле везёт своей картой шага, ему отдаётся только данные шага —
        сетка клеток, видимое, пара, слой мелких клеток, фокус, его входы, набегание и необъяснённое. → (строка, края)."""
        carried = [self._carry(h.double(), rot, geo, delta) for h in io.reader.held]
        step = SimpleNamespace(seen=io.seen, disp=io.disp, fuse=io.fuse, fz=io.fz, flum=io.flum, fseen=io.fseen,
                               foe=io.args[2:4], args=io.rargs)
        return io.reader.fn(self._dev(), step, q, mu, carried)

    def _recorded(self, sight, reader, rargs, saccade: bool, look, shapes) -> SimpleNamespace:
        """Запись мига (граф `house.device`) на σ источника и живость окна, с соседом `reader` и его `rargs`; `look` — взгляд в
        той же записи (`Eye.recorded_look`), иначе входы кладутся в буферы записи (`shapes` — моды крупных и мелких клеток).
        Разогрев поля не двигает; без видеокарты — шаг прямо."""
        from house.device import capture
        torch, dev = torch_device()
        lo, hi = _LADDER[0]
        w = None if saccade else self._window_grid(np.asarray(sight.seen, dtype=bool)[lo:hi].any(axis=1))
        key = ("saccade" if saccade else id(w), reader is not None, None if look is None else look.key)
        io = self._rec.get(key)  # взгляд в сторону видит иные кольца
        if io is not None:
            return io
        cuda = dev.type == "cuda"
        nr = 0 if rargs is None else len(rargs)
        law = self._saccade_t if saccade else self._step_t
        io = SimpleNamespace(win=w, reader=reader, look=look,
                             rargs=torch.zeros(nr, dtype=torch.float64, device=dev),
                             rhost=torch.zeros(nr, dtype=torch.float64, pin_memory=cuda),
                             args=torch.zeros(5, dtype=torch.float64, device=dev),
                             host=torch.zeros(5, dtype=torch.float64, pin_memory=cuda), out=None, graph=None)
        if look is None:
            zs, fs = shapes
            io.z = torch.zeros(zs, dtype=torch.complex64, device=dev)
            io.seen = torch.zeros(zs[:2], dtype=torch.bool, device=dev)
            io.fz = torch.zeros(fs, dtype=torch.complex64, device=dev)
            io.fseen = torch.zeros(fs[:2], dtype=torch.bool, device=dev)
            io.flum = torch.zeros(fs[:2], dtype=torch.float32, device=dev)
            io.fcol = torch.zeros(fs[:2], dtype=torch.complex64, device=dev)
            io.disp = torch.zeros(zs[:2], dtype=torch.float64, device=dev)
            io.fuse = torch.zeros(zs[:2], dtype=torch.float64, device=dev)
            io.body = law
        else:
            io.inp = torch.zeros(3, dtype=torch.float64, device=dev)
            io.ihost = torch.zeros(3, dtype=torch.float64, pin_memory=cuda)

            def body(io):
                # взгляд и шаг подряд на устройстве: прочитанное — сразу вход шага
                out = io.look.fn(io.inp)
                nan = complex(float("nan"), float("nan"))
                io.z, io.seen = out["z"].to(torch.complex64), out["seen"]
                io.fz, io.fseen, io.flum = out["fz"].to(torch.complex64), out["fseen"], out["flum"].to(torch.float32)
                io.fcol = (out["fcol"].to(torch.complex64) if out["fcol"] is not None else
                           torch.full(tuple(out["fseen"].shape), nan, dtype=torch.complex64, device=out["fseen"].device))
                if out["disp"] is not None:
                    io.disp, io.fuse = out["disp"].to(torch.float64), out["fuse"].to(torch.float64)
                else:
                    io.disp = torch.full(tuple(out["seen"].shape), float("nan"), dtype=torch.float64, device=out["seen"].device)
                    io.fuse = io.disp.clone()
                return law(io) + (out,)
            io.body = body
        self._rec[key] = io
        capture(io, io.body, (self.V, self.loom, self.tex, self.lum, self.col) + (() if reader is None else reader.held))
        return io

    @staticmethod
    def _pair_t(sight, shape) -> tuple:
        """Диспаритет и слияние пары (`Sight.dev`); без пары — nan."""
        torch, dev = torch_device()
        if sight.dev is not None and len(sight.dev) > 2 and sight.dev[2] is not None:
            return sight.dev[2].to(torch.float64), sight.dev[3].to(torch.float64)
        nan = torch.full(shape, float("nan"), dtype=torch.float64, device=dev)
        return nan, nan.clone()

    @staticmethod
    def _sight_t(sight) -> tuple:
        """Прямой взгляд (`Sight.dev`) на устройстве."""
        torch, dev = torch_device()
        if sight.dev is not None:
            z, seen = sight.dev[0], sight.dev[1]
        else:
            z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
            seen = torch.as_tensor(np.asarray(sight.seen, dtype=bool), device=dev)
        return z.to(torch.complex64), seen

    def step(self, sight, turn=None, eye=(0.0, 0.0), saccade: bool = False,
             forward=(0.0, 0.0), reader=None, rargs=None, look=None, verge: float = 0.0) -> dict:
        """Шаг мира раз на кадр: ход мира остатком → перенос → толчок остатком. `turn` ⊕ `eye` — поворот головы (None — прошлого
        шага) и глаза за кадр, рад (приор; крена нет); `saccade` — магно молчит (Burr, Morrone & Ross 1994); `forward` — куда идёт
        тело, рад, система головы (None — не идёт, набегание 0). → {shift — поворот мира в системе головы (свой поворот глаза
        вычтен), explained (nan — магно молчало), surprise, suppressed, cells — чтения соседа (строка, края) или None}."""
        torch, dev = torch_device()
        self._take_sig(sight)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        self._g0 = g
        zshape = (self._ecc.size, self._alpha.size, self._theta.size)
        if look is None:
            # взгляд, прочитанный вне записи мига (первый взгляд источника, проба): его входы кладутся в буферы записи
            z, seen = self._sight_t(sight)
            fine = self._fine_t(sight)
            pair = self._pair_t(sight, tuple(z.shape[:2]))
            zshape = tuple(z.shape)
        head = (float(turn[0]), float(turn[1])) if turn is not None else (-self._rot[0], -self._rot[1])
        ex, ey = float(eye[0]), float(eye[1])
        prior = (-(head[0] + ex), -(head[1] + ey))  # свой поворот — сдвиг содержимого с обратным знаком
        going = 0.0 if forward is None else 1.0  # набегает лишь на идущее тело
        foe = (0.0 - g[0], 0.0 - g[1]) if forward is None else (float(forward[0]) - g[0], float(forward[1]) - g[1])
        px, py = cell_dirs(self._ecc, self._alpha)
        vx, vy = px - foe[0], py - foe[1]
        n = np.hypot(vx, vy)
        at = n > 1e-12
        one = np.where(at, n, 1.0)
        self._u = (np.where(at, vx / one, np.cos(self._alpha)[None, :]), np.where(at, vy / one, np.sin(self._alpha)[None, :]))
        shape = (self._ecc.size, self._alpha.size)
        cells = shape[0] * shape[1]
        self._foe = foe
        if self.V is None or tuple(self.V.shape) != zshape:
            # поле рождается (или источник сменил сетку) пустым: первый шаг — шаг саккады, ничего не судивший
            self.V, self._rec = torch.zeros(zshape, dtype=torch.complex64, device=dev), {}
            self.loom = torch.zeros(zshape[:2], dtype=torch.float64, device=dev)
            self.tex = torch.zeros(self._dev().fine.shape + (int(zshape[2]),), dtype=torch.float32, device=dev)
            self.lum = torch.zeros(self._dev().fine.shape, dtype=torch.float32, device=dev)
            self.col = torch.zeros(self._dev().fine.shape, dtype=torch.complex64, device=dev)
            saccade = True
        io = self._recorded(sight, reader, rargs, bool(saccade), look,
                            None if look is not None else (zshape, tuple(fine[0].shape)))
        if look is None:
            io.z.copy_(z)
            io.seen.copy_(seen)
            io.fz.copy_(fine[0])
            io.fseen.copy_(fine[1])
            io.flum.copy_(fine[2])
            io.fcol.copy_(fine[3])
            io.disp.copy_(pair[0])
            io.fuse.copy_(pair[1])
        else:
            io.ihost.numpy()[:] = (g[0], g[1], float(verge))
            io.inp.copy_(io.ihost, non_blocking=True)
        io.host.numpy()[:] = (prior[0], prior[1], foe[0], foe[1], going)
        io.args.copy_(io.host, non_blocking=True)
        if reader is not None:
            io.rhost.numpy()[:] = rargs
            io.rargs.copy_(io.rhost, non_blocking=True)
        from house.device import replay
        res = replay(io)
        P, out, lines = res[:3]
        self.look_out = res[3] if look is not None else None
        got = out.cpu().numpy()  # одна передача назад
        if saccade:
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
        rot = (float(got[0]) + ex, float(got[1]) + ey)  # свой поворот глаза вычтен
        self._P0 = P
        self.n += 1
        self._rot, self._rot_g, self._d0 = rot, (float(got[0]), float(got[1])), got[4:4 + cells].reshape(shape)
        mu = got[4 + cells:4 + 2 * cells].reshape(shape)
        self._mu0 = mu
        self._e0 = got[4 + 2 * cells:4 + 3 * cells].reshape(shape)
        self.slip = got[4 + 3 * cells:]
        return {"shift": rot, "explained": float(got[2]), "surprise": float(got[3]),
                "suppressed": False, "cells": cells_out}

    # ── чтения наружу ──
    @property
    def unexplained(self) -> "np.ndarray | None":
        """(RINGS, SPOKES) необъяснённое последнего шага, 0…1 (саккада — нули); None — поле не шагало."""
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
    def width(self) -> np.ndarray:
        """(RINGS,) ширина кольца, рад."""
        return self._width

    @property
    def foe(self) -> tuple:
        """Фокус расширения шага, рад, система взгляда."""
        return self._foe

    # ── чтения в направлениях ──
    def residual(self) -> np.ndarray:
        """(RINGS, SPOKES) остаток последнего шага энергией клетки (`vision.colliculus`); саккада — нули."""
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
        """Поворот мира последнего шага в системе головы в направлениях `a` (k × 2, рад), без хода вперёд."""
        out = np.zeros_like(a)
        out[:, 0] += self._rot[0]
        out[:, 1] += self._rot[1]
        return out

    def held_shift(self, d0) -> np.ndarray:
        """Ход держимой точки за шаг, рад, система головы: поворот мира ⊕ `slip` (стабилизатор, а не набегание клетки)."""
        return self._turned(np.asarray(d0, dtype=float).reshape(1, 2))[0] + self.slip

    def shift_at(self, dirs) -> np.ndarray:
        """Ход мира в направлениях `dirs` (k × 2, рад, система головы) → поворот ⊕ ход вперёд держащей клетки; им едут метки и
        файлы."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        out = self._turned(a)
        if self._d0 is not None and a.shape[0]:
            ring, spoke = self._cells(a)
            d = self._d0[ring, spoke]
            out[:, 0] += d * self._u[0][ring, spoke]  # вдоль луча от фокуса
            out[:, 1] += d * self._u[1][ring, spoke]
        return out

    def moved(self, sight) -> "tuple | None":
        """Что сдвинулось само: МНК `flow` у каждой клетки против `_P0`, вес — необъяснённое в её биении → (dx, dy, вес, x, y),
        (RINGS, SPOKES) каждое, ход — рад за шаг, место — система головы; None — шага нет."""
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
        """Доля необъяснённого в направлениях `dirs` у держащей клетки; до первого шага — 1."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        if self._mu0 is None or a.shape[0] == 0:
            return np.ones(a.shape[0])
        ring, spoke = self._cells(a)
        return np.asarray(self._mu0, dtype=float)[ring, spoke]
