"""Внутренний глаз: стоячее поле — память о мире, которой у глаза нет (`Sight` считается заново каждый кадр). Поле стоит
там, где стоит сетчатка, — на ВЗГЛЯДЕ МИГА (один взгляд на миг, как у человека: MT/MST ретинотопны): свой поворот головы и
глаза (каналы ⊕ шея ⊕ копия команды глазу) и свой ход вперёд (отолиты ⊕ прожитый ход) входят приором, ход тела течёт от
фокуса расширения — оттуда, куда тело идёт, а не от центра взгляда; на саккаде магно молчит, и поле переносится на скачок
глаза (предсказательное переназначение). Карта одна, классов клеток два (`adapters.eye`): крупные (магно) — путь ДВИЖЕНИЯ,
мелкие (парво) — путь ФОРМЫ. Раз на кадр ход мира (поворот ⊕ ход клетки от фокуса) читается крупными клетками из биения во
времени остатком против предсказания; перенесённое им поле мод есть предсказание; толкает остаток, а не вход (где
предсказание право, клетка не шевелится); наверх идёт необъяснённое. Мелкие клетки ходом не держатся — фаза мелкой клетки
заворачивается на ходе мира за кадр, чей бы ход её ни предсказывал: их читает тело за миг (линии ближней земли — теменной коре,
`process.parietal`; вид ногам — `process.senses`). ДАЛЬНОСТЬ ПАРЫ поле держит вместе с содержимым (`R`): её везёт та же карта
сбора, ход её приближает, остаток пары поправляет; ею кормится ближнее пространство тела — теменная кора, что держит в системе
тела и то, что ушло из поля зрения. Всякое чтение поля есть ландшафт по своей степени свободы тела против предсказания,
осевший к вершине: поворот мира и ход тела. Крупные клетки тоже живут там, где их читают (на устройстве, рядом с картой): шаг
мира — одна запись на кадр (`adapters.device`), наружу едут лишь чтения — и в направлениях (`shift_at`, `unexplained_at`,
`residual`): ими живут метки осмотра и ландшафт взгляда (`process.saccade`) и файлы вещей. Потребительского поле не держит:
память актов взгляда — у взгляда, карта головы — у сетчатки (`adapters.eye.head_view`), вид за миг — у ног
(`process.senses.View`). Имени поле не знает. Законы — `docs/eye.md` §5.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from adapters.eye import TWO_PI, _BAND_EDGES, Form, _torch, cell_dirs, default_eye
from core.suppression_posterior import HALF_SATURATED

#: лестница чтения поворота — от крупных клеток к мелким, полосами самой сетчатки
_LADDER = ((_BAND_EDGES[2], _BAND_EDGES[3]), (_BAND_EDGES[1], _BAND_EDGES[2]), (_BAND_EDGES[0], _BAND_EDGES[1]))
#: узлов популяции ходов тела на полуось охвата (густо у нуля, где тело стоит и трогается): популяция голосует разом, и
#: вершина её ландшафта — парабола через пик и соседей; мерено 09-25 на `carla_live20` против оседания вершины с допуском в
#: тысячную разноса — при 24 та же вершина (p90 0.004 разноса, при ошибке хода против позы ~0.18), при 12 — p90 0.014
_LAND_N = 24
class InnerEye:
    """Стоячее поле в системе головы: моды крупных клеток прямого взгляда (второй разметки нет; фиксация читает поле своей
    сеткой через ту же карту сбора) ⊕ дальность пары, что едет с ними (`R`). Поле живёт там, где его читают (на устройстве,
    рядом с картой): шаг мира — одна запись на кадр (`_recorded`), и наружу едут лишь чтения — поворот, ход тела, объяснённое,
    радиальный ход, необъяснённое и остаток клеток; ими живут метки осмотра, файлы вещей и ландшафт взгляда; дальностью
    кормится ближнее пространство тела (`process.parietal`)."""

    __slots__ = ("eye", "V", "n", "_ecc", "_alpha", "_width", "_theta", "_sig", "_c", "_rec",
                 "_mu0", "_e0", "_g0", "_rot", "_roll", "_d0", "_u", "_adv", "_area", "_P0", "R")

    def __init__(self, eye=None):
        self.eye = eye if eye is not None else default_eye()
        sp = self.eye.spokes
        self.V = None                                             # что поле держит = предсказание — на устройстве, с первого взгляда
        self.R = None                                             # дальность пары, что едет с ним, разносов по лучу (`nan` — не знает)
        self.n = 0                                                # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye._alpha, dtype=float)
        self._width = np.diff(np.asarray(self.eye._ang[1], dtype=float))
        _edge = np.asarray(self.eye._ang[1], dtype=float)
        self._area = 2.0 * np.pi * (np.cos(_edge[:-1]) - np.cos(_edge[1:])) / float(sp)   # телесный угол клетки
        self._theta = np.asarray(self.eye._theta, dtype=float)
        self._sig = None                                          # σ клетки, рад — с первого взгляда
        self._c = None                                            # геометрия поля на устройстве — на σ источника
        self._rec = {}                                            # записанные шаги поля — на окно поворота (σ и фокус источника)
        self._mu0 = None                                          # необъяснённое последнего шага мира, на клетку
        self._e0 = None                                           # остаток последнего шага мира, энергией клетки
        self._g0 = (0.0, 0.0)                                     # куда смотрел взгляд этого шага (рад, система головы)
        self._rot = (0.0, 0.0)                                    # поворот мира прошлого шага в системе головы — приор следующего
        self._roll = 0.0                                          # крен головы за прошлый шаг, рад (наклон шеи): им вращалось содержимое
        self._d0 = None                                           # ход вперёд этого шага на клетках-целях (от фокуса расширения)
        self._u = None                                            # направление хода от фокуса у клеток этого взгляда (x, y)
        self._adv = float("nan")                                  # ход тела, прочитанный прошлым шагом, разносов — приор без тела
        self._P0 = None                                           # что поле ждало на этом шаге (перенос прошлого) — на устройстве

    # ── несущая клетки — у глаза, а не из ширины кольца ───────────
    def _take_sig(self, sight) -> None:
        """Взять σ каждого кольца на этом источнике, рад — раз на источник (его фокус): несущая клетки — `π/σ` её габора
        (`Eye._kernels`), и σ задаёт глаз на источнике (в фовее её зажимает пиксель, `_SIGMA_MIN`), а не ширина кольца. В
        углах σ клетки от взгляда не зависит — клетка сетчатки та же, куда бы глаз ни смотрел (у взгляда в сторону пиксельный
        след кольца растянут перспективой ровно во столько, во сколько там больше пикселей на радиан): берётся у первого
        взгляда источника (⊗ заново на каждом взгляде: σ колец дрожал с поворотом глаза, и поле пересобиралось каждый миг).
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
        torch, dev = _torch()

        def t(a, dt):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        f32, f64 = torch.float32, torch.float64
        k = self._k()
        q = np.linspace(0.0, 1.0, _LAND_N + 1) ** 2               # популяция ходов на охват: густо у нуля, реже к охвату
        self._c = SimpleNamespace(
            ecc32=t(self._ecc, f32), ecc64=t(self._ecc, f64), alpha64=t(self._alpha, f64),
            cos_al32=t(np.cos(self._alpha), f32), sin_al32=t(np.sin(self._alpha), f32),
            cos_al64=t(np.cos(self._alpha)[None, :], f64), sin_al64=t(np.sin(self._alpha)[None, :], f64),
            px64=t(self._ecc[:, None] * np.cos(self._alpha)[None, :], f64),
            py64=t(self._ecc[:, None] * np.sin(self._alpha)[None, :], f64),
            width32=t(self._width, f32), width64=t(self._width, f64), theta64=t(self._theta, f64),
            cos_th32=t(np.cos(self._theta), f32), sin_th32=t(np.sin(self._theta), f32),
            cos_th64=t(np.cos(self._theta), f64), sin_th64=t(np.sin(self._theta), f64),
            k32=t(k, f32), k64=t(k, f64), area64=t(self._area, f64),
            pop=t(np.concatenate((-q[:0:-1], q)), f64), win={}, acuity=None)
        return self._c

    def _geo_t(self, foe, pivot, roll) -> SimpleNamespace:
        """ГЕОМЕТРИЯ ШАГА на устройстве — где клетки взгляда стоят против хода тела. Сетчатка стоит там, куда смотрит глаз, а
        тело идёт туда, куда идёт: ход вперёд течёт от ФОКУСА РАСШИРЕНИЯ (`foe` — куда идёт тело, в системе взгляда; Gibson 1950)
        вдоль луча от него через клетку, а не по спице взгляда; крен головы вращает содержимое вокруг оси ГОЛОВЫ (`pivot` — она
        в системе взгляда). У взгляда по оси головы без шеи обе точки — центр сетчатки, и это прежние спицы. Плоскость углов —
        тот же закон, каким поле везёт поворот. → (положения клеток после крена px · py, направление хода от фокуса там ux · uy
        и угол от фокуса psi; направление хода у клеток до крена u0x · u0y — им читается ход клетки; фокус fx · fy; во сколько
        раз луч клетки длиннее глубины по оси камеры, `ray`: пара меряет глубину `f·B/d` по оси, а ход уносит точку по лучу)."""
        torch, _dev = _torch()
        c = self._dev()
        cr, sr = torch.cos(roll), torch.sin(roll)
        qx, qy = c.px64 - pivot[0], c.py64 - pivot[1]
        px, py = pivot[0] + qx * cr + qy * sr, pivot[1] - qx * sr + qy * cr      # содержимое повёрнуто на −крен вокруг оси головы

        def away(x, y):
            vx, vy = x - foe[0], y - foe[1]
            psi = torch.hypot(vx, vy)
            at = psi > 1e-12                          # клетка в самом фокусе не течёт — ей направление её спицы
            one = torch.where(at, psi, torch.ones_like(psi))
            return (torch.where(at, vx / one, c.cos_al64.expand_as(vx)), torch.where(at, vy / one, c.sin_al64.expand_as(vy)),
                    psi)
        ux, uy, psi = away(px, py)
        u0x, u0y, _psi0 = away(c.px64, c.py64)
        # направление клетки в системе головы — её место на сетчатке ⊕ взгляд (ось головы в системе взгляда — `pivot`)
        ray = torch.sqrt(1.0 + torch.tan(c.px64 - pivot[0]) ** 2 + torch.tan(c.py64 - pivot[1]) ** 2)
        return SimpleNamespace(px=px, py=py, ux=ux, uy=uy, psi=psi, u0x=u0x, u0y=u0y, fx=foe[0], fy=foe[1], ray=ray)

    def _own_flow(self, disp, seen, geo, ahead):
        """СВОЙ ХОД ВПЕРЁД — В ПРИОР (MST: зрительный поток складывается с вестибулярным сигналом хода и копией команды —
        Gu, Angelaki & DeAngelis 2008): тело знает свой ход за шаг (`ahead`, разносов глаз; отолиты ⊕ прожитый ход), и парная
        клетка ждёт, что её содержимое уйдёт от фокуса расширения на `ψ − atan2(R·sinψ, R·cosψ + a)` при дальности пары `R`.
        Лестница поворота читает только остаток: у взгляда в сторону (фокус далеко от центра сетчатки) поток хода вперёд
        однороден по всей сетчатке, и без этого лестница читала его поворотом (09-27, запись кольца, взгляд на 39° в сторону:
        поворот +0.22° за шаг лишних при истинных 0.72°). Клетка без пары ждёт ноль. → (RINGS, SPOKES), рад."""
        torch, _dev = _torch()
        d = torch.abs(disp)
        ok = seen & torch.isfinite(d)                                             # тоньше предела пары клетка молчит (глаз)
        R = geo.ray / torch.where(ok, d, torch.ones_like(d))                        # по лучу, разносов глаз
        src = torch.atan2(R * torch.sin(geo.psi), R * torch.cos(geo.psi) + ahead)
        return torch.where(ok, geo.psi - src, torch.zeros_like(src))

    # ── карта сбора — одна для хода мира, хода тела и чтения фиксацией ─────────────────────────
    def _shift_map(self, d, geo, delta=None, rows=None):
        """Откуда каждая клетка берёт содержимое при сдвиге содержимого на `d`, рад, ⊕ ходе вперёд `delta` (RINGS, SPOKES) —
        своём у клетки, вдоль луча от фокуса расширения, ⊕ крене головы вокруг её оси (`geo` — геометрия шага, `_geo_t`);
        `rows` — только эта полоса колец → (кольца, спицы, комплексный вес, вес без несущей), см. `_gather_at`. Ориентации клеток крен не
        переставляет: при наклоне головы в градусы полоса ориентации (±11°) его держит.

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
        мира (`_shift_map`) и кандидатов хода тела (`_advance_land`); сбор считает во float32."""
        torch, _dev = _torch()
        c = self._dev()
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
        inside = (ecc_s <= ex[-1])[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * c.cos_al32[spokes]                # промах точки мимо центра каждого соседа
        dy = sy[..., None] - e_nb * c.sin_al32[spokes]
        # поправка фазы несущей источника (закон измерен): `k·(−ε_x·cosθ + ε_y·sinθ)`, k = π/σ источника; знак по x
        # обратен наивному (сбор «откуда берёт» переворачивает разности), по y прямой (ядро считает y вниз, поле — вверх)
        phase = c.k32[rings][..., None] * (dy[..., None] * c.sin_th32 - dx[..., None] * c.cos_th32)
        # вес по согласию масштабов — отношение ширин колец источника и цели: грубое в тонкое целиком раздувает остаток
        w_nb = c.width32[rings]
        wid = width.to(torch.float32)[..., None]
        w = torch.minimum(w_nb, wid) / torch.maximum(w_nb, wid) * bw * inside
        return rings, spokes, torch.complex(torch.cos(phase), torch.sin(phase)) * w[..., None], w

    def _transport(self, F, d, geo, delta=None, rows=None):
        """`F`, собранное после сдвига содержимого на `d` ⊕ хода `delta` ⊕ крена (`geo`), — утверждение о том, что увидит
        сетчатка; `rows` — только эта полоса колец (лестница поворота), соседи из всего `F`."""
        ring, spoke, rw, _w = self._shift_map(d, geo, delta, rows)
        return (F[ring, spoke] * rw).sum(dim=-2)

    # ── ход мира, прочитанный из самого поля ────────────────────────────────────────────
    def flow(self, z, against, k):
        """Поворот из биения во времени: `z` против `against` полосы колец с несущими `k` → ((δx, δy), уверенность). Сдвиг
        поворачивает фазу клетки на `k·(δx·cosθ − δy·sinθ)`, k = π/σ; восемь ориентаций дают обе неизвестные взвешенным
        МНК замкнутой формой (вес — модуль биения). Нечего читать — нуль."""
        torch, _dev = _torch()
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
        return torch.where(ok, dxy, torch.zeros_like(dxy)), amp.mean()

    def _radial(self, z, against, geo):
        """Ход вперёд на клетку (RINGS, SPOKES): остаток биения `z` против предсказания `against` вдоль луча от фокуса
        расширения через клетку (`geo.u0x · u0y`) — сдвиг δ в направлении β поворачивает фазу на `k·δ·cos(β + θ)`, одна
        неизвестная на восемь ориентаций, тот же взвешенный МНК. Край, идущий вдоль луча хода, хода не несёт (апертура), и он
        ему не нужен."""
        torch, _dev = _torch()
        c = self._dev()
        b = z * torch.conj(against)
        amp, ph = torch.abs(b).double(), torch.angle(b).double()
        a = c.k64[:, None, None] * (geo.u0x[..., None] * c.cos_th64 - geo.u0y[..., None] * c.sin_th64)
        num, den = (amp * a * ph).sum(2), (amp * a * a).sum(2)
        ok = den > 1e-12
        return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))

    def _window_grid(self, live) -> SimpleNamespace:
        """Кандидаты окна поворота (`_window`) — от σ крупнейшей и мельчайшей живой клетки полосы (живые — кольца, которые
        источник видит: у источника без широкой камеры внешнее кольцо слепо); раз на σ и живость."""
        torch, dev = _torch()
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
        torch, _dev = _torch()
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
        """Ход мира за кадр, прочитанный остатком → (поворот (2,), ход вперёд на клетку (RINGS, SPOKES)). Поворот находится в
        окне приора (`_window`) и дочитывается лестницей полос от крупных клеток к мелким, каждая ступень против накопленного
        предсказания. Крен головы не читается — его объявляет тело (проприоцепция шеи), и перенос вращает содержимое на него
        при всяком кандидате (`geo`); свой ход вперёд (`own`, `_own_flow`) везётся при всяком кандидате поворота. Ход клетки
        вдоль луча от фокуса дочитывается сверх своего хода, против предсказания поворота, без памяти: дочитывание глубже σ
        ищет содержимое, а не ход, и объясняло бы переносом смену вещи."""
        c = self._dev()
        rot = self._window(z, start, geo, w, own)
        for rows in _LADDER:
            lo, hi = rows
            r, _conf = self.flow(z[lo:hi], self._transport(self.V, rot, geo, delta=own, rows=rows), c.k64[lo:hi])
            rot = rot + r
        return rot, own + self._radial(z, self._transport(self.V, rot, geo, delta=own), geo)

    # ── ход тела вперёд — как у пчелы: радиальный ход ⊕ дальность, заработанная парой ─────────
    def _advance_land(self, z, disp, seen, rot, geo):
        """Ландшафт хода тела вперёд за этот кадр → (голос парных клеток за кандидатов хода `a` (разносов глаз), сколько
        клеток парны). Кандидат везёт поле тем же законом сбора, что ход мира: до шага содержимое парной клетки было на луче
        от фокуса расширения ближе к нему — `atan2(R·sinψ, R·cosψ + a)` при дальности пары `R = 1/|d|` (диспаритет — тангенс
        угла) и угле клетки от фокуса ψ (`geo`: куда идёт тело, в системе взгляда); голос клетки — согласие её вида с
        предсказанием поля при этом кандидате (косинус мод при её энергии: судит фаза, не громкость). Диспаритет тоньше предела
        пары (полпикселя источника) глаз не отдаёт — такие клетки молчат."""
        torch, _dev = _torch()
        c = self._dev()
        d = torch.abs(disp)
        ok = seen & torch.isfinite(d)
        # дальность по лучу, разносов глаз: пара меряет глубину по оси камеры (`B/d`), луч клетки длиннее её в `ray` раз
        #   (⊗ глубина вместо луча до 09-27: у клетки на 40° от оси поток хода завышен в 1.3 раза)
        R = geo.ray / torch.where(ok, d, torch.ones_like(d))
        ys, xs = R * torch.sin(geo.psi), R * torch.cos(geo.psi)                 # поперёк хода и вдоль него — от фокуса
        wd = c.width64[:, None].expand_as(R)
        okf = ok.to(torch.float64)

        def land(a):
            # ландшафт скошен сбором: пик стоит на +0.30 разноса за шаг ОДНОРОДНО по скоростям и поворотам (мерено 09-16,
            #   3174 кадра: +0.34 · +0.24 · +0.31 по полосам скорости, 1.06…1.16 по поворотам) — уровень пути 1.10, который
            #   судья не судит (абсолют несёт масштаб оценщика). ⊗ Сравнение в обе стороны (⊕ вид, перенесённый назад к
            #   полю) снимало уровень до 1.03, но вносило зависимость от скорости: +0.24 разноса на 3…5 м/с против +0.04
            #   на 7…9 — судья ③ хуже, `vision_memory` 5/6 → 3/6. Отношение важнее абсолюта.
            src = torch.atan2(ys[None], xs[None] + a[:, None, None])             # угол от фокуса, где было содержимое до шага
            ring, spoke, rw, _w = self._gather_at(geo.fx + src * geo.ux - rot[0], geo.fy + src * geo.uy - rot[1], wd)
            P = (self.V[ring, spoke] * rw).sum(dim=-2)                            # (канд., кольца, спицы, ор.)
            agree = (z[None] * torch.conj(P)).sum(dim=-1).real
            nrm = torch.clamp(torch.sqrt((P.real * P.real + P.imag * P.imag).sum(dim=-1)), min=1e-12)
            return ((agree / nrm).double() * okf).sum(dim=(1, 2))

        return land, ok.sum()

    def _advance(self, z, disp, seen, rot, reach, geo):
        """Ход тела вперёд за этот кадр, разносов его глаз, — вершиной ландшафта (`_advance_land`): его спрашивает популяция
        ходов по охвату `reach` (сколько тело может пройти за шаг), густо у нуля, — вся разом; ход — вершина параболы через
        пик популяции и его соседей (сетка неравномерна — парабола по трём точкам); пик на краю или без горба — сам пик.
        Приора и калитки нет. Метров здесь нет — путь из разносов делает тело. `nan` — парных клеток меньше кольца или охват
        не дан. Отвергнутые формы — `planning/rejected.md`."""
        torch, _dev = _torch()
        land, paired = self._advance_land(z, disp, seen, rot, geo)
        x = reach * self._dev().pop
        y = land(x)
        n = x.numel()
        j = torch.argmax(y).reshape(1)                           # индекс — тензором из одного числа (`_window`)
        jm, jp = torch.clamp(j - 1, min=0), torch.clamp(j + 1, max=n - 1)
        x0, x1, x2, y0, y1, y2 = x[jm], x[j], x[jp], y[jm], y[j], y[jp]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        den = torch.where(den == 0.0, torch.ones_like(den), den)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        hump = (a < 0.0) & (j > 0) & (j < n - 1)
        top = torch.where(hump, torch.minimum(torch.maximum(-b / (2.0 * torch.where(hump, a, -torch.ones_like(a))), x0), x2),
                          x1).reshape(())
        return torch.where((paired >= self._alpha.size) & (reach > 0.0), top, torch.full_like(top, float("nan")))

    # ── дальность, которую держит поле ─────────
    def _range(self, disp, seen, geo, d, delta, ahead, mu):
        """ДАЛЬНОСТЬ ЕДЕТ С СОДЕРЖИМЫМ: пара клетки — свойство того, что клетка держит, и поле держит её с ним (MT/MST несут
        диспаритет вместе с движением). Дальность по лучу (разносов глаз) везёт та же карта сбора, что моды
        (поворот мира `d` ⊕ ход клетки `delta` ⊕ крен, `geo`), средним соседей-источников, и ход приближает её, как неподвижную
        точку: у парных клеток — свой ход вперёд `ahead` (разносов; источник на `R_s` на луче под углом ψ от фокуса расширения
        становится `√(R_s² − a²·sin²ψ) − a·cosψ`, прошедшее мимо — `nan`), у непарных — прочитанный ход клетки: расстояние от
        линии хода держится, `R_s·sin(ψ − δ) / sin ψ`. Впитывается законом мод: где пара клетку читает, перенесённое
        толкает остаток пары долей необъяснённого `μ` — объяснённое держит свою дальность, новое берёт прочитанную (у стоящего,
        которое грубая пара видит не каждый миг, дальность держится, пока держится его вид); где не читает — клетка держит, пока
        её содержимое по большей части своё (`μ` ниже половины), иначе дальность ушла с содержимым. → (RINGS, SPOKES), разносов
        по лучу; `nan` — не знает; ею кормится ближнее пространство тела (`process.parietal`). ⊗ Растворить в ней ближнее
        пространство (09-28): ретинотопное поле не держит дальности того, что ушло из пары (моно-периферия широкой камеры) или
        в грубые клетки, когда взгляд ушёл, — бока пропали (p90 0.002 против 0.07), свободная дальность у тела, живущего запись,
        — 12% тиков против 50%."""
        torch, _dev = _torch()
        ring, spoke, _rw, w = self._shift_map(d, geo, delta)
        src = self.R[ring, spoke]
        ok = torch.isfinite(src) & (w > 0.0)
        ww = torch.where(ok, w.double(), torch.zeros_like(src))
        tot = ww.sum(dim=-1)
        some = tot > 0.0
        Rs = torch.where(some, (ww * torch.where(ok, src, torch.zeros_like(src))).sum(dim=-1)
                         / torch.where(some, tot, torch.ones_like(tot)), torch.full_like(tot, float("nan")))
        m = mu.double()
        dd = torch.abs(disp)
        read = seen & torch.isfinite(dd)                                 # тоньше предела пары клетка молчит (глаз)
        # где пара читает, свой ход вёз содержимое (`_own_flow`) — он и приближает дальность; где не читает, содержимое ехало
        #   тем ходом, что поле прочло (`delta`), и неподвижная точка держит своё расстояние от линии хода: `R·sin ψ` до шага и
        #   после одно. ⊗ Приближать своим ходом везде (09-28, первый прогон): где сбор своего хода не знал, содержимое им не
        #   ехало, а дальность сжималась — ложное стоящее у капота, свободная дальность 0.1…0.8 м на записи кольца
        sp = torch.sin(geo.psi)
        s2 = Rs * Rs - (ahead * sp) ** 2
        Rt = torch.sqrt(torch.clamp(s2, min=0.0)) - ahead * torch.cos(geo.psi)
        side = sp.abs() > 1e-6
        Rl = torch.where(side, Rs * torch.sin(geo.psi - delta) / torch.where(side, sp, torch.ones_like(sp)), Rs)
        Rp = torch.where(read, torch.where((s2 > 0.0) & (Rt > 0.0), Rt, torch.full_like(Rt, float("nan"))),
                         torch.where(Rl > 0.0, Rl, torch.full_like(Rl, float("nan"))))
        Rm = geo.ray / torch.where(read, dd, torch.ones_like(dd))         # по лучу — как у своего хода (`_own_flow`)
        took = torch.where(torch.isfinite(Rp), Rp + m * (Rm - Rp), Rm)
        held = torch.where(m < HALF_SATURATED, Rp, torch.full_like(Rp, float("nan")))
        return torch.where(read, took, held)

    # ── остаток при взгляде ─────────
    def _residual(self, z, seen, P):
        """Остаток шага мира → (необъяснённое на клетку μ, остаток на клетку энергией, впитанное поле, доля объяснённого,
        неожиданность)."""
        torch, _dev = _torch()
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
    def _readings(rot, explained, surprise, moved, delta, mu, ee):
        """Чтения шага одной строкой — то, что едет наружу: поворот · объяснённое · неожиданность · ход тела · радиальный ход
        · необъяснённое · остаток клеток."""
        torch, _dev = _torch()
        return torch.cat((rot, torch.stack((explained, surprise, moved)), delta.reshape(-1), mu.double().reshape(-1),
                          ee.double().reshape(-1)))

    def _step_t(self, io) -> tuple:
        """Шаг поля на устройстве — одна запись на кадр (`_recorded`): геометрия шага (фокус расширения, ось головы, крен),
        ход мира окном и лестницей, ход клетки от фокуса, ход тела, перенос, остаток, впитывание мод и дальности → (что поле
        ждало, строка чтений). `io.args`: приор поворота (2) · крен · охват · фокус расширения (2) · ось головы (2) — в системе взгляда ·
        свой ход вперёд за шаг, разносов."""
        prior, roll, reach = io.args[:2], io.args[2], io.args[3]
        geo = self._geo_t(io.args[4:6], io.args[6:8], roll)
        own = self._own_flow(io.disp, io.seen, geo, io.args[8])
        rot, delta = self._motion(io.z, prior, geo, io.win, own)
        moved = self._advance(io.z, io.disp, io.seen, rot, reach, geo)
        P = self._transport(self.V, rot, geo, delta=delta)
        mu, ee, A, explained, surprise = self._residual(io.z, io.seen, P)
        self.V.copy_(A)
        self.R.copy_(self._range(io.disp, io.seen, geo, rot, delta, io.args[8], mu))
        return P, self._readings(rot, explained, surprise, moved, delta, mu, ee)

    def _recorded(self, sight, z, seen, disp) -> SimpleNamespace:
        """Шаг поля записан (граф устройства, `adapters.device`) — на σ источника, живость окна и фокус: входы кадра кладутся в
        буферы записи, запись повторяется, назад едет одна строка чтений. Разогрев поля не двигает. Без видеокарты — тот же шаг
        прямо."""
        from adapters.device import capture
        torch, dev = _torch()
        lo, hi = _LADDER[0]
        w = self._window_grid(np.asarray(sight.seen, dtype=bool)[lo:hi].any(axis=1))
        io = self._rec.get(id(w))                                 # запись на окно: взгляд в сторону видит иные кольца
        if io is not None:
            return io
        cuda = dev.type == "cuda"
        io = SimpleNamespace(z=z.clone(), seen=seen.clone(), disp=disp.clone(), win=w,
                             args=torch.zeros(9, dtype=torch.float64, device=dev),
                             host=torch.zeros(9, dtype=torch.float64, pin_memory=cuda), out=None, graph=None, body=self._step_t)
        self._rec[id(w)] = io
        capture(io, self._step_t, (self.V, self.R))
        return io

    @staticmethod
    def _sight_t(sight) -> tuple:
        """Прямой взгляд там, где его читали (`Sight.dev`: моды, видит ли клетка, диспаритет); у взгляда, собранного не
        глазом, — одна передача туда. Без пары диспаритет — `nan`."""
        torch, dev = _torch()
        if sight.dev is not None:
            z, seen, disp = sight.dev
        else:
            z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
            seen = torch.as_tensor(np.asarray(sight.seen, dtype=bool), device=dev)
            disp = None if not sight.paired else torch.as_tensor(np.asarray(sight.disparity, dtype=float), device=dev)
        if disp is None:
            disp = torch.full(tuple(seen.shape), float("nan"), dtype=torch.float64, device=dev)
        return z.to(torch.complex64), seen, disp.to(torch.float64)

    def step(self, sight, turn=None, reach=None, dt: float = 0.0, roll: float = 0.0, eye=(0.0, 0.0), saccade: bool = False,
             forward=(0.0, 0.0), ahead=None) -> dict:
        """Шаг мира, раз на кадр ВЗГЛЯДОМ МИГА (сетчатка там, куда смотрит глаз): прочесть ход мира остатком → перенести →
        сравнить → толкнуть остатком → отдать наверх необъяснённое. Поле шагает там, где живёт (`_recorded`); назад едут
        чтения; им в направлениях (`shift_at`, `unexplained_at`) едут метки осмотра и файлы вещей.

        `turn` — поворот ГОЛОВЫ за кадр, рад (каналы тела ⊕ шея ⊕ кивок; без него — поворот прошлого шага); `eye` — поворот
        ГЛАЗА в голове за кадр, рад (копия команды: встречный поворот, слежение, поправки посадки) — вместе они приор хода мира
        на сетчатке. `saccade` — глаз прыгнул (акт взгляда дальше фовеи): МАГНО МОЛЧИТ — поле берёт взгляд заново, хода мира
        этот шаг не читает и неожиданности не знает (Burr, Morrone & Ross 1994: при саккаде подавлен именно магно-путь;
        перенос на скачок подменил бы фовею грубой периферией). `forward` — куда идёт тело в системе головы, рад (−шея ⊕ кивок):
        фокус расширения хода; ось головы — там, куда крен вращает содержимое; `ahead` — свой ход вперёд за шаг, разносов глаз
        (отолиты ⊕ прожитый ход тела; без него — ход, прочитанный прошлым шагом): его поток везётся приором. `reach` — сколько
        тело может пройти за кадр, разносов глаз; `roll` — насколько голова наклонилась за шаг; `dt` — секунд мира с прошлого шага. → {`shift` — поворот
        мира в системе ГОЛОВЫ (свой поворот глаза вычтен); `act_residual` — сколько лестница дочитала сверх объявленного
        `turn`; `explained` — доля объяснённого (`nan` — магно молчало); `surprise`; `advance` — ход тела за кадр, разносов;
        `suppressed` — магно молчало}. Дальность пары едет с содержимым (`R`, `_range`): ею кормится ближнее пространство тела
        (`process.parietal`)."""
        torch, dev = _torch()
        self._take_sig(sight)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        self._g0 = g
        z, seen, disp = self._sight_t(sight)
        head = (float(turn[0]), float(turn[1])) if turn is not None else (-self._rot[0], -self._rot[1])
        ex, ey = float(eye[0]), float(eye[1])
        prior = (-(head[0] + ex), -(head[1] + ey))            # свой поворот — сдвиг содержимого с обратным знаком
        foe = (float(forward[0]) - g[0], float(forward[1]) - g[1])
        # направление хода от фокуса у клеток этого взгляда — им едут метки и файлы (`shift_at`)
        px, py = cell_dirs(self._ecc, self._alpha)
        vx, vy = px - foe[0], py - foe[1]
        n = np.hypot(vx, vy)
        at = n > 1e-12
        one = np.where(at, n, 1.0)
        self._u = (np.where(at, vx / one, np.cos(self._alpha)[None, :]), np.where(at, vy / one, np.sin(self._alpha)[None, :]))
        shape = (self._ecc.size, self._alpha.size)
        cells = shape[0] * shape[1]
        own = float(ahead) if ahead is not None and ahead == ahead else (self._adv if self._adv == self._adv else 0.0)
        if self.n == 0 or saccade:
            # САККАДА: ПРЕДСКАЗАТЕЛЬНОЕ ПЕРЕНАЗНАЧЕНИЕ (Duhamel, Colby & Goldberg 1992) — копия команды переносит поле на скачок
            #   глаза ⊕ свой ход, и оно ждёт то, что глаз увидит; магно при этом молчит (хода не читает, неожиданности не знает).
            #   Где перенесённое клетку не держит (грубое в тонкое — вес согласия масштабов, из-за края поля), взгляд впитывается
            #   как новое, и остаток там — ландшафту. ⊗ Поле заново на каждой саккаде (09-27, до переназначения): остатком было
            #   всё, что видно, и взгляд тянуло куда попало — на 40° от пути (p50)
            if self.V is None or tuple(self.V.shape) != tuple(z.shape):
                self.V, self._rec = torch.zeros_like(z), {}
                self.R = torch.full(tuple(z.shape[:2]), float("nan"), dtype=torch.float64, device=dev)
            t = torch.as_tensor(np.array([prior[0], prior[1], float(roll), foe[0], foe[1], -g[0], -g[1], own]),
                                dtype=torch.float64, device=dev)
            geo = self._geo_t(t[3:5], t[5:7], t[2])
            if self.n == 0:
                P = torch.zeros_like(z)
                own_t = torch.zeros(shape, dtype=torch.float64, device=dev)
            else:
                own_t = self._own_flow(disp, seen, geo, t[7])
                P = self._transport(self.V, t[:2], geo, delta=own_t)
            _mu, ee, A, _ex, _sp = self._residual(z, seen, P)
            self.V.copy_(A)
            self.R.copy_(self._range(disp, seen, geo, t[:2], own_t, t[7], _mu))   # у первого взгляда — прочитанная парой
            self._P0 = P
            self.n += 1
            self._rot, self._roll = (prior[0] + ex, prior[1] + ey), float(roll)
            self._d0, mu = own_t.cpu().numpy(), np.zeros(shape)    # ничего не судилось: метки и файлы не тают остатком
            self._e0 = ee.double().cpu().numpy()
            self._mu0 = mu
            return {"shift": self._rot, "act_residual": None, "explained": float("nan"), "surprise": 0.0,
                    "advance": float("nan"), "suppressed": True}
        io = self._recorded(sight, z, seen, disp)
        io.z.copy_(z)
        io.seen.copy_(seen)
        io.disp.copy_(disp)
        io.host.numpy()[:] = (prior[0], prior[1], float(roll), float(reach) if reach is not None and reach > 0.0 else -1.0,
                              foe[0], foe[1], -g[0], -g[1], own)
        io.args.copy_(io.host, non_blocking=True)
        from adapters.device import replay
        P, out = replay(io)
        got = out.cpu().numpy()                                  # одна передача назад — чтения шага
        rot = (float(got[0]) + ex, float(got[1]) + ey)           # поворот мира в системе головы: свой поворот глаза вычтен
        act_res = float(np.hypot(rot[0] + head[0], rot[1] + head[1])) if turn is not None else None
        self._P0 = P
        self.n += 1
        self._rot, self._d0, self._roll = rot, got[5:5 + cells].reshape(shape), float(roll)
        mu = got[5 + cells:5 + 2 * cells].reshape(shape)
        self._mu0 = mu
        self._e0 = got[5 + 2 * cells:].reshape(shape)
        self._adv = float(got[4])
        return {"shift": rot, "act_residual": act_res, "explained": float(got[2]), "surprise": float(got[3]),
                "advance": float(got[4]), "suppressed": False}

    # ── чтения поля в направлениях — им едут метки осмотра взгляда и файлы вещей ────────────────────
    def residual(self) -> np.ndarray:
        """(RINGS, SPOKES) — остаток последнего шага мира энергией клетки (чего поле здесь не объяснило) — ландшафту взгляда
        (`process.saccade.saccade_field`)."""
        return self._e0

    def _cells(self, dirs) -> tuple:
        """Клетки головы, держащие направления `dirs` (k × 2, рад) → (кольца, спицы)."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        ex, ey = a[:, 0] - self._g0[0], a[:, 1] - self._g0[1]
        ring = np.abs(np.hypot(ex, ey)[:, None] - self._ecc[None, :]).argmin(axis=1)
        spoke = np.abs((((np.arctan2(ey, ex) % TWO_PI)[:, None] - self._alpha[None, :] + np.pi) % TWO_PI)
                       - np.pi).argmin(axis=1)
        return ring, spoke

    def shift_at(self, dirs) -> np.ndarray:
        """Ход мира последнего шага в направлениях `dirs` (k × 2, рад, система головы) → (k × 2): поворот мира в системе головы
        ⊕ крен ⊕ ход вперёд клетки взгляда, что держит направление. Им едут метки осмотра, файлы вещей (`adapters/thing_field`)
        и точка, за которой следит взгляд."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        out = np.zeros_like(a)
        out[:, 0] += self._rot[0]
        out[:, 1] += self._rot[1]
        if self._roll != 0.0:                                          # крен головы вращает содержимое вокруг её оси
            cr, sr = np.cos(self._roll), np.sin(self._roll)
            out[:, 0] += a[:, 0] * (cr - 1.0) - a[:, 1] * sr
            out[:, 1] += a[:, 0] * sr + a[:, 1] * (cr - 1.0)
        if self._d0 is not None and a.shape[0]:
            ring, spoke = self._cells(a)
            d = self._d0[ring, spoke]
            out[:, 0] += d * self._u[0][ring, spoke]                 # ход вперёд — вдоль луча от фокуса расширения
            out[:, 1] += d * self._u[1][ring, spoke]
        return out

    def unexplained_at(self, dirs) -> np.ndarray:
        """Доля необъяснённого последнего шага мира в направлениях `dirs` (k × 2, рад) — у клетки, что держит
        направление (так тают метки осмотра и файлы вещей). До первого шага — единица."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        if self._mu0 is None or a.shape[0] == 0:
            return np.ones(a.shape[0])
        ring, spoke = self._cells(a)
        return np.asarray(self._mu0, dtype=float)[ring, spoke]
