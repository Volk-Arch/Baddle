"""Глаз: свет → лог-полярная сетчатка от взгляда → габор в собственном масштабе клетки → делительная нормировка
амплитуд → комплексные моды z (`docs/eye.md` §4). Масштаб — не отдельная ось, а эксцентриситет: клетка дальше от
фовеи крупнее, её габор длиннее. Модуль моды несёт «что» (`env`, `colour` → `adapters/thing_field`), биение двух глаз
`beat = z_L·conj(z_R)` — «где» (`disparity` в px → `InnerEye.advance`, сведение `verge`); энергию Σ|z| читает
`saccade_field`.
"""
from __future__ import annotations

import cv2

import numpy as np

TWO_PI = 2.0 * np.pi

ORIENTS = 8          # ориентаций габора (22.5°)

# Оптика тела — объявленные числа; кольца и спицы выводятся из них (`retina_shape`), и больше клеток даёт только
# более плотная камера. Разметка принадлежит телу, а не кадру: источник решает лишь, в какой пиксель попадает
# направление клетки и попадает ли вообще.
FOVEA_HALF_DEG = 0.30      # полуугол фовеи: где экспонента эксцентриситета трогается с места
# Камеры тела — по одному факту на каждую; пиксель и полуполе выводятся.
SHARP_CAM = (1024, 90.0)   # острая камера тела: ширина в пикселях ⊕ поле в градусах
WIDE_CAM = (512, 150.0)    # широкая камера тела; сетчатка одна на обе камеры
FIELD_HALF_DEG = WIDE_CAM[1] * 0.5   # полуполе тела — докуда сетчатка простирается вообще
PIXEL_DEG = SHARP_CAM[1] / SHARP_CAM[0]   # предел, тоньше которого измерения нет


def retina_shape(fovea_half_deg: float = FOVEA_HALF_DEG, field_half_deg: float = FIELD_HALF_DEG,
                 pixel_deg: float = PIXEL_DEG) -> tuple:
    """(колец, спиц) из оптики тела: внутреннее кольцо равно пикселю источника, клетка квадратна —
    k = ln(1 + ext/thf), RINGS = k / ln(1 + pixel/thf), SPOKES = 2π·RINGS/k."""
    k = np.log(1.0 + field_half_deg / fovea_half_deg)
    rings = max(4, int(round(k / np.log(1.0 + pixel_deg / fovea_half_deg))))
    return rings, max(8, int(round(TWO_PI * rings / k)))


RINGS, SPOKES = retina_shape()
_BAND_EDGES = (0, RINGS // 3, 2 * RINGS // 3, RINGS)   # границы трёх полос колец (первая — фовеальная)
_SIGMA_MIN = 2.0                            # ниже этого габор садится на решётку пикселя (σ огибающей, не несущей)
_DISP_GRID = 81                 # точек сетки диспаритета на ±σ клетки (`Sight.disparity`)
_OCTAVES = 6


class Sight:
    """Что глаз отдаёт за один взгляд; производные чтения считаются по разу и держатся."""

    __slots__ = ("z", "hue", "beat", "seen", "ecc", "alpha", "sigma_px", "gaze", "verge",
                 "focal_px", "edge", "_disp")

    def __init__(self, z, hue, beat, seen, ecc, sigma_px, gaze, verge, focal_px=0.0, edge=None, alpha=None):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды сетчатки
        self.hue = hue              # (RINGS, SPOKES) complex — оппонентный цвет тех же клеток (или None)
        self.beat = beat            # то же или None — биение двух глаз (арг = диспаритет)
        self.seen = seen            # (RINGS, SPOKES) bool — клетка попала в кадр источника
        self.ecc = ecc              # (RINGS,) рад — эксцентриситет кольца
        self.alpha = alpha          # (SPOKES,) рад — азимут спицы
        self.sigma_px = sigma_px    # (RINGS,) px — собственный масштаб клетки на этом источнике
        # акт хранится в радианах; безразмерное сведение выводит `verge_norm`
        self.gaze = gaze            # (2,) рад — куда смотрю, от оси источника
        self.verge = float(verge)   # рад — на какой дальности свожу
        self.focal_px = focal_px    # px на единицу тангенса — оптика источника этого взгляда
        self.edge = edge            # (RINGS+1,) рад — границы колец
        self._disp = None

    @property
    def paired(self) -> bool:
        """Пришла ли пара кадров — вход глаза есть два кадра. Без пары `disparity` — сплошной `nan`, `verge_for` — 0,
        а `env` и `colour` живут как ни в чём не бывало; кто читает дальность или сведение, спрашивает это первым."""
        return self.beat is not None

    @property
    def verge_max(self) -> float:
        """Предел сведения, рад — угол, который ещё проверяет самая крупная клетка: за её σ биение заворачивается
        у всех сразу. Охват задаёт грубейшая клетка, а не фовея (та говорит точность)."""
        return float(np.arctan(max(float(self.sigma_px[-1]), _SIGMA_MIN)
                               / max(self.focal_px, 1e-9)))

    @property
    def verge_norm(self) -> float:
        """Сведение ∈ [−1, 1], безразмерное своим пределом, — для моторного слота. Взгляд глазу дают (саккадное
        поле докладывает его своей мерой), сведение глаз зарабатывает сам и публикует только его."""
        return float(np.clip(self.verge / max(self.verge_max, 1e-9), -1, 1))

    @property
    def env(self) -> np.ndarray:
        """Личность вещи — модуль спектра огибающей по кольцам, ((RINGS//2+1)·SPOKES·ORIENTS,).

        Вещь выросла — узор сдвинулся по кольцам (на ln 2 при удвоении), а модуль спектра к сдвигу глух: код не
        зависит от углового размера. По спицам спектр не берётся — поворотная инвариантность стёрла бы разницу
        «Ь»/«Ъ», «П»/«Н»."""
        return np.abs(np.fft.rfft(np.abs(self.z), axis=0)).ravel()

    @property
    def colour(self) -> np.ndarray:
        """(2·RINGS·SPOKES,) — оппонентность как вектор (Re ⊕ Im). Серый кадр отдаёт нули: молчащий
        канал, который всякая мера сходства сама и обесценит."""
        if self.hue is None:
            return np.zeros(2 * self.z.shape[0] * self.z.shape[1], dtype=float)
        return np.concatenate([self.hue.real.ravel(), self.hue.imag.ravel()]).astype(float)

    @property
    def disparity(self) -> np.ndarray:
        """(RINGS, SPOKES) px — абсолютный диспаритет клетки; `nan`, если клетка беспарна.

        Горизонтальный сдвиг поворачивает фазу клетки на k·d·cosθ; сложение фазоров по ориентациям и есть
        взвешивание апертурой. Однозначность ±σ клетки: периферия груба, фовея тонка. Биение меряет остаток от
        точки сведения, поэтому к нему прибавлен f·tan(verge). Популяция каналов дальности вместо argmax по
        сетке — `planning/rejected.md`."""
        if self._disp is None:
            if self.beat is None:
                self._disp = np.full(self.z.shape[:2], np.nan)
            else:
                th = np.arange(self.z.shape[2]) * np.pi / self.z.shape[2]
                out = np.empty(self.z.shape[:2])
                for r in range(self.z.shape[0]):
                    sg = max(_SIGMA_MIN, float(self.sigma_px[r]))
                    k = np.pi / sg
                    grid = np.linspace(-sg, sg, _DISP_GRID)
                    # отклик точки сетки Re Σ_θ p·e^{−ik·g·cosθ} — одним матмулом (спицы × ориентации) @ (ориентации × сетка)
                    sc = np.real(self.beat[r] @ np.exp(-1j * k * np.cos(th)[:, None] * grid[None, :]))
                    # беспарная клетка молчит: argmax по сплошному nan отдал бы grid[0], ближайшую дальность кольца
                    ok = np.isfinite(sc).all(axis=1)
                    idx = np.argmax(np.where(ok[:, None], sc, -np.inf), axis=1)
                    out[r] = np.where(ok, grid[idx], np.nan)
                self._disp = out + self.focal_px * np.tan(self.verge)
        return self._disp

    def verge_for(self, gaze) -> float:
        """Угол сведения, рад, который просит направление `gaze`, как его видно отсюда — грубая ступень лестницы:
        цель ещё на периферии, у крупной клетки однозначность ±σ широка. Клетка ищется углом, а не номером (номер
        меняет смысл при смене охвата). 0 без пары."""
        if self.beat is None or self.focal_px <= 0:
            return 0.0
        al = np.arange(self.z.shape[1]) * TWO_PI / self.z.shape[1]
        dx = (self.gaze[0] + self.ecc[:, None] * np.cos(al)[None, :]) - float(gaze[0])
        dy = (self.gaze[1] + self.ecc[:, None] * np.sin(al)[None, :]) - float(gaze[1])
        r, sp = np.unravel_index(int(np.argmin(dx * dx + dy * dy)), dx.shape)
        d = float(self.disparity[r, sp])
        return 0.0 if not np.isfinite(d) else float(np.arctan(d / self.focal_px))


def _channels(frame, colour: bool = True) -> tuple:
    """Один проход по кадру → (яркость, оппонентность). Цвет строится сразу с половины разрешения: парво несёт тон,
    а не край. Серый кадр отдаёт цвет None."""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return np.asarray(a, dtype=np.float32), None
    f = a[..., :3].astype(np.float32)                        # единственный перевод по кадру
    # среднее трёх плоскостей одной свёрткой по цвету — побитово то же, что их сумма во float32
    grey = cv2.transform(f, _GREY_ROW)
    grey /= np.float32(3.0)
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    hp = _half(f)
    rh, gh, bh = hp[..., 0], hp[..., 1], hp[..., 2]
    # модуль — насыщенность, аргумент — тон: цветовой круг цикличен, и фаза ему родная; серый кадр — None
    opp = ((rh - gh) + 1j * (0.5 * (rh + gh) - bh)).astype(np.complex64)
    return grey, (opp if np.any(np.abs(opp) > 1e-6) else None)


def _grey(frame) -> np.ndarray:
    return _channels(frame, colour=False)[0]       # только яркость: цвет берётся левым кадром


def _half(a: np.ndarray) -> np.ndarray:
    """Среднее по 2×2 по первым двум осям (цвет, если есть, — третьей); нечётный край отбрасывается."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    if q.dtype.kind == "c":                              # комплексную (оппонентность) cv2 не берёт — четырьмя срезами
        return ((q[0::2, 0::2] + q[0::2, 1::2]) + (q[1::2, 0::2] + q[1::2, 1::2])) * np.float32(0.25)
    # INTER_AREA при ровно двукратном прореживании — то же среднее по 2×2, побитово
    return cv2.resize(np.ascontiguousarray(q), (w // 2, h // 2), interpolation=cv2.INTER_AREA)


def _octaves(g: np.ndarray) -> list:
    """Пирамида средним по 2×2 — и сглаживание, и прореживание одним действием."""
    out = [g]
    for _ in range(_OCTAVES - 1):
        a = out[-1]
        if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
            break
        out.append(_half(a))
    return out


_GREY_ROW = np.ones((1, 3), dtype=np.float32)      # свёртка по цвету: сумма трёх плоскостей
_KER_CACHE: dict = {}
_GAUSS_CACHE: dict = {}
#: Предел кэшей ядер — всё пространство ключей: σ своей октавы с точностью 0.001 в [2, 4) (σ зависит от взгляда).
_KER_CAP = 4096


def _gauss(sigma: float):
    """Гауссово ядро без несущей — им берётся цвет: оппонентность живёт в постоянной составляющей клетки,
    и снять у неё среднее, как у габора, значило бы стереть сам цвет."""
    q = round(float(sigma), 3)
    hit = _GAUSS_CACHE.get(q)
    if hit is not None:
        return hit
    r = max(2, int(round(2.5 * q)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    g = np.exp(-(x * x + y * y) / (2.0 * q * q))
    out = ((g / g.sum()).ravel().astype(np.float32), r)
    if len(_GAUSS_CACHE) < _KER_CAP:
        _GAUSS_CACHE[q] = out
    return out


def _kernels(sigma: float):
    """Комплексный габор клетки: гаусс × несущая, λ = 2σ, среднее снято — у клетки нет отклика на постоянный
    свет (центр-окружение, линейно). → (ядро (ORIENTS, px), радиус, k, Re ядраᵀ, Im ядраᵀ); кэш по σ."""
    q = round(float(sigma), 3)
    hit = _KER_CACHE.get(q)
    if hit is not None:
        return hit
    r = max(2, int(round(2.5 * q)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    g = np.exp(-(x * x + y * y) / (2.0 * q * q))
    k = np.pi / q
    th = (np.arange(ORIENTS) * np.pi / ORIENTS).astype(np.float32)
    ph = k * (x[None] * np.cos(th)[:, None, None] + y[None] * np.sin(th)[:, None, None])
    ker = (g[None] * np.exp(1j * ph)).astype(np.complex64)
    ker -= ker.mean(axis=(1, 2), keepdims=True)
    kr = ker.reshape(ORIENTS, -1)
    # отклик — два вещественных матмула (у патча мнимой части нет): (патч @ Re ker) ⊕ i·(патч @ Im ker)
    out = (kr, r, k, np.ascontiguousarray(kr.real.T), np.ascontiguousarray(kr.imag.T))
    if len(_KER_CACHE) < _KER_CAP:
        _KER_CACHE[q] = out
    return out


def _patches(img, ipx, ipy, rad: int):
    """Окрестности ±rad вокруг отсчётов (`ipx`, `ipy`) → (клетки, (2·rad+1)²). Край кадра продолжается своим последним
    отсчётом — зажимом индекса, без копии кадра."""
    d = np.arange(-rad, rad + 1)
    oy = np.minimum(np.maximum(ipy[:, None] + d, 0), img.shape[0] - 1)
    ox = np.minimum(np.maximum(ipx[:, None] + d, 0), img.shape[1] - 1)
    return img.ravel().take((oy * img.shape[1])[:, :, None] + ox[:, None, :]).reshape(len(ipx), -1)


def _cell_px(octs, cx, cy, oct_i, base: int):
    """Клетки в своих октавах: номер октавы кольца, её масштаб, центр клетки в пикселях октавы, ближайший отсчёт и
    «центр в кадре» — для всей сетки разом."""
    o = np.minimum(np.maximum(np.asarray(oct_i, dtype=int) - base, 0), len(octs) - 1)
    sc = np.ldexp(1.0, o + base)
    px, py = cx / sc[:, None], cy / sc[:, None]
    ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
    hw = np.array([octs[i].shape[:2] for i in o])
    inside = (ipx >= 0) & (ipx < hw[:, 1:2]) & (ipy >= 0) & (ipy < hw[:, 0:1])
    return o, sc, px, py, ipx, ipy, inside


class Frames:
    """Кадр, разложенный по разу пирамидами октав: яркость, цвет (с половины), правый глаз и широкий кадр.
    У тела две камеры и одна сетчатка: клетка читает тот источник, который покрывает её направление."""

    __slots__ = ("grey", "opp", "right", "shape", "fov", "wide", "wshape", "wfov")

    def __init__(self, grey, opp, right, shape, fov, wide=None, wshape=None, wfov=0.0):
        self.grey, self.opp, self.right, self.shape, self.fov = grey, opp, right, shape, fov
        self.wide, self.wshape, self.wfov = wide, wshape, float(wfov)


class Eye:
    """Сетчатка, объявляющая свои углы, и один проход по ней. Состояния между взглядами нет."""

    def __init__(self, fovea_half_deg: float = FOVEA_HALF_DEG, field_half_deg: float = FIELD_HALF_DEG):
        self.rings, self.spokes = retina_shape(fovea_half_deg, field_half_deg)   # выведены из оптики тела
        self.thf = float(np.radians(fovea_half_deg))
        self.ext = float(np.radians(field_half_deg))
        self._alpha = np.arange(self.spokes) * TWO_PI / self.spokes
        self._theta = np.arange(ORIENTS) * np.pi / ORIENTS
        self._geom: dict = {}
        self._ang = self._angles(self.ext)

    # ── сетчатка: углы объявляются здесь и больше нигде ────────────────────
    def _angles(self, ext: "float | None" = None):
        """θ(u) = thf·(e^{u·k} − 1), k = ln(1 + ext/thf) — экспонента эксцентриситета от фовеи → (центры, границы
        колец), рад. `ext` — полуполе тела, а не кадра: источник у́же просто не покрывает внешние клетки (`seen = False`)."""
        e = self.ext if ext is None else float(ext)
        k = np.log(1.0 + e / self.thf)
        u = np.linspace(0.0, 1.0, self.rings + 1)
        edge = self.thf * (np.exp(u * k) - 1.0)
        return 0.5 * (edge[:-1] + edge[1:]), edge

    def _grid(self, shape, fov_deg: float, gaze):
        """Пиксельные центры клеток ⊕ собственный масштаб кольца → (cx, cy, σ, октава, ecc, indep, f, edge).
        Кэш по (форма, оптика, поза)."""
        h, w = int(shape[0]), int(shape[1])
        key = (h, w, round(float(fov_deg), 4), round(float(gaze[0]), 5), round(float(gaze[1]), 5))
        hit = self._geom.get(key)
        if hit is not None:
            return hit
        f = focal_px(fov_deg, w)                     # тот же закон, что у `gaze_px`
        ecc, edge = self._ang                    # углы у тела; источник даёт только фокус и рамку
        ca, sa = np.cos(self._alpha), np.sin(self._alpha)

        def to_px(tx, ty):
            return (w * 0.5) + f * np.tan(tx), (h * 0.5) - f * np.tan(ty)

        cx, cy = to_px(gaze[0] + ecc[:, None] * ca[None, :], gaze[1] + ecc[:, None] * sa[None, :])
        # масштаб кольца — геометрическое среднее радиального и касательного следа клетки в пикселях
        # (одно число на кольцо — сознательное огрубление анизотропии)
        ix, iy = to_px(gaze[0] + edge[:, None] * ca[None, :], gaze[1] + edge[:, None] * sa[None, :])
        rad = np.hypot(ix[1:] - ix[:-1], iy[1:] - iy[:-1]).mean(axis=1)
        bx, by = to_px(gaze[0] + ecc[:, None] * np.cos(self._alpha + TWO_PI / self.spokes)[None, :],
                       gaze[1] + ecc[:, None] * np.sin(self._alpha + TWO_PI / self.spokes)[None, :])
        tan = np.hypot(bx - cx, by - cy).mean(axis=1)
        nat = 0.5 * np.sqrt(np.maximum(rad, 1e-3) * np.maximum(tan, 1e-3))
        # зажим: клетка крупнее кадра источник не измеряет, а у края поля tan → ∞ и σ улетает (ядро на эксабайты);
        # клетка при этом остаётся невидящей (`seen` False) — зажим спасает только от аллокации
        cap = 0.5 * min(h, w)
        sigma = np.clip(nat, _SIGMA_MIN, cap)
        oct_i = np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)).astype(int), 0, _OCTAVES - 1)
        # вес независимости: кольцо тоньше пикселя повторяет тот же отсчёт, шире кадра — его среднее; вес — доля
        # масштаба клетки между этими границами (геометрия сетчатки не меняется; на плотном источнике вес → 1)
        indep = (np.minimum(1.0, nat / _SIGMA_MIN)
                 * np.minimum(1.0, cap / np.maximum(nat, 1e-9)))
        out = (cx, cy, sigma, oct_i, ecc, indep, f, edge)
        if len(self._geom) < 64:
            self._geom[key] = out
        return out

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — они у тела и от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: один проход, ни одного цикла по пикселям ─────────────
    def _gather(self, octs, cx, cy, sigma, oct_i, base: int = 0):
        """Габоры всех клеток → (z (кольца, спицы, ориентации), видит ли клетка кадр). Геометрия клеток и перенос
        несущей считаются для всей сетки разом; по кольцам идут только окрестность и её матмул (ядро у кольца своё)."""
        o, sc, px, py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
        kers = [_kernels(max(_SIGMA_MIN, float(sigma[r]) / sc[r])) for r in range(cx.shape[0])]
        k = np.array([kk[2] for kk in kers])
        # ядро стоит в целом отсчёте — несущая переносится в истинный центр клетки плоской волной e^{ik·δ}
        ramp = np.exp((1j * k)[:, None, None] * ((px - ipx)[..., None] * np.cos(self._theta)
                                                 + (py - ipy)[..., None] * np.sin(self._theta)))
        z = np.zeros(cx.shape + (ORIENTS,), dtype=np.complex64)
        for r in np.flatnonzero(inside.any(axis=1)):
            j = slice(None) if inside[r].all() else np.flatnonzero(inside[r])
            _ker, rad, _k, kre, kim = kers[r]
            patch = _patches(octs[o[r]], ipx[r, j], ipy[r, j], rad)
            resp = (patch @ kre) + 1j * (patch @ kim)                       # (клетки, ориентации), complex64
            resp *= ramp[r, j]
            z[r, j] = resp
        return z, inside

    def _gather_dc(self, octs, cx, cy, sigma, oct_i, base: int = 1):
        """Цвет клетки — среднее её гауссианой по той же сетке. `base` — октава, с которой начинается пирамида цвета
        (она строится с половины)."""
        o, sc, _px, _py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
        out = np.zeros(cx.shape, dtype=np.complex64)
        for r in np.flatnonzero(inside.any(axis=1)):
            j = slice(None) if inside[r].all() else np.flatnonzero(inside[r])
            ker, rad = _gauss(max(_SIGMA_MIN, float(sigma[r]) / sc[r]))
            out[r, j] = _patches(octs[o[r]], ipx[r, j], ipy[r, j], rad) @ ker
        n = float(np.sqrt(np.mean(np.abs(out) ** 2)))    # безразмерно своим населением, как и форма
        return (out / n).astype(np.complex64) if n > 1e-9 else out

    @staticmethod
    def _decorrelate(z: np.ndarray) -> np.ndarray:
        """Делительная нормировка на амплитудах (у фазы делить нечего): знаменатель — энергия клетки ⊕ rms всего
        населения мод, свободного числа нет, и контраст из кода выпадает."""
        a = np.abs(z)
        pop = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
        den = pop + np.sqrt((a * a).sum(axis=2, keepdims=True))
        return (z / np.maximum(den, 1e-12)).astype(np.complex64)


    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = SHARP_CAM[1],
               wide=None, wide_fov: float = WIDE_CAM[1]) -> "Frames":
        """Кадр раскладывается по разу, взгляды ходят по нему даром: пирамида от взгляда не зависит, от него
        зависит только сетка."""
        g, opp = _channels(left)
        rg = None if right is None else _grey(right)          # правый глаз — форма и биение; цвет берётся левым
        wg = None if wide is None else _grey(wide)
        return Frames(_octaves(g), None if opp is None else _octaves(opp),
                      None if rg is None else _octaves(rg), g.shape, float(fov_deg),
                      None if wg is None else _octaves(wg),
                      None if wg is None else wg.shape, float(wide_fov))

    def look(self, left, right=None, fov_deg: float = SHARP_CAM[1],
             gaze=(0.0, 0.0), verge: float = 0.0, colour: bool = True) -> Sight:
        """Кадр (⊕ правый) → моды. `gaze` — рад от оси источника, `verge` — угол сведения (рад).
        Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром (`frames`) —
        тогда взгляд по нему бесплатен."""
        fr = left if isinstance(left, Frames) else self.frames(left, right, fov_deg)
        fov_deg = fr.fov
        cx, cy, sigma, oct_i, ecc, indep, foc, edge = self._grid(fr.shape, fov_deg, gaze)
        zl, seen = self._gather(fr.grey, cx, cy, sigma, oct_i)
        mono = None
        # клетку вне острого кадра читает широкий — та же сетка, свой источник и масштаб (`indep` сам решает,
        # независимо ли измерение)
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gaze)
            zw, wseen = self._gather(fr.wide, wx, wy, wsg, woi)
            take = (~seen) & wseen
            if take.any():
                zl = np.where(take[:, :, None], zw, zl)
                indep = np.where(take.any(axis=1), wind, indep)
                seen = seen | take
                mono = take                      # эти клетки видит только широкая камера
        zl = self._decorrelate(zl) * indep[:, None, None]
        z = zl
        hue = None if (fr.opp is None or not colour) else self._gather_dc(fr.opp, cx, cy, sigma, oct_i)   # посадка цвета не читает
        beat = None
        if fr.right is not None:
            # правый глаз смотрит в ту же точку мира: его сетка повёрнута на угол сведения, поэтому ноль биения
            # стои́т на горизонте фиксации, а не на бесконечности
            rx, ry, rs, ro, _, ri, _, _ = self._grid(fr.shape, fov_deg, (gaze[0] - verge, gaze[1]))
            zr_raw, seen_r = self._gather(fr.right, rx, ry, rs, ro)
            zr = self._decorrelate(zr_raw) * ri[:, None, None]
            beat = (zl * np.conj(zr)).astype(np.complex64)
            # биение — только где оба глаза видели один источник: периферия одноглаза (широкая камера одна), а клетке,
            # чья правая сетка ушла за кадр, отвечать нечем — `nan`, а не число
            pair = seen & seen_r if mono is None else (seen & seen_r & ~mono)
            beat = np.where(pair[:, :, None], beat, np.nan).astype(np.complex64)
            # перцепт — сложение глаз после сведения: на горизонте фиксации фазы совпадают и складываются, прочь от
            # него гасят друг друга (зона Панума как следствие); среднее, а не сумма — яркость не несёт «есть ли пара»
            z = np.where(pair[:, :, None], 0.5 * (zl + zr),
                         np.where(seen[:, :, None], zl, zr)).astype(np.complex64)
            seen = seen | seen_r          # клетку, которую видит только правый, тоже держим
            # цвет — одним глазом: в сведённой точке оба видят один цвет
        return Sight(z, hue, beat, seen, ecc, sigma, (float(gaze[0]), float(gaze[1])), float(verge),
                     foc, edge, alpha=self._alpha)

    def fixate(self, frames, gaze=(0.0, 0.0), fov_deg: float = SHARP_CAM[1], prior=None) -> Sight:
        """Фиксация — один акт: глаз поворачивается и сводится разом.

        Сведение — лестница: однозначность биения ±σ клетки, и у фовеи близкая цель заворачивает фазу. Поэтому
        дальность цели сперва грубо называет крупная периферийная клетка (`prior.verge_for`), глаз сводится, и фовея
        меряет малый остаток — как вергенция, программируемая вместе с саккадой из предсаккадного сигнала.
        `prior` — взгляд, из которого совершается этот; нет его — прямой взгляд по этому же кадру."""
        fr = frames if isinstance(frames, Frames) else self.frames(frames, None, fov_deg)
        if fr.right is None:                      # одного глаза нет — сводить нечем, и это ответ
            return self.look(fr, gaze=gaze)
        pre = prior if prior is not None else self.look(fr)
        return self.look(fr, gaze=gaze, verge=pre.verge_for(gaze))


def gaze_px(dx: float, dy: float, shape, fov_deg: float = SHARP_CAM[1]) -> tuple:
    """Смещение в пикселях от центра кадра → угол взгляда (рад). У дырочной камеры один фокус на обе оси
    (`x = W/2 + f·tanθ`), поэтому обе оси переводятся одним `f`, а не долями полукадра."""
    f = focal_px(fov_deg, float(shape[1]))
    return (float(np.arctan(float(dx) / f)), float(np.arctan(float(dy) / f)))


def focal_px(fov_deg: float, width: float) -> float:
    """Фокус в пикселях из поля зрения, градусы (`width = 1` — в долях ширины); один на обе оси. Одно тело этого
    закона на весь дом."""
    return 0.5 * float(width) / max(np.tan(np.radians(float(fov_deg)) * 0.5), 1e-9)


_DEFAULT: "Eye | None" = None


def default_eye() -> "Eye":
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT


# ── сопряжённый глаза — картинка из мод: путь `Eye._gather` обратно (клетка рисуется на своей октаве своим ядром,
# октавы складываются повтором, нормировка — покрытием огибающих); судья — `scripts/field_render_probe`.

def paint(eye, V, shape, fov_deg: float, gaze) -> np.ndarray:
    """Моды клеток → картинка. `V` — (кольца, спицы, ORIENTS) комплексные."""
    h, w = int(shape[0]), int(shape[1])
    cx, cy, sigma, oct_i, _ecc, _indep, _f, _edge = eye._grid((h, w), float(fov_deg), gaze)
    n_oct = len(_octaves(np.zeros((h, w), np.float32)))
    canv = [np.zeros((max(1, h >> o), max(1, w >> o)), np.float32) for o in range(n_oct)]
    wgt = [np.zeros_like(c) for c in canv]
    th = np.asarray(eye._theta, dtype=float)
    cth, sth = np.cos(th), np.sin(th)
    V = np.asarray(V)
    for r in range(V.shape[0]):
        o = min(max(0, int(oct_i[r])), n_oct - 1)
        sc = 2 ** o
        s_o = max(_SIGMA_MIN, float(sigma[r]) / sc)
        ker, rad, k, _kre, _kim = _kernels(s_o)
        side = 2 * rad + 1
        kk = np.conj(ker.reshape(ORIENTS, side, side))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        env = np.exp(-(xx * xx + yy * yy) / (2.0 * s_o * s_o)).astype(np.float32)
        px, py = cx[r] / sc, cy[r] / sc
        ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
        H, W = canv[o].shape
        for s in range(V.shape[1]):
            v = V[r, s]
            if not (0 <= ipx[s] < W and 0 <= ipy[s] < H) or not np.any(v):
                continue
            dx, dy = float(px[s] - ipx[s]), float(py[s] - ipy[s])
            v = v * np.exp(-1j * k * (dx * cth + dy * sth))            # несущая обратно в целый отсчёт
            patch = np.real(np.tensordot(v, kk, axes=(0, 0))).astype(np.float32)
            y0, y1 = ipy[s] - rad, ipy[s] + rad + 1
            x0, x1 = ipx[s] - rad, ipx[s] + rad + 1
            cy0, cy1, cx0, cx1 = max(0, y0), min(H, y1), max(0, x0), min(W, x1)
            sl = (slice(cy0 - y0, side - (y1 - cy1)), slice(cx0 - x0, side - (x1 - cx1)))
            canv[o][cy0:cy1, cx0:cx1] += patch[sl]
            wgt[o][cy0:cy1, cx0:cx1] += env[sl]
    out = np.zeros((h, w), np.float32)
    for o in range(n_oct):
        top = float(wgt[o].max()) if wgt[o].size else 0.0
        cv = canv[o] / (wgt[o] + 0.25 * (top if top > 0 else 1.0))
        up = np.repeat(np.repeat(cv, 2 ** o, axis=0), 2 ** o, axis=1)
        if o:
            up = smooth_box(up, 2 ** (o - 1))                        # октава ложится гладко, а не квадратами
        out[:min(h, up.shape[0]), :min(w, up.shape[1])] += up[:h, :w]
    return out


def blobs(eye, val, shape, fov_deg: float, gaze) -> np.ndarray:
    """Скаляр на клетку → картинка гауссовыми пятнами ширины σ клетки (для `mu` — доли необъяснённого)."""
    h, w = int(shape[0]), int(shape[1])
    cx, cy, sigma, _oi, _e, _i, _f, _ed = eye._grid((h, w), float(fov_deg), gaze)
    num = np.zeros((h, w), np.float32)
    den = np.zeros((h, w), np.float32)
    val = np.asarray(val, dtype=np.float32)
    for r in range(val.shape[0]):
        s_r = float(sigma[r])
        rad = int(min(2.5 * s_r, 0.25 * min(h, w)))
        yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
        env = np.exp(-(xx * xx + yy * yy) / (2.0 * s_r * s_r)).astype(np.float32)
        side = 2 * rad + 1
        for s in range(val.shape[1]):
            ix, iy = int(round(float(cx[r][s]))), int(round(float(cy[r][s])))
            if not (0 <= ix < w and 0 <= iy < h):
                continue
            y0, y1, x0, x1 = iy - rad, iy + rad + 1, ix - rad, ix + rad + 1
            cy0, cy1, cx0, cx1 = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
            sl = (slice(cy0 - y0, side - (y1 - cy1)), slice(cx0 - x0, side - (x1 - cx1)))
            num[cy0:cy1, cx0:cx1] += env[sl] * float(val[r, s])
            den[cy0:cy1, cx0:cx1] += env[sl]
    return num / np.maximum(den, 1e-6)


def smooth_box(a: np.ndarray, k: int) -> np.ndarray:
    """Коробочное размытие k×k через кумулятивные суммы."""
    p = np.pad(a, ((k, k), (k, k)), mode="edge").astype(np.float64)
    cs = np.cumsum(np.cumsum(p, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    h, w = a.shape
    n = 2 * k + 1
    out = (cs[n:n + h, n:n + w] - cs[0:h, n:n + w] - cs[n:n + h, 0:w] + cs[0:h, 0:w]) / float(n * n)
    return out.astype(np.float32)


def half_res(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return (q[0::2, 0::2] + q[0::2, 1::2] + q[1::2, 0::2] + q[1::2, 1::2]) * 0.25


def to_grey8(a: np.ndarray, signed: bool) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if signed:
        s = float(np.std(a)) * 3.0 or 1.0
        return np.clip(128.0 + 127.0 * a / s, 0, 255).astype(np.uint8)
    return np.clip(255.0 * a, 0, 255).astype(np.uint8)


def field_strip(eye, frame_grey, z, P, mu, fov_deg: float, gaze) -> np.ndarray:
    """Полоса «кадр · глаз · ждало · необъяснённое» половинного размера, uint8 — одна и та же для пробы и UI."""
    shape = frame_grey.shape
    eye_img = paint(eye, np.asarray(z), shape, fov_deg, gaze)
    exp_img = paint(eye, np.asarray(P), shape, fov_deg, gaze)
    mu_img = blobs(eye, mu, shape, fov_deg, gaze)
    pans = [to_grey8(half_res(np.asarray(frame_grey, dtype=np.float32)) / 255.0, signed=False),
            to_grey8(half_res(smooth_box(eye_img, 1)), True),
            to_grey8(half_res(smooth_box(exp_img, 1)), True),
            to_grey8(half_res(mu_img), False)]
    return np.concatenate(pans, axis=1), eye_img, exp_img
