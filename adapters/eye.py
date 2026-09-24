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
# Сетчатка одна, путей два (магно · парво): грубые клетки — путь ДВИЖЕНИЯ (стоячее поле, ход мира: у мелкой клетки фаза
# заворачивается на том же сдвиге — объяснённое 0.64 → 0.33, мерено 09-19), тонкие — путь ФОРМЫ. У человека острота падает
# как MAR₀·(1 + e/E₂), E₂ ≈ 2.5°: это и есть «фовея» тонкого пути (`parvo_eye`).
PARVO_HALF_DEG = 2.5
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

    __slots__ = ("z", "hue", "hue_read", "lum", "beat", "seen", "ecc", "alpha", "sigma_px", "gaze", "verge",
                 "focal_px", "edge", "_disp")

    def __init__(self, z, hue, beat, seen, ecc, sigma_px, gaze, verge, focal_px=0.0, edge=None, alpha=None, lum=None,
                 hue_read=None):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды сетчатки
        self.hue = hue              # (RINGS, SPOKES) complex — оппонентный цвет тех же клеток (или None)
        self.hue_read = hue_read    # (RINGS, SPOKES) bool — клетка читала цвет (острая камера; широкая бесцветна)
        self.lum = lum              # (RINGS, SPOKES) — яркость клетки контрастом Вебера к населению; `nan` — не читана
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
    def surface(self) -> "np.ndarray | None":
        """(RINGS, SPOKES, 3) — ПОВЕРХНОСТЬ клетки: яркость ⊕ оппонентный цвет (Re, Im). Мода клетки среднего не несёт
        (у габора оно снято), а курс улицы живёт как раз в нём: на незнакомой улице он читается из поверхностей уже при
        550 клетках, из краёв — только мелкими клетками. `nan` — клетка поверхности не читала (её видел лишь правый глаз
        или не видел никто); None — взгляд поверхностей не читал вовсе (посадка)."""
        if self.lum is None:
            return None
        h = self.hue if self.hue is not None else np.zeros(self.lum.shape, dtype=np.complex64)
        # цвет, которого клетка не читала, — `nan`, не ноль: ноль с ничтожным разбросом есть «бесконечная точность» того,
        #   чего никто не мерил (живьём клетки широкой камеры прибивали чувство курса к нулю)
        ok = np.isfinite(self.lum) & (self.hue_read if self.hue_read is not None else False)
        return np.stack([self.lum, np.where(ok, h.real, np.nan), np.where(ok, h.imag, np.nan)], axis=2).astype(np.float32)

    @property
    def apart(self) -> "np.ndarray | None":
        """Что две стороны взгляда говорят ПОРОЗНЬ — лево минус право, плоским вектором: поверхности клеток ⊕ громкость
        их мод по ориентациям (у зеркала ориентация θ становится π − θ); None без поверхностей. Зеркало — по самой сетке
        (зеркальный угол `π − α`). Клетка, не читанная с любой из сторон, молчит нулём. Прямая улица в среднем зеркальна,
        и нечётная часть её вида есть то, куда дорога уходит от оси тела (линейкой на незнакомой улице курс из
        поверхностей r +0.83…0.90 при любой сетчатке, из краёв — только тонкими клетками: +0.15 · +0.52 · +0.89 при фовее
        0.3° · 1.0° · 2.5°, мерено 09-19): вход мышце рук, которая живёт связь вида с поворотом тела. НАПРАВЛЕНИЕМ — единичным
        вектором, как всякий член ядра: связь читает, КУДА вид несимметричен, а не сколько в нём энергии (⊗ сырым вектором до
        09-24: посул рос с энергией вида — у фургона вплотную сбоку −0.24 1/м)."""
        sf = self.surface
        if sf is None:
            return None
        n = sf.shape[1]
        k = np.arange(n)

        def mirrored(a):
            # зеркальный угол π − α: при чётном числе спиц — спица n/2 − k, при нечётном — ровно между двумя соседними
            return a[:, (n // 2 - k) % n] if n % 2 == 0 else 0.5 * (a[:, (n // 2 - k) % n] + a[:, (n // 2 + 1 - k) % n])

        amp = np.where(np.asarray(self.seen, dtype=bool)[:, :, None], np.abs(self.z), np.nan).astype(np.float32)
        o = amp.shape[2]
        odd = [0.5 * (sf - mirrored(sf)), 0.5 * (amp - mirrored(amp)[:, :, (o - np.arange(o)) % o])]
        v = np.nan_to_num(np.concatenate([a.ravel() for a in odd]), nan=0.0).astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0.0 else v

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
                # сетка кольца — ±σ его клетки при волне k = π/σ, так что k·g = π·u на всех кольцах: одна таблица
                #   фаз и один матмул (кольца × спицы × ориентации) @ (ориентации × сетка) дают Re Σ_θ p·e^{−ik·g·cosθ}
                u = np.linspace(-1.0, 1.0, _DISP_GRID)
                sc = np.real(self.beat @ np.exp(-1j * np.pi * np.cos(th)[:, None] * u[None, :]))
                # беспарная клетка молчит: argmax по сплошному nan отдал бы край сетки, ближайшую дальность кольца
                ok = np.isfinite(sc).all(axis=2)
                idx = np.argmax(np.where(ok[..., None], sc, -np.inf), axis=2)
                sg = np.fmax(_SIGMA_MIN, np.asarray(self.sigma_px, dtype=float))
                grid = np.linspace(-sg, sg, _DISP_GRID, axis=-1)                  # (кольца, сетка), px
                self._disp = (np.where(ok, np.take_along_axis(grid, idx, axis=1), np.nan)
                              + self.focal_px * np.tan(self.verge))
        return self._disp

    def verge_for(self, gaze) -> float:
        """Угол сведения, рад, который просит направление `gaze`, как его видно отсюда — грубая ступень лестницы:
        цель ещё на периферии, у крупной клетки однозначность ±σ широка. Клетка ищется углом, а не номером (номер
        меняет смысл при смене охвата). 0 без пары."""
        if self.beat is None or self.focal_px <= 0:
            return 0.0
        ax, ay = cell_dirs(self.ecc, self.alpha, self.gaze)
        dx, dy = ax - float(gaze[0]), ay - float(gaze[1])
        r, sp = np.unravel_index(int(np.argmin(dx * dx + dy * dy)), dx.shape)
        d = float(self.disparity[r, sp])
        return 0.0 if not np.isfinite(d) else float(np.arctan(d / self.focal_px))


def cell_dirs(r, alpha, gaze=None) -> tuple:
    """Направления клеток (кольца × спицы), рад от оси источника: радиус `r` (центр кольца или его край) по спице
    `alpha`, прибавленные к взгляду `gaze` (без него — от самой оси). Одно тело этого закона на весь дом: сетка
    глаза, сведение, метки осмотра, посадка, тяга ожидания. → (x, y) формы (|r|, |alpha|)."""
    r = np.asarray(r, dtype=float)[:, None]
    ax = r * np.cos(alpha)[None, :]
    ay = r * np.sin(alpha)[None, :]
    if gaze is None:
        return ax, ay
    return float(gaze[0]) + ax, float(gaze[1]) + ay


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


def _patch_index(shape, ipx, ipy, rad: int) -> np.ndarray:
    """Адреса окрестностей ±rad вокруг отсчётов (`ipx`, `ipy`) в плоском кадре формы `shape` → (клетки, (2·rad+1)²). Край
    кадра продолжается своим последним отсчётом — зажимом индекса, без копии кадра."""
    d = np.arange(-rad, rad + 1)
    oy = np.minimum(np.maximum(ipy[:, None] + d, 0), shape[0] - 1)
    ox = np.minimum(np.maximum(ipx[:, None] + d, 0), shape[1] - 1)
    return ((oy * shape[1])[:, :, None] + ox[:, None, :]).reshape(len(ipx), -1)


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
        self._addr: dict = {}                    # адреса окрестностей клеток прямого взгляда, по источнику (`_keep`)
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

        def to_px(tx, ty):
            return (w * 0.5) + f * np.tan(tx), (h * 0.5) - f * np.tan(ty)

        ax, ay = cell_dirs(ecc, self._alpha, gaze)
        cx, cy = to_px(ax, ay)
        # масштаб кольца — геометрическое среднее радиального и касательного следа клетки в пикселях
        # (одно число на кольцо — сознательное огрубление анизотропии)
        ix, iy = to_px(*cell_dirs(edge, self._alpha, gaze))
        rad = np.hypot(ix[1:] - ix[:-1], iy[1:] - iy[:-1]).mean(axis=1)
        bx, by = to_px(*cell_dirs(ecc, self._alpha + TWO_PI / self.spokes, gaze))
        tan = np.hypot(bx - cx, by - cy).mean(axis=1)
        # направление дальше четверти оборота от оси камеры она не изображает: тангенс заворачивается, и у широкой
        # камеры (150°) клетка на 120° от оси легла бы в кадр с ЧУЖОЙ стороны; у острой (90°) заворот и так за кадром
        beyond = (np.abs(ax) >= 0.5 * np.pi) | (np.abs(ay) >= 0.5 * np.pi)
        cx = np.where(beyond, -1e9, cx)
        cy = np.where(beyond, -1e9, cy)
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
        self._geom[key] = out
        if len(self._geom) > 64:
            del self._geom[next(iter(self._geom))]   # старейшая поза уходит: замёрзший кэш считал бы всякий новый взгляд заново
        return out

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — они у тела и от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: один проход, ни одного цикла по пикселям ─────────────
    def _gather(self, octs, cx, cy, sigma, oct_i, base: int = 0, mean: bool = False, only=None, keep=None):
        """Габоры всех клеток → (z (кольца, спицы, ориентации), видит ли клетка кадр[, средние клеток]). Геометрия клеток
        и перенос несущей считаются для всей сетки разом; по кольцам идут только окрестность и её матмул (ядро у кольца
        своё). `mean` — отдать и среднее клетки её гауссианой: оно читается из ТОЙ ЖЕ окрестности, что и габор (тот же
        масштаб, та же октава, тот же радиус) — одно извлечение вместо двух. `only` — читать лишь эти клетки (широкую
        камеру спрашивают только о тех, кого острая не видит). `keep` — словарь геометрии прямого взгляда: адреса
        окрестностей от кадра не зависят и держатся вместе с сеткой."""
        o, sc, px, py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
        if only is not None:
            inside = inside & only
        kers = [_kernels(max(_SIGMA_MIN, float(sigma[r]) / sc[r])) for r in range(cx.shape[0])]
        k = np.array([kk[2] for kk in kers])
        # ядро стоит в целом отсчёте — несущая переносится в истинный центр клетки плоской волной e^{ik·δ}
        ramp = np.exp((1j * k)[:, None, None] * ((px - ipx)[..., None] * np.cos(self._theta)
                                                 + (py - ipy)[..., None] * np.sin(self._theta)))
        z = np.zeros(cx.shape + (ORIENTS,), dtype=np.complex64)
        means = np.zeros(cx.shape, dtype=np.result_type(octs[0].dtype, np.float32)) if mean else None
        for r in np.flatnonzero(inside.any(axis=1)):
            j = slice(None) if inside[r].all() else np.flatnonzero(inside[r])
            _ker, rad, _k, kre, kim = kers[r]
            img = octs[o[r]]
            idx = keep.get(r) if keep is not None else None
            if idx is None:
                idx = _patch_index(img.shape, ipx[r, j], ipy[r, j], rad)
                if keep is not None:
                    keep[r] = idx
            patch = img.ravel().take(idx)
            resp = (patch @ kre) + 1j * (patch @ kim)                       # (клетки, ориентации), complex64
            resp *= ramp[r, j]
            z[r, j] = resp
            if mean:
                means[r, j] = patch @ _gauss(max(_SIGMA_MIN, float(sigma[r]) / sc[r]))[0]
        return (z, inside, means) if mean else (z, inside)

    def _keep(self, fr, fov_deg: float, gaze):
        """Хранилище адресов окрестностей прямого взгляда (взгляд по оси): у него сетка одна на всю жизнь источника, и
        адреса окрестностей его клеток от кадра не зависят. Взгляду в сторону (фиксации) хранилища нет — его сетка своя
        у каждого акта. → функция «имя источника → словарь кольцо → адреса» (или None)."""
        if float(gaze[0]) != 0.0 or float(gaze[1]) != 0.0:
            return lambda _name: None
        key = (tuple(fr.shape), round(float(fov_deg), 4), None if fr.wshape is None else tuple(fr.wshape), round(float(fr.wfov), 4))
        store = self._addr.get(key)
        if store is None:
            if len(self._addr) > 4:
                self._addr.clear()
            store = self._addr[key] = {}
        return lambda name: store.setdefault(name, {})

    def _gather_mean(self, octs, cx, cy, sigma, oct_i, base: int, keep=None):
        """Среднее клетки её гауссианой по той же сетке → (средние, видит ли клетка кадр). `base` — октава, с которой
        начинается пирамида источника (цвет строится с половины, яркость — с полного кадра); `keep` — хранилище адресов
        окрестностей прямого взгляда (`_keep`)."""
        o, sc, _px, _py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
        out = np.zeros(cx.shape, dtype=np.result_type(octs[0].dtype, np.float32))
        for r in np.flatnonzero(inside.any(axis=1)):
            j = slice(None) if inside[r].all() else np.flatnonzero(inside[r])
            ker, rad = _gauss(max(_SIGMA_MIN, float(sigma[r]) / sc[r]))
            img = octs[o[r]]
            idx = keep.get(r) if keep is not None else None
            if idx is None:
                idx = _patch_index(img.shape, ipx[r, j], ipy[r, j], rad)
                if keep is not None:
                    keep[r] = idx
            out[r, j] = img.ravel().take(idx) @ ker
        return out, inside

    def _gather_dc(self, octs, cx, cy, sigma, oct_i, base: int = 1, keep=None):
        """Цвет клетки — её среднее по пирамиде оппонентности, безразмерное своим населением, как и форма →
        (цвет, читала ли клетка)."""
        out, inside = self._gather_mean(octs, cx, cy, sigma, oct_i, base, keep)
        n = float(np.sqrt(np.mean(np.abs(out) ** 2)))
        return ((out / n).astype(np.complex64) if n > 1e-9 else out), inside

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
        straight = self._keep(fr, fov_deg, gaze)              # адреса окрестностей прямого взгляда — с геометрией сетки
        if colour:                                            # яркость — тем же левым глазом, из тех же окрестностей
            zl, seen, lm = self._gather(fr.grey, cx, cy, sigma, oct_i, mean=True, keep=straight("grey"))
        else:
            (zl, seen), lm = self._gather(fr.grey, cx, cy, sigma, oct_i, keep=straight("grey")), None
        mono = None
        # вес независимости — на клетку: у одного кольца часть спиц читает острая камера, часть — широкая
        ind = np.broadcast_to(indep[:, None], seen.shape)
        # клетку вне острого кадра читает широкий — та же сетка, свой источник и масштаб (`indep` сам решает,
        # независимо ли измерение)
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gaze)
            # широкую камеру спрашивают только о клетках, которых острая не видит
            wg = self._gather(fr.wide, wx, wy, wsg, woi, mean=lm is not None, only=~seen, keep=straight("wide"))
            zw, wseen = wg[0], wg[1]
            take = (~seen) & wseen
            if take.any():
                zl = np.where(take[:, :, None], zw, zl)
                ind = np.where(take, wind[:, None], ind)     # клетка, взятая широкой, — с её весом, а не всё кольцо
                if lm is not None:
                    lm = np.where(take, wg[2], lm)
                seen = seen | take
                mono = take                      # эти клетки видит только широкая камера
        zl = self._decorrelate(zl) * ind[:, :, None]
        z = zl
        hue, hue_read = ((None, None) if (fr.opp is None or not colour)                 # посадка цвета не читает
                         else self._gather_dc(fr.opp, cx, cy, sigma, oct_i, keep=straight("opp")))
        lum = None
        if lm is not None:
            # контраст Вебера к населению видящих клеток: общая яркость кадра (экспозиция, время суток) выпадает
            mean = float(lm[seen].mean()) if seen.any() else 0.0
            lum = np.where(seen, (lm - mean) / mean if mean > 1e-9 else 0.0, np.nan).astype(np.float32)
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
                     foc, edge, alpha=self._alpha, lum=lum, hue_read=hue_read)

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
_PARVO: "Eye | None" = None


def parvo_eye() -> "Eye":
    """Тонкий путь той же сетчатки (E₂ = 2.5°, `PARVO_HALF_DEG`): форма и поверхности; кадр раскладывается раз
    (`Frames` от сетчатки не зависит), взгляды двух путей ходят по нему."""
    global _PARVO
    if _PARVO is None:
        _PARVO = Eye(PARVO_HALF_DEG)
    return _PARVO


def default_eye() -> "Eye":
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
