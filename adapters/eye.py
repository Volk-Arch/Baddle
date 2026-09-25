"""Глаз: свет → лог-полярная сетчатка от взгляда → габор в собственном масштабе клетки → делительная нормировка
амплитуд → комплексные моды z (`docs/eye.md` §4). Масштаб — не отдельная ось, а эксцентриситет: клетка дальше от
фовеи крупнее, её габор длиннее. Модуль моды несёт «что» (`env`, `colour` → `adapters/thing_field`), биение двух глаз
`beat = z_L·conj(z_R)` — «где» (`disparity` в px → `InnerEye.advance`, сведение `verge`); энергию Σ|z| читает
`saccade_field`.
"""
from __future__ import annotations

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
    """Один проход по кадру → (яркость, оппонентность) — на устройстве (`_torch`): туда уходит сырой свет кадра (uint8, одна
    передача), а яркость, цвет и октавы делаются там же, где их читают клетки. Цвет строится сразу с половины разрешения:
    парво несёт тон, а не край. Серый кадр отдаёт цвет None."""
    torch, dev = _torch()
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev), None
    f = torch.from_numpy(np.require(a[..., :3], requirements=["C", "W"])).to(dev).to(torch.float32)   # один перевод
    grey = (f[..., 0] + f[..., 1] + f[..., 2]) / 3.0          # среднее трёх плоскостей
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    hp = _half(f)
    rh, gh, bh = hp[..., 0], hp[..., 1], hp[..., 2]
    # модуль — насыщенность, аргумент — тон: цветовой круг цикличен, и фаза ему родная; серый кадр — None
    opp = torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return grey, (opp if bool((opp.abs() > 1e-6).any()) else None)


def _grey(frame):
    return _channels(frame, colour=False)[0]       # только яркость: цвет берётся левым кадром


def _half(a):
    """Среднее по 2×2 по первым двум осям (цвет, если есть, — третьей); нечётный край отбрасывается."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    q = a[:h, :w]
    return ((q[0::2, 0::2] + q[0::2, 1::2]) + (q[1::2, 0::2] + q[1::2, 1::2])) * 0.25


def _octaves(g) -> list:
    """Пирамида средним по 2×2 — и сглаживание, и прореживание одним действием."""
    out = [g]
    for _ in range(_OCTAVES - 1):
        a = out[-1]
        if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
            break
        out.append(_half(a))
    return out


_TORCH = None


def _torch():
    """(torch, устройство): сетчатка — параллельный орган, все её клетки читают разом — на видеокарте, если она есть."""
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = (torch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return _TORCH


def _ring_kernels(q) -> tuple:
    """Ядра клеток всех колец разом, на устройстве (`_torch`). Клетка — комплексный габор: гаусс × несущая, λ = 2σ,
    среднее снято — у клетки нет отклика на постоянный свет (центр-окружение, линейно); и гауссиана без несущей — ею
    берутся яркость и цвет (оппонентность живёт в постоянной составляющей клетки, и снять у неё среднее, как у габора,
    значило бы стереть сам цвет). `q` — масштаб клетки в её октаве, σ отсчётов (до 0.001), окрестность — ±max(2,
    round(2.5σ)) отсчётов; окрестности колец стоят в одной — самого крупного кольца, чужие отсчёты у ядра нулевые.
    → (ядра (кольца, окрестность, Re ⊕ Im по ориентациям ⊕ гауссиана), радиус общей окрестности, волновые числа
    несущей k = π/σ)."""
    torch, dev = _torch()
    q = np.array([round(float(v), 3) for v in np.atleast_1d(q)])
    rad = np.array([max(2, int(round(2.5 * v))) for v in q], dtype=float)
    rm = int(rad.max())
    d = torch.arange(-rm, rm + 1, device=dev, dtype=torch.float32)
    y, x = d.repeat_interleave(2 * rm + 1), d.repeat(2 * rm + 1)            # окрестность: строки — y, в строке — x
    qr = torch.as_tensor(np.stack([q, rad]), device=dev, dtype=torch.float32)  # одна передача
    own = qr[1][:, None]
    sup = ((y.abs()[None] <= own) & (x.abs()[None] <= own)).to(torch.float32)   # своя окрестность кольца
    qt = qr[0][:, None]
    g = torch.exp(-(x * x + y * y)[None] / (2.0 * qt * qt)) * sup
    th = torch.arange(ORIENTS, device=dev, dtype=torch.float32) * float(np.pi / ORIENTS)
    ph = (float(np.pi) / qt)[..., None] * (x[None, :, None] * torch.cos(th) + y[None, :, None] * torch.sin(th))
    n = sup.sum(dim=1)[:, None, None]
    re, im = g[..., None] * torch.cos(ph), g[..., None] * torch.sin(ph)
    re = (re - re.sum(dim=1, keepdim=True) / n) * sup[..., None]
    im = (im - im.sum(dim=1, keepdim=True) / n) * sup[..., None]
    ker = torch.cat([re, im, (g / g.sum(dim=1, keepdim=True))[..., None]], dim=2)
    return ker, rm, np.pi / q


_TABLE = None                    # ядра всех масштабов клетки с окрестностью до ±10 отсчётов (σ 2…4.199 шагом 0.001) — на устройстве, раз на процесс


def _bank(q) -> tuple:
    """Ядра колец масштабов `q` (σ отсчётов в своей октаве) → (ядра, радиус общей окрестности): строкой таблицы, если
    масштаб в ней (так живёт видящая клетка — её масштаб в октаве от 2 до 4 с небольшим), иначе — прямо из закона клетки."""
    global _TABLE
    q = np.round(np.asarray(q, dtype=float), 3)
    if q.min() < 2.0 or q.max() > 4.199:
        return _ring_kernels(q)[:2]
    if _TABLE is None:
        _TABLE = _ring_kernels(np.arange(2000, 4200) / 1000.0)[:2]
    torch, dev = _torch()
    return _TABLE[0][torch.as_tensor(np.rint((q - 2.0) * 1000.0).astype(np.int64), device=dev)], _TABLE[1]


def _kernels(sigma: float):
    """Габор одной клетки масштаба `sigma` (`_ring_kernels`) → (ядро (ORIENTS, окрестность), радиус, k, Re ядраᵀ,
    Im ядраᵀ) — прибору, рисующему клетку."""
    ker, rm, k = _ring_kernels([sigma])
    kre, kim = ker[0, :, :ORIENTS].cpu().numpy(), ker[0, :, ORIENTS:2 * ORIENTS].cpu().numpy()
    return (kre + 1j * kim).T.astype(np.complex64), rm, float(k[0]), kre, kim


_PYR: dict = {}                  # id(пирамиды) → (пирамида, буфер на устройстве, смещения октав, формы) — по тождеству


def _pyramid(octs) -> tuple:
    """Пирамида кадра одним буфером на устройстве — октавы подряд, комплексная (цвет) парами (Re, Im); раз на пирамиду,
    по её тождеству (кадр раскладывается раз, взгляды по нему ходят даром) → (буфер, смещения октав, формы октав). Октавы уже
    там (`_channels`): буфер собирается на месте, назад и туда ничего не едет."""
    hit = _PYR.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1:]
    torch, _dev = _torch()
    flat = torch.cat([a.reshape(-1) for a in octs])
    off = np.cumsum([0] + [int(a.numel()) for a in octs[:-1]]).astype(np.int64)
    buf = torch.view_as_real(flat) if flat.is_complex() else flat
    if len(_PYR) >= 8:
        _PYR.pop(next(iter(_PYR)))
    _PYR[id(octs)] = (octs, buf, off, [tuple(a.shape[:2]) for a in octs])
    return buf, off, _PYR[id(octs)][3]


def _cell_px(octs, cx, cy, oct_i, base: int):
    """Клетки в своих октавах: номер октавы кольца, её масштаб, центр клетки в пикселях октавы, ближайший отсчёт и
    «центр в кадре» — для всей сетки разом."""
    o = np.minimum(np.maximum(np.asarray(oct_i, dtype=int) - base, 0), len(octs) - 1)
    sc = np.ldexp(1.0, o + base)
    px, py = cx / sc[:, None], cy / sc[:, None]
    ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
    hw = np.array([tuple(octs[i].shape[:2]) for i in o])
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

    # ── габор клетки: все клетки разом — одно извлечение окрестностей и один матмул ─────────────
    def _plan(self, octs, cx, cy, sigma, oct_i, base: int, only):
        """Сетка → как её клетки читают кадр: адреса окрестностей всех клеток на устройстве (кольца × спицы × окрестность
        самого крупного кольца; край кадра продолжается своим последним отсчётом — зажимом индекса), ядра колец (габор Re ·
        Im ⊕ гауссиана среднего — в той же окрестности, у меньших колец дополнены нулями), перенос несущей в истинный центр
        клетки и видит ли клетка кадр. Геометрия от кадра не зависит — у прямого взгляда план держится с сеткой."""
        torch, dev = _torch()
        o, sc, px, py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
        if only is not None:
            inside = inside & only
        q = np.round(np.maximum(_SIGMA_MIN, np.asarray(sigma, dtype=float) / sc), 3)   # масштаб клетки в её октаве
        q = np.where(inside.any(axis=1), q, _SIGMA_MIN)       # кольцо, не видящее кадра, окрестности не раздувает
        ker, rm = _bank(q)
        k = np.pi / q
        side = 2 * rm + 1
        _buf, off, shapes = _pyramid(octs)
        hw = np.array([shapes[i] for i in o], dtype=float)
        # всё о клетках — одной передачей: сдвиг до истинного центра, ближайший отсчёт, видит ли; о кольцах — волна,
        #   начало октавы в буфере, её высота и ширина
        n = cx.size
        host = np.concatenate([np.stack([px - ipx, py - ipy, ipx, ipy, inside]).ravel(),
                               np.stack([k, off[o], hw[:, 0], hw[:, 1]]).ravel()])
        t = torch.as_tensor(host, device=dev)
        cell, ring = t[:5 * n].view((5,) + cx.shape), t[5 * n:].view(4, -1)
        # ядро стоит в целом отсчёте — несущая переносится в истинный центр клетки плоской волной e^{ik·δ}
        th = torch.arange(ORIENTS, device=dev, dtype=torch.float64) * (np.pi / ORIENTS)
        a = (ring[0][:, None, None] * (cell[0, ..., None] * torch.cos(th) + cell[1, ..., None] * torch.sin(th))).float()
        ramp = torch.complex(torch.cos(a), torch.sin(a))
        # адрес отсчёта окрестности — начало октавы ⊕ строка·ширина ⊕ столбец; строки и столбцы окрестности зажаты порознь
        d = torch.arange(-rm, rm + 1, device=dev)
        h, w = ring[2].long()[:, None, None], ring[3].long()[:, None, None]
        rows = torch.minimum(torch.clamp(cell[3].long()[..., None] + d, min=0), h - 1)
        cols = torch.minimum(torch.clamp(cell[2].long()[..., None] + d, min=0), w - 1)
        idx = ((ring[1].long()[:, None, None] + rows * w)[..., :, None] + cols[..., None, :]).flatten(2)
        return idx, ker, ramp, inside, cell[4] > 0.5

    def _gather_dev(self, octs, cx, cy, sigma, oct_i, base: int = 0, only=None, keep=None) -> tuple:
        """Габоры всех клеток — на устройстве → (z (кольца, спицы, ориентации), средние клеток её гауссианой (кольца, спицы),
        видит ли клетка кадр — на хосте). Все клетки читают кадр разом (`_plan`): окрестности — одним извлечением, отклики —
        одним матмулом на кольцо; среднее читается из ТОЙ ЖЕ окрестности, что и габор. `only` — читать лишь эти клетки
        (широкую камеру спрашивают только о тех, кого острая не видит). `keep` — хранилище геометрии прямого взгляда: план от
        кадра не зависит и держится вместе с сеткой."""
        plan = keep.get("plan") if keep is not None else None
        if plan is None:
            plan = self._plan(octs, cx, cy, sigma, oct_i, base, only)
            if keep is not None:
                keep["plan"] = plan
        idx, ker, ramp, inside, seen = plan
        out = _torch()[0].bmm(_pyramid(octs)[0][idx], ker)                      # (кольца, спицы, Re · Im · среднее)
        z = _torch()[0].complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]) * ramp * seen[..., None]
        return z, out[..., 2 * ORIENTS] * seen, inside

    def _gather(self, octs, cx, cy, sigma, oct_i, base: int = 0, mean: bool = False, only=None, keep=None):
        """То же, что `_gather_dev`, но на хосте → (z, видит ли клетка кадр[, средние]) — прибору, рисующему клетки."""
        z, m, inside = self._gather_dev(octs, cx, cy, sigma, oct_i, base, only, keep)
        z = z.cpu().numpy()
        return (z, inside, m.cpu().numpy()) if mean else (z, inside)

    def _keep(self, fr, fov_deg: float, gaze):
        """Хранилище адресов окрестностей прямого взгляда (взгляд по оси): у него сетка одна на всю жизнь источника, и
        адреса окрестностей его клеток от кадра не зависят. Взгляду в сторону (фиксации) хранилища нет — его сетка своя
        у каждого акта. → функция «имя источника → хранилище его плана» (или None)."""
        if float(gaze[0]) != 0.0 or float(gaze[1]) != 0.0:
            return lambda _name: None
        key = (tuple(fr.shape), round(float(fov_deg), 4), None if fr.wshape is None else tuple(fr.wshape), round(float(fr.wfov), 4))
        store = self._addr.get(key)
        if store is None:
            if len(self._addr) > 4:
                self._addr.clear()
            store = self._addr[key] = {}
        return lambda name: store.setdefault(name, {})

    def _gather_dc(self, octs, cx, cy, sigma, oct_i, base: int = 1, keep=None):
        """Цвет клетки — её среднее по пирамиде оппонентности, безразмерное своим населением, как и форма → (цвет на
        устройстве, читала ли клетка)."""
        torch, dev = _torch()
        plan = keep.get("plan") if keep is not None else None
        if plan is None:
            plan = self._plan(octs, cx, cy, sigma, oct_i, base, None)
            if keep is not None:
                keep["plan"] = plan
        idx, ker, _ramp, inside, seen = plan
        g = ker[..., 2 * ORIENTS:]                                             # гауссиана среднего, (кольца, окрестность, 1)
        buf = _pyramid(octs)[0]
        out = torch.complex(torch.bmm(buf[:, 0][idx], g)[..., 0], torch.bmm(buf[:, 1][idx], g)[..., 0]) * seen
        n = torch.sqrt(torch.mean(out.abs() ** 2))
        return torch.where(n > 1e-9, out / torch.clamp(n, min=1e-12), out), inside

    @staticmethod
    def _decorrelate(z):
        """Делительная нормировка на амплитудах (у фазы делить нечего): знаменатель — энергия клетки ⊕ rms всего
        населения мод, свободного числа нет, и контраст из кода выпадает (на устройстве)."""
        torch, _dev = _torch()
        a = z.abs()
        pop = torch.sqrt(torch.mean(a * a))
        den = pop + torch.sqrt((a * a).sum(dim=2, keepdim=True))
        return z / torch.clamp(den, min=1e-12)


    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = SHARP_CAM[1],
               wide=None, wide_fov: float = WIDE_CAM[1]) -> "Frames":
        """Кадр раскладывается по разу, взгляды ходят по нему даром: пирамида от взгляда не зависит, от него
        зависит только сетка."""
        g, opp = _channels(left)
        rg = None if right is None else _grey(right)          # правый глаз — форма и биение; цвет берётся левым
        wg = None if wide is None else _grey(wide)
        return Frames(_octaves(g), None if opp is None else _octaves(opp),
                      None if rg is None else _octaves(rg), tuple(g.shape), float(fov_deg),
                      None if wg is None else _octaves(wg),
                      None if wg is None else tuple(wg.shape), float(wide_fov))

    def look(self, left, right=None, fov_deg: float = SHARP_CAM[1],
             gaze=(0.0, 0.0), verge: float = 0.0, colour: bool = True) -> Sight:
        """Кадр (⊕ правый) → моды. `gaze` — рад от оси источника, `verge` — угол сведения (рад).
        Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром (`frames`) —
        тогда взгляд по нему бесплатен."""
        torch, dev = _torch()
        fr = left if isinstance(left, Frames) else self.frames(left, right, fov_deg)
        fov_deg = fr.fov
        cx, cy, sigma, oct_i, ecc, indep, foc, edge = self._grid(fr.shape, fov_deg, gaze)
        straight = self._keep(fr, fov_deg, gaze)              # адреса окрестностей прямого взгляда — с геометрией сетки
        # ВЗГЛЯД ЦЕЛИКОМ НА УСТРОЙСТВЕ: моды, слияние камер, нормировка, цвет, яркость и биение делаются там же, где клетки
        #   читали кадр; назад — один перенос в конце (⊗ перенос на каждый сбор, до 09-25: 4 ожидания устройства на взгляд)
        zl, lm, seen = self._gather_dev(fr.grey, cx, cy, sigma, oct_i, keep=straight("grey"))
        mono = None
        # вес независимости — на клетку: у одного кольца часть спиц читает острая камера, часть — широкая
        ind = torch.as_tensor(np.broadcast_to(indep[:, None], seen.shape).astype(np.float32), device=dev)
        # клетку вне острого кадра читает широкий — та же сетка, свой источник и масштаб (`indep` сам решает,
        # независимо ли измерение)
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gaze)
            # широкую камеру спрашивают только о клетках, которых острая не видит
            zw, mw, wseen = self._gather_dev(fr.wide, wx, wy, wsg, woi, only=~seen, keep=straight("wide"))
            take = (~seen) & wseen
            if take.any():
                tk = torch.as_tensor(take, device=dev)
                zl = torch.where(tk[:, :, None], zw, zl)
                ind = torch.where(tk, torch.as_tensor(np.broadcast_to(wind[:, None], take.shape).astype(np.float32),
                                                      device=dev), ind)   # клетка, взятая широкой, — с её весом
                lm = torch.where(tk, mw, lm)
                seen = seen | take
                mono = take                      # эти клетки видит только широкая камера
        zl = self._decorrelate(zl) * ind[:, :, None]
        z = zl
        hue, hue_read = ((None, None) if (fr.opp is None or not colour)                 # посадка цвета не читает
                         else self._gather_dc(fr.opp, cx, cy, sigma, oct_i, keep=straight("opp")))
        lum = None
        if colour:
            # контраст Вебера к населению видящих клеток: общая яркость кадра (экспозиция, время суток) выпадает
            sn = torch.as_tensor(seen, device=dev)
            mean = lm[sn].mean() if seen.any() else torch.zeros((), device=dev)
            lum = torch.where(sn, torch.where(mean > 1e-9, (lm - mean) / torch.clamp(mean, min=1e-12), torch.zeros_like(lm)),
                              torch.full_like(lm, float("nan")))
        beat = None
        if fr.right is not None:
            # правый глаз смотрит в ту же точку мира: его сетка повёрнута на угол сведения, поэтому ноль биения
            # стои́т на горизонте фиксации, а не на бесконечности
            rx, ry, rs, ro, _, ri, _, _ = self._grid(fr.shape, fov_deg, (gaze[0] - verge, gaze[1]))
            zr_raw, _mr, seen_r = self._gather_dev(fr.right, rx, ry, rs, ro)
            zr = self._decorrelate(zr_raw) * torch.as_tensor(ri.astype(np.float32), device=dev)[:, None, None]
            # биение — только где оба глаза видели один источник: периферия одноглаза (широкая камера одна), а клетке,
            # чья правая сетка ушла за кадр, отвечать нечем — `nan`, а не число
            pair = seen & seen_r if mono is None else (seen & seen_r & ~mono)
            pr = torch.as_tensor(pair, device=dev)[:, :, None]
            beat = torch.where(pr, zl * torch.conj(zr), torch.full_like(zl, complex(float("nan"), float("nan"))))
            # перцепт — сложение глаз после сведения: на горизонте фиксации фазы совпадают и складываются, прочь от
            # него гасят друг друга (зона Панума как следствие); среднее, а не сумма — яркость не несёт «есть ли пара»
            z = torch.where(pr, 0.5 * (zl + zr), torch.where(torch.as_tensor(seen, device=dev)[:, :, None], zl, zr))
            seen = seen | seen_r          # клетку, которую видит только правый, тоже держим
            # цвет — одним глазом: в сведённой точке оба видят один цвет
        parts = [torch.view_as_real(z).reshape(-1)]
        for extra in (hue, beat):
            if extra is not None:
                parts.append(torch.view_as_real(extra).reshape(-1))
        if lum is not None:
            parts.append(lum.reshape(-1))
        back = torch.cat(parts).cpu().numpy()                                   # одна передача назад
        n_z = z.numel() * 2
        z_h = back[:n_z].reshape(z.shape + (2,)).view(np.complex64)[..., 0]
        at = n_z
        hue_h = beat_h = lum_h = None
        if hue is not None:
            hue_h = back[at:at + hue.numel() * 2].reshape(hue.shape + (2,)).view(np.complex64)[..., 0]
            at += hue.numel() * 2
        if beat is not None:
            beat_h = back[at:at + beat.numel() * 2].reshape(beat.shape + (2,)).view(np.complex64)[..., 0]
            at += beat.numel() * 2
        if lum is not None:
            lum_h = back[at:at + lum.numel()].reshape(lum.shape)
        return Sight(z_h, hue_h, beat_h, seen, ecc, sigma, (float(gaze[0]), float(gaze[1])), float(verge),
                     foc, edge, alpha=self._alpha, lum=lum_h, hue_read=hue_read)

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
