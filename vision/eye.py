"""Глаз — лог-полярная сетчатка от взгляда, читает пирамиды камер прямо (`vision.optics`): габор масштаба клетки
контрастом против света поля → циклопическая клетка двух глаз → делительная нормировка → моды z (`docs/eye.md` §4).
Масштаб — не ось, а эксцентриситет: дальше от фовеи клетка крупнее и читает грубую октаву; цена — по клеткам, не по точкам.
Модуль — «что» (у мелких клеток ещё светлота и цвет), биение пары — «где»: диспаритет в тангенсе угла и слияние — на
устройстве полю и пути, сведение — `verge_for`;
Σ|z| читает `saccade_field`. Здесь же — анатомия глаза в голове (орбита, покой, свой диапазон).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import TWO_PI
from vision.optics import CAM, OCTAVES, Frames, _to_px, focal, frames, kept, octave_meta, pyramid

ORIENTS = 8          # ориентаций габора (22.5°)
#: части вида узнавания: полос протяжённости вещи × секторов вокруг фовеи (угловое положение детали — Pasupathy & Connor
#:   2001; Brincat & Connor 2004). Замер 10-19 (`carla_live2048`, двойник круга 1 ближайший среди фиксаций круга 0 по линии
#:   взгляда): один пул ориентаций 0.30 · 2 × 4 0.59 · 2 × 6 0.61 · 2 × 12 0.63; 8 секторов по 45° — между измеренными
VIEW_PARTS = (2, 8)

# Сетчатка — постоянная тела в углах: фовея, полуполе и клетка в центре объявлены здесь, кольца и спицы выведены из них
#   (`retina_shape`); камера — только свет, дальше сбора клеток пикселей нет. Сетчатка одна, фовея одна.
# Классов клеток два, как у зверя (карликовые и зонтичные ганглиозные — названо биологией): мелкие — форма, крупные — движение.
FOVEA_HALF_DEG = 2.5       # острота вдвое ниже на E₂ ≈ 2.5° (MAR₀·(1 + e/E₂)) — названо биологией
FIELD_HALF_DEG = 75.0      # полуполе тела (у пары поле/2 + toe; у человека ~90…100°)
_SIGMA_MIN = 2.0           # σ огибающей, отсчёты: мельче — решётка пикселя
FINE_CELL_DEG = 0.088      # парво, клетка в центре: Найквист тончайшего габора камеры 2048 на 90° — выбрано
LARGE_CELL_DEG = 0.70      # магно, клетка в центре: мельче фаза заворачивается ходом мира за кадр — выбрано
EYE_ORBIT_DEG = 45.0       # ход глаза в голове (у человека ~±45°; дальше доворачивает голова); тела, не кадра
EYE_REST_DEG = 2.0         # покой — чуть ниже прямого, база звена; анатомия, не прожитое (Heuer & Owens 1989)
EYE_RANGE_DEG = 15.0       # ход глаза без головы; анатомия, не прожитое (Freedman & Sparks 1997; Stahl 1999)


def retina_shape(fovea_half_deg: float = FOVEA_HALF_DEG, field_half_deg: float = FIELD_HALF_DEG,
                 cell_deg: float = FINE_CELL_DEG) -> tuple:
    """(колец, спиц), выведено из оптики тела; клетка квадратна: k = ln(1 + ext/thf), RINGS = k / ln(1 + cell/thf),
    SPOKES = 2π·RINGS/k."""
    k = np.log(1.0 + field_half_deg / fovea_half_deg)
    rings = max(4, int(round(k / np.log(1.0 + cell_deg / fovea_half_deg))))
    return rings, max(8, int(round(TWO_PI * rings / k)))


RINGS, SPOKES = retina_shape(cell_deg=LARGE_CELL_DEG)     # крупные клетки — путь движения
_BAND_EDGES = (0, RINGS // 3, 2 * RINGS // 3, RINGS)   # три полосы колец — ступени хода мира
_DISP_GRID = 81                 # точек сетки диспаритета на ±σ клетки


class Sight:
    """Что глаз отдаёт за один взгляд."""

    __slots__ = ("z", "seen", "ecc", "alpha", "gaze", "verge", "edge", "_disp", "dev", "fine", "source")

    def __init__(self, z, disp, seen, ecc, gaze, verge, edge, alpha):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды
        # (RINGS, SPOKES) — диспаритет пары в тангенсе оси головы, tg tx_L − tg tx_R (= B/Z); `nan` — тоньше полуточки кадра
        #   у оси камеры; None — пары нет; пикселей наружу нет
        self._disp = disp
        self.seen = seen            # (RINGS, SPOKES) bool — клетка в кадре
        self.ecc = ecc              # (RINGS,) рад — эксцентриситет кольца
        self.alpha = alpha          # (SPOKES,) рад — азимут спицы
        self.source = None          # геометрия источника (`source_of`) — ключ свидетелей пути
        self.gaze = gaze            # (2,) рад в системе головы
        self.verge = float(verge)   # рад
        self.edge = edge            # (RINGS+1,) рад — границы колец
        self.dev = None             # моды на устройстве — ходу того, что движется само (`InnerEye.moved`)
        self.fine = None            # `Form` того же взгляда или None

    @property
    def paired(self) -> bool:
        """Пришла ли пара кадров — у взгляда есть диспаритет; без неё `verge_for` — 0."""
        return self._disp is not None

    def verge_for(self, gaze) -> float:
        """Сведение, рад, для направления `gaze` — грубая ступень лестницы: диспаритет клетки этого взгляда, чьё поле
        направление вмещает (`cell_of`); 0 без пары и вне поля."""
        if self._disp is None:
            return 0.0
        r, k, ok = cell_of(default_eye(), float(gaze[0]) - float(self.gaze[0]), float(gaze[1]) - float(self.gaze[1]))
        if not ok:
            return 0.0
        d = float(self._disp[r, k])
        # диспаритет мерен у азимута левого глаза (+½ сведения)
        axl = float(self.gaze[0]) + float(self.ecc[r]) * float(np.cos(self.alpha[k])) + 0.5 * self.verge
        return 0.0 if not np.isfinite(d) else float(axl - np.arctan(np.tan(axl) - d))


def cell_dirs(r, alpha, gaze=None) -> tuple:
    """Клетки (кольца × спицы) → направления (x, y), рад: радиус `r` по спице `alpha` ⊕ `gaze` (без него — от оси).
    Одно тело закона на дом; обратный ему — `cell_of`."""
    r = np.asarray(r, dtype=float)[:, None]
    ax = r * np.cos(alpha)[None, :]
    ay = r * np.sin(alpha)[None, :]
    if gaze is None:
        return ax, ay
    return float(gaze[0]) + ax, float(gaze[1]) + ay


def cell_of(eye, x, y) -> tuple:
    """Обратный `cell_dirs`: направления (x, y), рад от взгляда → клетка класса `eye`, чьё поле направление ВМЕЩАЕТ (кольцо —
    между своими краями, спица — ± полшага; ⊗ ближайший центр в угле — не метрика карты) → (кольцо, спица, внутри ли поля);
    вне поля кольцо зажато к крайнему."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r = np.searchsorted(np.asarray(eye.edge, dtype=float), np.hypot(x, y), side="right") - 1
    inside = (r >= 0) & (r < eye.rings)
    spoke = np.remainder(np.floor(np.remainder(np.arctan2(y, x), TWO_PI) / (TWO_PI / eye.spokes) + 0.5).astype(np.int64),
                         eye.spokes)
    return np.clip(r, 0, eye.rings - 1), spoke, inside


def parent_cells(coarse, fine) -> np.ndarray:
    """Крупная клетка класса `coarse` над каждой мелкой класса `fine` — та, чьё поле вмещает центр мелкой (`cell_of`) →
    (кольца, спицы) мелких: плоский индекс крупной."""
    pr, pk, _in = cell_of(coarse, *cell_dirs(fine.ecc_of(), fine.alpha))
    return pr * coarse.spokes + pk


def _ring_kernels(q) -> tuple:
    """Ядра колец: габор (λ = 2σ, среднее снято — на постоянный свет не отвечает) ⊕ гауссиана (свет и цвет: снять у неё
    среднее — стереть цвет); `q` — σ, отсчёты (до 0.001), окрестность ±max(2, round(2.5σ)) в общей самого крупного кольца
    → (ядра, радиус окрестности, k = π/σ)."""
    torch, dev = torch_device()
    q = np.array([round(float(v), 3) for v in np.atleast_1d(q)])
    rad = np.array([max(2, int(round(2.5 * v))) for v in q], dtype=float)
    rm = int(rad.max())
    d = torch.arange(-rm, rm + 1, device=dev, dtype=torch.float32)
    y, x = d.repeat_interleave(2 * rm + 1), d.repeat(2 * rm + 1)            # строки — y, в строке — x
    qr = torch.as_tensor(np.stack([q, rad]), device=dev, dtype=torch.float32)
    own = qr[1][:, None]
    sup = ((y.abs()[None] <= own) & (x.abs()[None] <= own)).to(torch.float32)   # своя окрестность кольца
    qt = qr[0][:, None]
    # огибающая единичной суммы: отклик — контраст на телесный угол клетки
    g = torch.exp(-(x * x + y * y)[None] / (2.0 * qt * qt)) * sup
    g = g / g.sum(dim=1, keepdim=True)
    th = torch.arange(ORIENTS, device=dev, dtype=torch.float32) * float(np.pi / ORIENTS)
    ph = (float(np.pi) / qt)[..., None] * (x[None, :, None] * torch.cos(th) + y[None, :, None] * torch.sin(th))
    n = sup.sum(dim=1)[:, None, None]
    re, im = g[..., None] * torch.cos(ph), g[..., None] * torch.sin(ph)
    re = (re - re.sum(dim=1, keepdim=True) / n) * sup[..., None]
    im = (im - im.sum(dim=1, keepdim=True) / n) * sup[..., None]
    ker = torch.cat([re, im, g[..., None]], dim=2)
    return ker, rm, np.pi / q


def _adapted(z, lum):
    """Вебер (ΔL/L): моды / (светлота поля клетки ⊕ населения глаза — полунасыщение Наки — Раштона), глаза порознь,
    до сложения (Shapley & Enroth-Cugell 1984; Rieke & Rudd 2009). Без света — ноль."""
    torch, _dev = torch_device()
    lit = (lum > 0.0).to(lum.dtype)
    pop = (lum * lit).sum() / torch.clamp(lit.sum(), min=1.0)
    return torch.where(lum[..., None] > 0.0, z / torch.clamp(lum + pop, min=1e-12)[..., None], torch.zeros_like(z))


def _decorrelate_t(z):
    """Делительная нормировка амплитуд: / (энергия клетки ⊕ rms населения) — свободного числа нет, контраст выпадает."""
    torch, _dev = torch_device()
    a2 = z.real * z.real + z.imag * z.imag
    den = torch.sqrt(a2.mean()) + torch.sqrt(a2.sum(dim=2, keepdim=True))
    return z / torch.clamp(den, min=1e-12)


_DISP_T = None                   # (сетка ±1, фазы ориентаций на ней), раз на процесс


def _disparity_t(beat, sg, shift):
    """Биение → (сдвиг правого против левого, рад ⊕ `shift`; слияние = вершина / Σ_θ|b|): сетка ±σ при k = π/σ даёт
    k·g = π·u на всех клетках, вершина Re Σ_θ b·e^{−iπu·cosθ} по u; `sg` — σ клетки, рад; без пары — `nan`."""
    global _DISP_T
    torch, dev = torch_device()
    if _DISP_T is None:
        th = torch.arange(ORIENTS, device=dev, dtype=torch.float64) * (np.pi / ORIENTS)
        u = torch.linspace(-1.0, 1.0, _DISP_GRID, device=dev, dtype=torch.float64)
        _DISP_T = (u, torch.exp(-1j * np.pi * torch.cos(th)[:, None].to(torch.complex128) * u[None, :]))
    u, table = _DISP_T
    sc = (beat.to(torch.complex128) @ table).real
    ok = torch.isfinite(sc).all(dim=2)
    idx = torch.argmax(torch.where(ok[..., None], sc, torch.full_like(sc, -float("inf"))), dim=2)
    nan = torch.full_like(sc[..., 0], float("nan"))
    amp = torch.abs(beat).double().sum(dim=2)
    fuse = torch.where(ok & (amp > 1e-12), sc.gather(2, idx[..., None])[..., 0] / torch.clamp(amp, min=1e-12), nan)
    return torch.where(ok, sg * u[idx], nan) + shift, fuse


def _weights(zl, zr, sl, sr, cl, cr) -> tuple:
    """Межглазный контроль усиления (Ding & Sperling 2006): вес = покрытие × (энергия ⊕ уровень); глаза равны, главного нет
    → (wl, wr), Σ = 1, где видит хоть один."""
    torch, _dev = torch_device()
    el, er = (zl.abs() ** 2).sum(dim=-1), (zr.abs() ** 2).sum(dim=-1)
    lev = 0.5 * (el * sl).sum() / torch.clamp(sl.sum(), min=1) + 0.5 * (er * sr).sum() / torch.clamp(sr.sum(), min=1)
    a = torch.clamp(cl, 0.0, 1.0) * sl * (el + lev)
    b = torch.clamp(cr, 0.0, 1.0) * sr * (er + lev)
    tot = a + b
    some = tot > 0.0
    one = torch.where(some, tot, torch.ones_like(tot))
    return torch.where(some, a / one, torch.zeros_like(tot)).float(), torch.where(some, b / one, torch.zeros_like(tot)).float()


def _cyc_modes(zl, zr, wl, wr):
    """Циклопическая клетка — линейная сумма глаз весами (Ohzawa, DeAngelis & Freeman 1990): несливаемое теряет энергию,
    а не перескакивает фазой."""
    return wl[..., None] * zl + wr[..., None] * zr


def _percept(zl, zr, sl, sr, cl, cr, ind, ri, sg, shift) -> tuple:
    """Циклопическая клетка весом независимости глаз (`ind`, `ri`) → (моды, диспаритет, слияние — из биения глаз,
    нормированных порознь, где видят оба, иначе `nan`); без правого — (моды, None, None)."""
    torch, _dev = torch_device()
    if zr is None:
        return _decorrelate_t(zl) * ind[..., None], None, None
    wl, wr = _weights(zl, zr, sl, sr, cl, cr)
    z = _decorrelate_t(_cyc_modes(zl, zr, wl, wr)) * (wl * ind + wr * ri)[..., None]
    zln, zrn = _decorrelate_t(zl) * ind[..., None], _decorrelate_t(zr) * ri[..., None]
    beat = torch.where((sl & sr)[..., None], zln * torch.conj(zrn), torch.full_like(zln, float("nan")))
    disp, fuse = _disparity_t(beat, sg, shift)
    return z, disp, fuse


def _to_cam(geo, k: int, tx, ty) -> tuple:
    """Направления головы (рад) → точки кадра камеры `k` (`_to_px`) ⊕ лежат ли в кадре."""
    torch, _dev = torch_device()
    x, y, far, _r = _to_px(geo.cams[k], geo.f, geo.w, geo.h, tx, ty)
    inside = (~far) & (x >= 0.0) & (x <= geo.w - 1.0) & (y >= 0.0) & (y <= geo.h - 1.0)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), inside


def _jacobian(geo, k: int, ax, ay, spacing) -> tuple:
    """Клетки в углах головы (центр `ax`, `ay`; шаг `spacing`, рад) → кадр камеры `k` и якобиан `_to_px` на шаг — три
    проекции одним вызовом: клетка читает свой угловой размер, где бы ни лежала → (x0, y0, видит ли центр, jxx, jxy, jyx,
    jyy — (…, 1), шаг отсчёта в точках кадра)."""
    torch, _dev = torch_device()
    sp = spacing.double().expand_as(ax)
    x, y, seen = _to_cam(geo, k, torch.stack((ax, ax + sp, ax)), torch.stack((ay, ay, ay - sp)))
    jxx, jxy, jyx, jyy = (t.float()[..., None] for t in (x[1] - x[0], y[1] - y[0], x[2] - x[0], y[2] - y[0]))
    return x[0], y[0], seen[0], jxx, jxy, jyx, jyy, torch.sqrt(torch.clamp((jxx * jyy - jxy * jyx).abs(), min=1.0))[..., 0]


def _lattice(geo, jac, d) -> tuple:
    """Решётка клетки (`d` — строки вниз, в строке вправо) по якобиану `_jacobian` в кадре камеры → (X, Y, в кадре ли)."""
    x0, y0, seen, jxx, jxy, jyx, jyy, _pitch = jac
    n = d.numel()
    dy, dx = d.repeat_interleave(n).float(), d.repeat(n).float()
    X = x0.float()[..., None] + jxx * dx + jyx * dy
    Y = y0.float()[..., None] + jxy * dx + jyy * dy
    return X, Y, seen[..., None] & (X >= 0.0) & (X <= geo.w - 1.0) & (Y >= 0.0) & (Y <= geo.h - 1.0)


def _octave(octs, pitch, base: int = 0) -> tuple:
    """Клетке — октава `octs`, где её шаг отсчёта `pitch` равен точке октавы (ложного узора нет); `base` — первая октава
    пирамиды (цвет — 1) → (начало октавы, масштаб, высота, ширина) — (…, 1) на клетку."""
    torch, _dev = torch_device()
    off, hw = octave_meta(octs)
    o = torch.clamp(torch.floor(torch.log2(pitch)) - base, 0.0, float(off.numel() - 1)).long()
    return off[o].long()[..., None], torch.pow(2.0, (o + base).float())[..., None], hw[o, 0].float()[..., None], \
        hw[o, 1].float()[..., None]


def _address(oc, X, Y, near: bool = False) -> tuple:
    """Решётка → адреса в октаве клетки (`_octave`); за краем — край; `near` — ближайшая (цвет) → (адрес, ширина, fx, fy)
    или (адрес, None×3)."""
    torch, _dev = torch_device()
    off, sc, hh, ww = oc
    Xo = torch.minimum(torch.clamp((X - 0.5 * (sc - 1.0)) / sc, min=0.0), ww - 1.001)
    Yo = torch.minimum(torch.clamp((Y - 0.5 * (sc - 1.0)) / sc, min=0.0), hh - 1.001)
    if near:
        return off + torch.round(Yo).long() * ww.long() + torch.round(Xo).long(), None, None, None
    xf, yf = torch.floor(Xo), torch.floor(Yo)
    return off + yf.long() * ww.long() + xf.long(), ww.long(), Xo - xf, Yo - yf


def _sample_plan(geo, k: int, ax, ay, spacing, d, octs, base: int = 0) -> tuple:
    """`_jacobian` ⊕ `_lattice` ⊕ `_octave` ⊕ `_address` → (адрес, ширина октавы, fx, fy, в кадре ли)."""
    jac = _jacobian(geo, k, ax, ay, spacing)
    X, Y, inside = _lattice(geo, jac, d)
    return _address(_octave(octs, jac[7], base), X, Y) + (inside,)


def _sampled(buf, plan):
    """Отсчёты по плану — билинейно; без долей — ближайшей точкой."""
    i, w, fx, fy, _in = plan
    if w is None:
        return buf[i]
    if buf.dim() > 1:
        fx, fy = fx[..., None], fy[..., None]
    a, b, c, d = buf[i], buf[i + 1], buf[i + w], buf[i + w + 1]
    return (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy


_MAP_SIGMA = 2.0 * _SIGMA_MIN    # σ ядра крупной клетки, отсчёты (½…1 точки кадра)
_KER = None                      # (ядро σ = _MAP_SIGMA, смещения окрестности), раз на процесс


def _map_kernel() -> tuple:
    """→ `_KER`."""
    global _KER
    if _KER is None:
        torch, dev = torch_device()
        ker, rm, _k = _ring_kernels([_MAP_SIGMA])
        _KER = (ker[0], torch.arange(-rm, rm + 1, device=dev, dtype=torch.float64))
    return _KER


def _map_plan(geo, k: int, ax, ay, ms, octs) -> tuple:
    """Крупная клетка: ядро изотропно в углах головы, σ кольца — каким глаз читает эту камеру (`ms` — `Eye._map_sig`:
    не мельче остроты `_SIGMA_MIN`/f и не крупнее верхней октавы); отсчёты билинейно — фаза до доли точки; глаза
    сравниваются точка в точку в угле зрения (Barlow, Blakemore & Pettigrew 1967; Cumming & DeAngelis 2001) → (план, σ
    клетки, рад, вес независимости)."""
    _ker, d = _map_kernel()
    plan = _sample_plan(geo, k, ax, ay, (ms.sl / _MAP_SIGMA).expand_as(ax), d, octs)
    return plan, ms.sl.expand_as(ax), ms.indep.expand_as(ax)


def _map_read(octs, plan) -> tuple:
    """Крупные клетки по плану → (моды, `_adapted`; свет клетки; доля её поля в кадре)."""
    ker, _d = _map_kernel()
    out = _sampled(pyramid(octs)[0], plan) @ ker
    cover = plan[4].to(out.dtype) @ ker[:, 2 * ORIENTS]
    z = _adapted(torch_device()[0].complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]), out[..., 2 * ORIENTS])
    return z, out[..., 2 * ORIENTS], cover




class Form:
    """Путь формы — мелкие клетки (парво) прямого взгляда, на устройстве; стоячим полем не держатся (ход мира за кадр
    заворачивает фазу) — их держат путь и `InnerEye` той же записью; взгляду наружу — вид у мест (`view_at`)."""

    __slots__ = ("z", "hue")

    def __init__(self, z, hue):
        self.z = z                  # (кольца, спицы, ориентации) complex — моды
        self.hue = hue              # (кольца, спицы) complex или None — оппонентный цвет


class Eye:
    """Один класс клеток сетчатки, без состояния между взглядами; `cell_deg` — клетка в центре."""

    def __init__(self, cell_deg: float = LARGE_CELL_DEG, fovea_half_deg: float = FOVEA_HALF_DEG,
                 field_half_deg: float = FIELD_HALF_DEG):
        self.rings, self.spokes = retina_shape(fovea_half_deg, field_half_deg, cell_deg)
        self.thf = float(np.radians(fovea_half_deg))
        self.ext = float(np.radians(field_half_deg))
        self._alpha = np.arange(self.spokes) * TWO_PI / self.spokes
        self._theta = np.arange(ORIENTS) * np.pi / ORIENTS
        self._ang = self._angles(self.ext)
        self._geo = None                         # `_geom_t`
        self._ring_cache: dict = {}              # `_rings`, раз на источник

    # ── сетчатка: углы объявляются здесь и только здесь
    def _angles(self, ext: "float | None" = None):
        """θ(u) = thf·(e^{u·k} − 1), k = ln(1 + ext/thf) → (центры, границы колец), рад; `ext` — полуполе тела, не кадра
        (у́же кадр — `seen = False`)."""
        e = self.ext if ext is None else float(ext)
        k = np.log(1.0 + e / self.thf)
        u = np.linspace(0.0, 1.0, self.rings + 1)
        edge = self.thf * (np.exp(u * k) - 1.0)
        return 0.5 * (edge[:-1] + edge[1:]), edge

    def _geom_t(self) -> SimpleNamespace:
        """Углы клеток на устройстве, раз на класс: эксцентриситет колец ⊕ косинус и синус спиц."""
        if self._geo is not None:
            return self._geo
        torch, dev = torch_device()
        a = self._alpha
        t = torch.as_tensor(np.concatenate([self._ang[0], np.cos(a), np.sin(a)]), dtype=torch.float64, device=dev)
        ecc_t, ca, sa = torch.split(t, [self.rings, self.spokes, self.spokes])
        self._geo = SimpleNamespace(ecc=ecc_t, ca=ca, sa=sa)
        return self._geo

    def _grid_t(self, geo, gaze, k: int = 0) -> tuple:
        """Взгляд `gaze` (рад, тензор (2,)) → (ax, ay, видит ли камера `k`)."""
        c = self._geom_t()
        ax, ay = gaze[0] + c.ecc[:, None] * c.ca, gaze[1] + c.ecc[:, None] * c.sa
        return ax, ay, _to_cam(geo, k, ax, ay)[2]

    @property
    def alpha(self) -> np.ndarray:
        """(SPOKES,) углы спиц, рад."""
        return self._alpha

    @property
    def edge(self) -> np.ndarray:
        """(RINGS + 1,) края колец, рад."""
        return self._ang[1]

    @property
    def theta(self) -> np.ndarray:
        """(ORIENTS,) ориентации клеток, рад."""
        return self._theta

    def area(self) -> np.ndarray:
        """(RINGS,) телесный угол клетки кольца, ср: пояс сферы между краями кольца, делённый на спицы — им поле, вид и волна
        группировки весят клетки (плоское e·Δe·dα завышало периферию на 26 % у 75°)."""
        edge = np.asarray(self.edge, dtype=float)
        return TWO_PI * (np.cos(edge[:-1]) - np.cos(edge[1:])) / float(self.spokes)

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — тела, от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: все клетки разом
    def _rings(self, geo) -> SimpleNamespace:
        """Кольца мелких клеток, раз на источник: октава, ядро — σ своего кольца в отсчётах октавы (q = σ/2^октава, до
        0.001; строка ядра — σ своего кольца, раз на источник), группы по окрестности ядра ±round(2.5q) → (groups, indep)."""
        torch, dev = torch_device()
        key = geo.key
        hit = self._ring_cache.get(key)
        if hit is not None:
            return hit
        sigma, indep = self._reads(geo)
        oc = np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)), 0.0, OCTAVES - 1)
        sc = 2.0 ** oc
        q = np.round(np.maximum(sigma / sc, _SIGMA_MIN), 3)
        uq, inv = np.unique(q, return_inverse=True)
        ker_t, rm, _k = _ring_kernels(uq)
        rad = np.maximum(2, np.round(2.5 * q)).astype(int)                       # своя окрестность ядра кольца
        side = 2 * rm + 1
        groups, order, lo = [], [], 0
        for r in sorted(set(rad.tolist())):
            idx = np.flatnonzero(rad == r)
            dd = np.arange(-r, r + 1)
            crop = ((dd[:, None] + rm) * side + (dd[None, :] + rm)).ravel()
            groups.append((torch.as_tensor(idx, device=dev), torch.as_tensor(dd, device=dev, dtype=torch.float64),
                           ker_t[torch.as_tensor(inv[idx], device=dev)][:, torch.as_tensor(crop, device=dev), :],
                           slice(lo, lo + idx.size)))
            order.append(idx)
            lo += idx.size
        order = np.concatenate(order)                                           # кольца по группам: группа — срез
        hit = self._ring_cache[key] = SimpleNamespace(groups=groups, order=torch.as_tensor(order, device=dev),
                                                      spacing=torch.as_tensor((sc[order] / geo.f)[:, None], device=dev),
                                                      indep=torch.as_tensor(indep, device=dev))
        return hit

    def _ang_sig(self) -> np.ndarray:
        """σ клетки сетчатки у кольца, рад: ½√(ширина кольца × хорда спицы) — от источника не зависит (камерой его зажимает
        `_reads`)."""
        ecc, edge = self._ang
        return 0.5 * np.sqrt(np.diff(edge) * 2.0 * ecc * np.sin(np.pi / self.spokes))

    def _reads(self, geo) -> tuple:
        """ЧТЕНИЕ КАМЕРЫ ИСТОЧНИКА `geo` у колец класса — факт источника × сетчатки, известный до всякого взгляда: σ сетчатки
        в точках кадра, не тоньше остроты камеры (`_SIGMA_MIN` точек) и не крупнее верхней октавы пирамиды, ⊕ вес
        независимости отсчётов (тоньше остроты соседние точки зависимы) → (σ, точек; indep)."""
        nat = self._ang_sig() * geo.f
        return np.clip(nat, _SIGMA_MIN, _MAP_SIGMA * 2.0 ** (OCTAVES - 1)), np.minimum(nat / _SIGMA_MIN, 1.0)

    def _map_sig(self, geo) -> SimpleNamespace:
        """σ, КАКИМ ГЛАЗ ЧИТАЕТ КАМЕРУ ИСТОЧНИКА, у кольца крупных клеток: σ сетчатки, зажатый остротой камеры (`_SIGMA_MIN`
        точек) и верхней октавой, ⊕ вес независимости отсчётов — факт источника × сетчатки, известный до всякого взгляда; раз
        на источник, на хосте прежде всякой записи → (host — рад (кольца,), sl — на устройстве (кольца, 1), indep)."""
        key = ("map", geo.key)
        hit = self._ring_cache.get(key)
        if hit is not None:
            return hit
        torch, dev = torch_device()
        sig, indep = self._reads(geo)
        sl = sig / geo.f
        hit = self._ring_cache[key] = SimpleNamespace(host=sl, sl=torch.as_tensor(sl[:, None], device=dev),
                                                      indep=torch.as_tensor(indep[:, None], device=dev))
        return hit

    def parent_of(self, fine: "Eye") -> "object":
        """Крупная клетка над каждой мелкой классом `fine` (плоский индекс, на устройстве; раз на пару классов): кольцо и спица
        крупной, в которую ложится центр мелкой (`cell_of`)."""
        key = ("parent", id(fine))
        hit = self._ring_cache.get(key)
        if hit is None:
            torch, dev = torch_device()
            hit = self._ring_cache[key] = torch.as_tensor(parent_cells(self, fine).reshape(-1), dtype=torch.long, device=dev)
        return hit

    def read_sigma(self, geo) -> np.ndarray:
        """(RINGS,) σ, каким глаз читает камеру источника `geo` у каждого кольца, рад (`_map_sig`)."""
        return self._map_sig(geo).host

    def _plan(self, geo, k: int, grid, pyramids) -> dict:
        """Где класс читает камеру `k`: якобиан и октава каждой клетки — всех колец разом, решётка и адреса в `pyramids`
        ((октавы, base) или None) — на группу колец (её срез) → {groups, seen, indep}."""
        ax, ay, seen = grid
        rs = self._rings(geo)
        jac = _jacobian(geo, k, ax[rs.order], ay[rs.order], rs.spacing)
        octs = [None if pm is None else _octave(pm[0], jac[7], pm[1]) for pm in pyramids]
        groups = []
        for ridx, d, ker, part in rs.groups:
            X, Y, inside = _lattice(geo, tuple(t[part] for t in jac), d)
            groups.append((ridx, ker, inside, [None if oc is None else _address(tuple(t[part] for t in oc), X, Y, pm[1] > 0)
                                               for oc, pm in zip(octs, pyramids)]))
        return {"groups": groups, "seen": seen, "indep": rs.indep}

    # ── кадр ⊕ взгляд
    def look(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
             fine: "Eye | None" = None) -> Sight:
        """`launch` ⊕ `sight_of`."""
        return self.sight_of(self.launch(left, right, fov_deg, gaze, verge, fine))

    def launch(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
               fine: "Eye | None" = None) -> SimpleNamespace:
        """Кадр (⊕ правый; `Frames` — даром, сырые — ровной дырочной парой) → моды класса у взгляда `gaze` при сведении
        `verge` (рад); `fine` — мелкие клетки. Тело — то же, что у взгляда мига (`look_spec`), прямо, вне записи — пробам и
        картинкам; наружу снимает `sight_of`. → (out, fr, g, v, fine)."""
        torch, dev = torch_device()
        fr = left if isinstance(left, Frames) else frames(left, right, fov_deg)
        g, v = (float(gaze[0]), float(gaze[1])), float(verge)
        out = self.look_spec(fr, fine).fn(torch.tensor((g[0], g[1], v), dtype=torch.float64, device=dev))
        return SimpleNamespace(out=out, fr=fr, g=g, v=v, fine=fine)

    def look_spec(self, fr, fine: "Eye | None" = None) -> SimpleNamespace:
        """ВЗГЛЯД МИГА — одно тело на всякий взгляд: «где ⊕ прочесть» (`_where` ⊕ `_read_look`) кадров `fr` — `fn(inp)`, inp —
        взгляд ⊕ сведение на устройстве; шаг поля впитывает его в той же записи (`InnerEye.step`). Ключ записи — у раскладки,
        разложенной записью устройства (`optics._recorded`: буферы октав по постоянным адресам; ключ — класс, мелкие, буферы,
        оптика, есть ли цвет), с буферами, которые запись держит сама; иначе (не видеокарта, кадр не uint8 трёх плоскостей)
        ключа нет — тело идёт прямо. → (key, fn, hold)."""
        torch, dev = torch_device()

        def fn(inp):
            return self._read_look(fr, self._where(fr, inp, fine), inp, fine)
        srcs = [o for o in (fr.grey, fr.opp if fine is not None else None, fr.right,
                            fr.ropp if fine is not None else None) if o is not None]   # цвет — мелким клеткам
        held = [kept(o) for o in srcs]
        if dev.type != "cuda" or any(k is None for k in held):
            return SimpleNamespace(key=None, fn=fn, hold=[])
        key = (id(self), None if fine is None else id(fine), tuple(id(k[1]) for k in held), fr.optics, fr.opp is not None)
        # буферы октав запись держит сама: вытесненный адрес достался бы новому
        return SimpleNamespace(key=key, fn=fn, hold=[(octave_meta(o), pyramid(o)[0]) for o in srcs])

    def sight_of(self, h) -> Sight:
        """Взгляд (`launch` или выход записи мига) → `Sight`, одной передачей назад."""
        out, fr, g, v, fine = h.out, h.fr, h.g, h.v, h.fine
        row = out["row"].cpu().numpy()
        r, sp = self.rings, self.spokes
        at = 0

        def take(n):
            nonlocal at
            a = row[at:at + n]
            at += n
            return a

        def modes(shape):
            return take(2 * int(np.prod(shape))).view(np.complex128).reshape(shape).astype(np.complex64)
        z = modes((r, sp, ORIENTS))
        disp = take(r * sp).reshape(r, sp) if fr.right is not None else None
        seen = take(r * sp).reshape(r, sp) > 0.5
        ecc, edge = self._ang
        sight = Sight(z, disp, seen, ecc, g, v, edge, self._alpha)
        sight.source = source_of(fr)
        sight.dev = out["z"]
        if fine is not None:
            sight.fine = Form(out["fz"], out["fhue"])
        return sight

    def _where(self, fr, inp, fine) -> dict:
        """Где читает взгляд `inp` (Δx, Δy, сведение): глаза поровну (закон Геринга: левый +½, правый −½; ноль биения — на
        горизонте фиксации), каждый своей камерой; планы крупных (магно ахроматично) и мелких клеток (светлота и цвет)."""
        torch, _dev = torch_device()
        g, verge = inp[:2], inp[2]
        geo = fr.geo
        ms = self._map_sig(geo)
        gl, gr = torch.stack((g[0] + 0.5 * verge, g[1])), torch.stack((g[0] - 0.5 * verge, g[1]))
        lg = self._grid_t(geo, gl, 0)
        w = {"grid": lg, "big": _map_plan(geo, 0, lg[0], lg[1], ms, fr.grey)}
        if fr.right is not None:
            rg = self._grid_t(geo, gr, 1)
            w["rgrid"], w["rbig"] = rg, _map_plan(geo, 1, rg[0], rg[1], ms, fr.right)
        if fine is not None:
            lgrid = fine._grid_t(geo, gl, 0)
            f = {"left": fine._plan(geo, 0, lgrid, ((fr.grey, 0), None if fr.opp is None else (fr.opp, 1))),
                 "lgrid": lgrid}
            if fr.right is not None:
                # правый глаз мелких клеток читает там, куда крупная пара кладёт точку мира левой клетки (`_read_form`)
                f["right"] = ((fr.right, 0), None if fr.ropp is None else (fr.ropp, 1))
            w["fine"] = f
        return w

    def _read_look(self, fr, w, inp, fine) -> dict:
        """Крупные клетки глаз (`_map_read`) → `_percept`; диспаритет — tg tx_L − tg tx_R (= B/Z при любом развороте глаз) из
        сдвига у азимута клетки левого глаза, тоньше полуточки кадра — `nan` → {row наружу (перцепт · диспаритет · видит ли),
        z, seen, disp, fuse — полю и пути на устройстве ⊕ форма}."""
        torch, _dev = torch_device()
        geo = self._geom_t()
        plan, sl, ind = w["big"]
        lseen = w["grid"][2]
        zl, _m, cl = _map_read(fr.grey, plan)
        zl = zl * lseen[..., None]
        zr = rseen = ri = cr = None
        seen = lseen
        if "rgrid" in w:
            rplan, _sr, ri = w["rbig"]
            rseen = w["rgrid"][2]
            zr, _m, cr = _map_read(fr.right, rplan)
            zr = zr * rseen[..., None]
            seen = lseen | rseen
        z, disp, fuse = _percept(zl, zr, lseen, rseen, cl, cr, ind.float(), None if ri is None else ri.float(), sl, inp[2])
        if disp is not None:
            ax = inp[0] + 0.5 * inp[2] + geo.ecc[:, None] * geo.ca          # азимут клетки левого глаза в голове
            disp = torch.where(disp.abs() * fr.geo.f >= 0.5, torch.tan(ax) - torch.tan(ax - disp),
                               torch.full_like(disp, float("nan")))
        row = [t for t in (z, disp, seen) if t is not None]
        out = {"row": torch.cat([(torch.view_as_real(t) if t.is_complex() else t).reshape(-1).to(torch.float64) for t in row]),
               "z": z, "seen": seen, "disp": disp, "fuse": fuse}
        if fine is not None:
            out.update(fine._read_form(fr, w["fine"], (disp, inp[2], self.parent_of(fine))))
        return out

    def _read_form(self, fr, w, seed) -> dict:
        """Путь формы: правый глаз читает там, куда крупная пара (`seed`: диспаритет крупных клеток, B/Z в тангенсе; сведение;
        родитель мелкой клетки) кладёт точку мира левой клетки, — сдвиг позицией по родителю, остаток — фазой (гибридные
        бинокулярные клетки: Anzai, Ohzawa & Freeman 1999; от грубого к тонкому — Menz & Freeman 2003); где пара молчит —
        соответствие сведения. Глаза складывает та же циклопическая клетка (соответственные точки); светлота и цвет — весами
        глаз. Наружу и моды каждого глаза, нормированные порознь, и сдвиг между глазами — полю (`InnerEye`: свой ход)."""
        torch, _dev = torch_device()

        def eye(plan, grey, opp):
            """Один глаз → (моды, светлота, цвет или None, покрытие)."""
            seen = plan["seen"]
            r, sp = seen.shape
            out = torch.zeros((r, sp, 2 * ORIENTS + 1), device=seen.device)
            cov = torch.zeros((r, sp), device=seen.device)
            col = torch.zeros((r, sp), dtype=torch.complex64, device=seen.device) if opp is not None else None
            gb = pyramid(grey)[0]
            ob = pyramid(opp)[0] if opp is not None else None
            for ridx, ker, inside, adr in plan["groups"]:
                g = ker[..., 2 * ORIENTS:]
                out.index_copy_(0, ridx, torch.bmm(_sampled(gb, adr[0] + (None,)), ker))
                cov.index_copy_(0, ridx, torch.bmm(inside.float(), g)[..., 0])
                if ob is not None:
                    v = _sampled(ob, adr[1] + (None,))
                    col.index_copy_(0, ridx, torch.complex(torch.bmm(v[..., 0], g)[..., 0], torch.bmm(v[..., 1], g)[..., 0]))
            z = _adapted(torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]), out[..., 2 * ORIENTS]) * seen[..., None]
            return z, out[..., 2 * ORIENTS] * seen, (None if col is None else col * seen), cov

        lp = w["left"]
        seen = lp["seen"]
        n = seen.shape[0]
        z, lum, col, cl = eye(lp, fr.grey, fr.opp)
        ind = lp["indep"][:n, None].expand_as(seen).float()
        cs = seen
        zln, zrn, shift = _decorrelate_t(z) * ind[..., None], None, None
        if "right" in w:
            disp, verge, parent = seed
            lax, lay, _ls = w["lgrid"]
            tl = torch.tan(lax)
            dc = disp.reshape(-1)[parent].reshape(lax.shape) if disp is not None else torch.full_like(lax, float("nan"))
            dc = torch.where(torch.isfinite(dc), dc, tl - torch.tan(lax - verge))     # пара молчит — сведение
            rax = torch.atan(tl - dc)
            rp = self._plan(fr.geo, 1, (rax, lay, _to_cam(fr.geo, 1, rax, lay)[2]), w["right"])
            rseen = rp["seen"]
            zr, lr, rc, cr = eye(rp, fr.right, fr.ropp)
            ri = rp["indep"][:n, None].expand_as(rseen).float()
            zrn, shift = _decorrelate_t(zr) * ri[..., None], lax - rax
            wl, wr = _weights(z, zr, seen, rseen, cl, cr)
            z = _cyc_modes(z, zr, wl, wr)
            lum = wl * lum + wr * lr
            ind = wl * ind + wr * ri
            if col is not None and rc is not None:
                col = wl * col + wr * rc
                cs = seen | rseen
            seen = seen | rseen
        z = _decorrelate_t(z) * ind[..., None]
        hue = None
        if col is not None:
            nn = torch.sqrt((col.abs() ** 2).mean())           # тон — цвет, безразмерный населением
            hue = torch.where(nn > 1e-9, col / nn, col)
            # невидимая клетка — nan, не ноль (серое — тоже прочтение)
            col = torch.where(cs, col, torch.full_like(col, complex(float("nan"), float("nan"))))
        return {"fz": z, "fhue": hue, "fseen": seen, "flum": lum, "fcol": col, "fzl": zln, "fzr": zrn, "fshift": shift,
                "flseen": lp["seen"], "frseen": None if zrn is None else rseen}


_DEFAULT: "Eye | None" = None
_PARVO: "Eye | None" = None


def source_of(fr) -> tuple:
    """Геометрия источника кадров `fr` — ключ свидетелей пути: острота ⊕ полукадр по осям, град ⊕ разворот глаз ⊕ «camera»
    (клетки читают кадр прямо); от взгляда не зависит, известна до первого взгляда."""
    f = focal(fr.fov, fr.cam_shape[1])
    return (round(float(_SIGMA_MIN / f), 6), round(0.5 * fr.fov, 4),
            round(float(np.degrees(np.arctan(0.5 * fr.cam_shape[0] / f))), 4), fr.optics[1], "camera")


def view_at(sight, loci, rf, held, parts) -> "np.ndarray | None":
    """ВИД — один закон вида дому: вещи под взглядом (`Vision.see`), кандидатам взгляда (шаблон мысли, `Gaze.next`) и
    цели акта (`Acts.wanted`). Вид у мест `loci` ((k, 2), рад, система головы): энергия ориентаций мелких клеток в
    рецептивном поле места по телесному углу — ЧАСТЯМИ (Игорь 10-19: вещь узнают детали фовеи ⊕ очертание чуть дальше
    фовеи ⊕ саккады по предмету): `parts` = полос протяжённости поля × секторов вокруг его центра (угловое положение
    детали — Pasupathy & Connor 2001; Brincat & Connor 2004), каждая часть нормирована своим пулом (делительная нормировка —
    Carandini & Heeger 2012; часть слабее 1e-9 — пустая, как у `unit_rows`: хвост маски не оживает), ⊕ цвет (тоном, безразмерным населением, как у взгляда; рядом с частями его доля мала — 10-19:
    цвет путает личность, 0.61 → 0.54). Кандидат на периферии — фовея у места: клеток мало, частей меньше, и совпадение с
    вещью слабеет к периферии — периферия вещи не различает (Игорь 10-19).
    Поле — фовея у места; `rf` — поле на мелких клетках вокруг взгляда (кольца × спицы) взамен: у вещи под взглядом —
    докуда дошла волна группировки, её очертание (внимание растекается по объекту — Roelfsema, Lamme & Spekreijse 1998);
    полосы — доли протяжённости поля: даль вещи масштабирует её образ, протяжённость растёт с ним. Что вид читает — по
    читателю: УЗНАВАНИЕ (вещь под взглядом, кандидаты шаблона) — плотный слой стоячего поля `held` (энергия и цвет мелких
    клеток, накопленные мигами и несомые ходом, — то, что фовея видела на скачках по предмету: узнают с поля, не с мига —
    `docs/eye.md` §13), ДЕЛО (цель акта) — сам миг одной частью (поверхность; зрение для дела читает миг — там же, §4).
    ⊗ 10-19 пул ориентаций одной частью для узнавания — сводка поверхности, узнаёт род: двойник круга 1 ближайший в 0.30
    · общая нормировка частей — сильнейшая глушит прочие (0.42…0.48 против 0.59…0.63). → (k, части × ориентации + 2);
    None — мелких клеток нет."""
    import torch

    if sight.fine is None:
        return None
    z = sight.fine.z if held is None else held.tex
    dev = z.device
    # мелкие клетки сетчатки: углы, телесный угол — на устройстве взгляда, на каждый вызов (тензоры устройства, что переживают
    #   дом, рвут память записи CUDA: 10-13, acts_judge dot на четвёртой жизни)
    pe = parvo_eye()
    ecc = np.asarray(pe.ecc_of(), dtype=float)
    al = np.asarray(pe.alpha, dtype=float)
    area = pe.area()[:, None] * np.ones((1, al.size))
    cx, cy = cell_dirs(ecc, al)
    cx, cy, area = (torch.as_tensor(a.ravel(), device=dev, dtype=torch.float32) for a in (cx, cy, area))
    L = torch.as_tensor(np.asarray(loci, dtype=float).reshape(-1, 2), device=dev, dtype=torch.float32)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    near = (torch.hypot(cx[None] + g[0] - L[:, :1], cy[None] + g[1] - L[:, 1:]) <= float(default_eye().thf) if rf is None
            else torch.as_tensor(rf, device=dev, dtype=torch.float32).reshape(1, -1))
    w = area[None] * near                                                        # (k, клетки)
    # части: полоса — доля протяжённости поля (у вещи — радиус круга того же телесного угла, у места — фовея), сектор —
    #   направление от центра поля; собираются лишь клетки поля (пары место × клетка с весом)
    nb, ns = int(parts[0]), int(parts[1])
    thf = float(default_eye().thf)
    reach = (torch.full((L.shape[0],), thf, device=dev) if rf is None else
             torch.sqrt(w.sum(dim=1) / float(np.pi)).clamp_min(thf))
    kk, cc = w.nonzero(as_tuple=True)
    dx, dy = cx[cc] + g[0] - L[kk, 0], cy[cc] + g[1] - L[kk, 1]
    band = torch.clamp((torch.hypot(dx, dy) / reach[kk] * nb).long(), max=nb - 1)
    sec = torch.remainder(torch.floor(torch.atan2(dy, dx) / (TWO_PI / ns)).long(), ns)
    E = (z.abs() ** 2 if held is None else z).reshape(-1, z.shape[2]).float()   # энергия: мига — модуль мод, поля — слой
    e = torch.zeros(L.shape[0] * nb * ns, z.shape[2], device=dev).index_add_(
        0, (kk * nb + band) * ns + sec, w[kk, cc, None] * E[cc]).reshape(L.shape[0], nb * ns, z.shape[2])
    n = torch.linalg.vector_norm(e, dim=-1, keepdim=True)
    e = torch.where(n > 1e-9, e / n.clamp_min(1e-9), e)                          # каждая часть — своим пулом
    tot = torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
    if held is None:
        h = sight.fine.hue
    else:
        nn = torch.sqrt((held.col.abs() ** 2).mean())                           # тон — цвет, безразмерный населением
        h = torch.where(nn > 1e-9, held.col / nn, held.col)
    col = (torch.zeros((L.shape[0], 2), device=dev) if h is None else
           torch.stack([w @ h.real.reshape(-1).float(), w @ h.imag.reshape(-1).float()], dim=1) / tot)
    return np.concatenate([e.reshape(L.shape[0], -1).double().cpu().numpy(), col.double().cpu().numpy()], axis=1)


def parvo_eye() -> "Eye":
    """Мелкие клетки (`FINE_CELL_DEG`) — путь формы (`Sight.fine`); `Frames` от сетчатки не зависит — оба класса читают его."""
    global _PARVO
    if _PARVO is None:
        _PARVO = Eye(FINE_CELL_DEG)
    return _PARVO


def default_eye() -> "Eye":
    """Крупные клетки (`LARGE_CELL_DEG`) — путь движения."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
