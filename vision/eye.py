"""Глаз — сетчатка: лог-полярная от взгляда, ЧИТАЕТ КАМЕРЫ ПРЯМО — отсчёты клетки в углах головы законом источника ложатся в
точки кадра, клетка берёт их своей октавой пирамиды камеры (`vision.optics`) → габор в собственном масштабе клетки, контрастом
против света её поля → циклопическая клетка двух глаз → делительная нормировка амплитуд → комплексные моды z (`docs/eye.md` §4).
Цена — по клеткам, а не по точкам кадра: фовея плотна, дальше клетки крупнее и читают грубые октавы. Масштаб — не отдельная ось, а эксцентриситет: клетка дальше от фовеи крупнее, её габор длиннее. Модуль моды
несёт «что», мелкие клетки — ещё светлоту и цвет поверхности, биение двух глаз `beat = z_L·conj(z_R)` — «где» и «одно ли видят
оба глаза» (`disparity` — в тангенсе угла, сведение `verge`, слияние `fuse`); энергию Σ|z| читает `saccade_field`. Здесь же —
анатомия глаза в голове (орбита, покой, свой диапазон).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import TWO_PI
from vision.optics import CAM, OCTAVES, Frames, _to_px, focal, frames, kept, octave_meta, pyramid

ORIENTS = 8          # ориентаций габора (22.5°)

# Сетчатка — постоянная тела в углах: фовея, полуполе и клетка в центре каждого класса объявлены здесь, кольца и спицы
# выводятся из них (`retina_shape`). Камера — только свет: источник решает, в какой пиксель попадает направление клетки,
# попадает ли вообще и насколько резко (габор не тоньше `_SIGMA_MIN` его отсчётов); устройство сетчатки от камеры не зависит,
# и дальше сбора клеток пикселей нет (Игорь 09-28: «субстрат не должен чувствовать разрешения вообще»).
# СЕТЧАТКА ОДНА, ФОВЕЯ ОДНА: у человека острота падает вдвое на E₂ ≈ 2.5° от центра (MAR₀·(1 + e/E₂)) — это и радиус фовеи;
#   клетки обоих классов растут с эксцентриситетом одним законом от неё (`Eye._angles`).
FOVEA_HALF_DEG = 2.5
FIELD_HALF_DEG = 75.0      # полуполе тела — докуда сетчатка простирается вообще (у пары — поле/2 + toe; у человека ~90…100°)
_SIGMA_MIN = 2.0           # сбор клетки: ниже этого габор садится на решётку пикселя (σ огибающей, не несущей)
# МЕЛКАЯ клетка в центре — 0.088° (99 × 181 клеток). Выбрана по острой камере тела: у 2048 на 90° это шаг Найквиста тончайшего
#   габора, какой она несёт (σ_MIN пикселей). Мерено 09-27 на записи квартала 2048 (`carla_live2048`, пять сидов; своё на следующих
#   кругах из взглядов в названное) и на учителе со сносом (`carla_offset_0922`, линии против сноса на прямых): клетка в центре
#   1 px (197 × 360) — 12%, такт +10.7 мс; 2 px — 17%, r −0.737; 4 px (51 × 93) — 12%, r −0.713, скачок линий +30%. Камера
#   грубее просто отдаёт этим клеткам размытый свет — сетчатка та же.
FINE_CELL_DEG = 0.088
# Классов клеток два, как у зверя (карликовые и зонтичные ганглиозные клетки одной сетчатки): у МЕЛКИХ клетка в центре —
#   `FINE_CELL_DEG` — путь ФОРМЫ (`parvo_eye`); у КРУПНЫХ клетка в центре 0.70° — путь ДВИЖЕНИЯ (`default_eye`):
#   мельче стоячее поле не держат, фаза мелкой клетки заворачивается на ходе мира за кадр (мерено 09-27 на законе фовеи, запись
#   `carla_live20`: клетка в центре 0.26° · 0.35° · 0.53° · 0.70° · 0.88° — объяснено на ходу 0.437 · 0.477 · 0.538 · 0.568 ·
#   0.599 при 0.570 у прежних крупных клеток со своим коленом; 0.88° роняет ③ и ⑤). Крупная клетка всюду ≈ 7 мелких.
LARGE_CELL_DEG = 0.70
# ОРБИТА ГЛАЗА — механический ход глаза в голове (у человека около ±45°; дальше взгляд доворачивает голова). Орбита — тела, не
#   кадра: какая камера отдаст фовее свет у края орбиты, решает сбор.
EYE_ORBIT_DEG = 45.0
# ПОКОЙ ГЛАЗА — расслабленный глаз стоит в голове на пару градусов ниже прямого (Игорь 09-29: «человек стремится всегда быть
#   расслабленным — смотреть прямо, голова прямо, идти прямо; расслабленное состояние даёт небольшое опускание глаз, на пару
#   градусов»; предпочтительный взгляд опущен, для дальнего слегка — Heuer & Owens 1989): это база звена глаза, к ней он
#   возвращается, и на этой высоте идущий смотрит туда, куда идёт. Анатомия мышц, а не прожитое.
EYE_REST_DEG = 2.0
# СВОЙ ДИАПАЗОН ГЛАЗА — насколько глаз уходит от оси головы сам, без головы (у человека ~15°: сдвиг взгляда шире берёт и голову —
#   Freedman & Sparks 1997; Stahl 1999). Анатомия, а не прожитое: глаз всегда свой, и норма из его же положений — храповик.
EYE_RANGE_DEG = 15.0


def retina_shape(fovea_half_deg: float = FOVEA_HALF_DEG, field_half_deg: float = FIELD_HALF_DEG,
                 cell_deg: float = FINE_CELL_DEG) -> tuple:
    """(колец, спиц) из оптики тела: клетка в центре — `cell_deg` (у мелких — `FINE_CELL_DEG`), клетка квадратна —
    k = ln(1 + ext/thf), RINGS = k / ln(1 + cell/thf), SPOKES = 2π·RINGS/k."""
    k = np.log(1.0 + field_half_deg / fovea_half_deg)
    rings = max(4, int(round(k / np.log(1.0 + cell_deg / fovea_half_deg))))
    return rings, max(8, int(round(TWO_PI * rings / k)))


RINGS, SPOKES = retina_shape(cell_deg=LARGE_CELL_DEG)     # крупные клетки — путь движения
_BAND_EDGES = (0, RINGS // 3, 2 * RINGS // 3, RINGS)   # три полосы колец крупных клеток — ступени лестницы хода мира
_DISP_GRID = 81                 # точек сетки диспаритета на ±σ клетки (`Sight.disparity`)

class Sight:
    """Что глаз отдаёт за один взгляд; производные чтения считаются по разу и держатся."""

    __slots__ = ("z", "beat", "seen", "ecc", "alpha", "sigma", "acuity", "gaze", "verge", "edge", "_disp", "dev",
                 "fine", "fuse", "source")

    def __init__(self, z, beat, seen, ecc, sigma, gaze, verge, acuity=0.0, edge=None, alpha=None):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды сетчатки
        self.beat = beat            # то же или None — биение двух глаз (арг = диспаритет)
        self.seen = seen            # (RINGS, SPOKES) bool — клетка попала в кадр источника
        self.ecc = ecc              # (RINGS,) рад — эксцентриситет кольца
        self.alpha = alpha          # (SPOKES,) рад — азимут спицы
        # ПИКСЕЛЕЙ НАРУЖУ НЕТ: масштаб клетки и диспаритет — в тангенсе угла головы
        self.sigma = sigma          # (RINGS,) — σ кольца, тангенс — каким прочтены его клетки (огибающая их габора)
        self.acuity = float(acuity)  # острота источника — тончайшая огибающая, какую он несёт (`_SIGMA_MIN` его пикселей)
        # ГЕОМЕТРИЯ ИСТОЧНИКА — острота ⊕ полукадр глаза по осям, град ⊕ разворот глаз наружу, град (`Eye.look`): на какой камере
        #   прожито прожитое глаза (свидетели пути, `Cone.read`)
        self.source = None
        # акт хранится в радианах; безразмерное сведение выводит `verge_norm`
        self.gaze = gaze            # (2,) рад в системе головы — куда смотрю
        self.verge = float(verge)   # рад — на какой дальности свожу
        self.edge = edge            # (RINGS+1,) рад — границы колец
        self._disp = None
        self.dev = None             # (моды, видит ли клетка, диспаритет, слияние) там, где их читали (на устройстве) — полю и пути
        self.fine = None            # мелкие клетки той же сетчатки, прочитанные тем же взглядом (`Form`), — если их спросили
        # (RINGS, SPOKES) — СЛИЯНИЕ: какая доля биения клетки сходится на её диспаритете (1 — оба глаза видят одно; мало — не
        #   сходятся: своё тело вблизи, блик в одном глазу, край заслона); None без пары (`_disparity_t`)
        self.fuse = None

    @property
    def paired(self) -> bool:
        """Пришла ли пара кадров — вход глаза есть два кадра. Без пары `disparity` — сплошной `nan`, `verge_for` — 0;
        кто читает дальность или сведение, спрашивает это первым."""
        return self.beat is not None

    @property
    def verge_max(self) -> float:
        """Предел сведения, рад — угол, который ещё проверяет самая крупная клетка: за её σ биение заворачивается
        у всех сразу. Охват задаёт грубейшая клетка, а не фовея (та говорит точность)."""
        return float(np.arctan(float(self.sigma[-1])))

    @property
    def verge_norm(self) -> float:
        """Сведение ∈ [−1, 1], безразмерное своим пределом, — для моторного слота. Взгляд глазу дают (саккадное
        поле докладывает его своей мерой), сведение глаз зарабатывает сам и публикует только его."""
        return float(np.clip(self.verge / max(self.verge_max, 1e-9), -1, 1))

    @property
    def disparity(self) -> np.ndarray:
        """(RINGS, SPOKES) — абсолютный диспаритет клетки: тангенс оси головы, tg tx_L − tg tx_R (= B/Z); взгляд глаза находит
        его сдвигом в углах головы и привозит с модами (`_disparity_t`). `nan`, если клетка беспарна (или её сдвиг тоньше
        полуточки кадра у оси камеры — пара его от нуля не отличает); без пары — сплошной `nan`. Популяция каналов дальности вместо
        argmax по сетке — `planning/rejected.md`."""
        return self._disp if self._disp is not None else np.full(self.z.shape[:2], np.nan)

    def verge_for(self, gaze) -> float:
        """Угол сведения, рад, который просит направление `gaze`, как его видно отсюда — грубая ступень лестницы:
        цель ещё на периферии, у крупной клетки однозначность ±σ широка. Клетка ищется углом, а не номером (номер
        меняет смысл при смене охвата). 0 без пары."""
        if self.beat is None:
            return 0.0
        ax, ay = cell_dirs(self.ecc, self.alpha, self.gaze)
        dx, dy = ax - float(gaze[0]), ay - float(gaze[1])
        r, sp = np.unravel_index(int(np.argmin(dx * dx + dy * dy)), dx.shape)
        d = float(self.disparity[r, sp])
        # сведение — сдвиг правого глаза против левого в углах головы у этой клетки: диспаритет — tg tx_L − tg tx_R у азимута
        #   ЛЕВОГО глаза (+½ сведения), где его и мерили
        axl = float(ax[r, sp]) + 0.5 * self.verge
        return 0.0 if not np.isfinite(d) else float(axl - np.arctan(np.tan(axl) - d))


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


def _ring_kernels(q) -> tuple:
    """Ядра клеток всех колец разом, на устройстве (`house.device.torch_device`). Клетка — комплексный габор: гаусс × несущая, λ = 2σ,
    среднее снято — у клетки нет отклика на постоянный свет (центр-окружение, линейно); и гауссиана без несущей — ею
    берутся яркость и цвет (оппонентность живёт в постоянной составляющей клетки, и снять у неё среднее, как у габора,
    значило бы стереть сам цвет). `q` — масштаб клетки в её октаве, σ отсчётов (до 0.001), окрестность — ±max(2,
    round(2.5σ)) отсчётов; окрестности колец стоят в одной — самого крупного кольца, чужие отсчёты у ядра нулевые.
    → (ядра (кольца, окрестность, Re ⊕ Im по ориентациям ⊕ гауссиана), радиус общей окрестности, волновые числа
    несущей k = π/σ)."""
    torch, dev = torch_device()
    q = np.array([round(float(v), 3) for v in np.atleast_1d(q)])
    rad = np.array([max(2, int(round(2.5 * v))) for v in q], dtype=float)
    rm = int(rad.max())
    d = torch.arange(-rm, rm + 1, device=dev, dtype=torch.float32)
    y, x = d.repeat_interleave(2 * rm + 1), d.repeat(2 * rm + 1)            # окрестность: строки — y, в строке — x
    qr = torch.as_tensor(np.stack([q, rad]), device=dev, dtype=torch.float32)  # одна передача
    own = qr[1][:, None]
    sup = ((y.abs()[None] <= own) & (x.abs()[None] <= own)).to(torch.float32)   # своя окрестность кольца
    qt = qr[0][:, None]
    # клетка собирает своё поле средним, а не суммой отсчётов: огибающая единичной суммы — отклик есть контраст на телесный угол
    #   клетки, сколько бы отсчётов источник ни положил в её поле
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


_TABLE = None                    # ядра всех масштабов клетки с окрестностью до ±10 отсчётов (σ 2…4.199 шагом 0.001) — на устройстве, раз на процесс


def _table() -> tuple:
    """Таблица ядер клетки (`_TABLE`): (ядра всех масштабов 2…4.199 шагом 0.001, радиус их общей окрестности) — раз на процесс."""
    global _TABLE
    if _TABLE is None:
        _TABLE = _ring_kernels(np.arange(2000, 4200) / 1000.0)[:2]
    return _TABLE


def _adapted(z, lum):
    """СВЕТ АДАПТИРОВАН — ответ клетки есть контраст, а не свет (Вебер, ΔL/L): моды клетки делятся на светлоту её же поля
    (гауссианы той же окрестности, что читает её габор, — последний столбец ядра) ⊕ светлоту населения клеток этого глаза
    (полунасыщение Наки — Раштона: тёмная клетка — тень, шина, капот — не отвечает огромным контрастом), у каждого глаза порознь,
    до того как глаза сложены. Сетчатка приспосабливается к местному свету (Shapley & Enroth-Cugell 1984; Rieke & Rudd 2009):
    свет, потерянный к краю кадра, и тёмный глаз — не тише светлого. Поле без света — ноль."""
    torch, _dev = torch_device()
    lit = (lum > 0.0).to(lum.dtype)
    pop = (lum * lit).sum() / torch.clamp(lit.sum(), min=1.0)
    return torch.where(lum[..., None] > 0.0, z / torch.clamp(lum + pop, min=1e-12)[..., None], torch.zeros_like(z))


def _decorrelate_t(z):
    """Делительная нормировка на амплитудах (у фазы делить нечего), на устройстве: знаменатель — энергия клетки ⊕ rms всего
    населения мод, свободного числа нет, и контраст из кода выпадает."""
    torch, _dev = torch_device()
    a2 = z.real * z.real + z.imag * z.imag
    den = torch.sqrt(a2.mean()) + torch.sqrt(a2.sum(dim=2, keepdim=True))
    return z / torch.clamp(den, min=1e-12)


_DISP_T = None                   # (сетка ±1 однозначности, фазы восьми ориентаций на ней) — на устройстве, раз на процесс


def _disparity_t(beat, sg, shift):
    """Сдвиг правого глаза против левого из биения — на устройстве (закон `Sight.disparity`): сетка ±σ клетки при волне k = π/σ
    даёт k·g = π·u на всех клетках — одна таблица фаз и один матмул (кольца × спицы × ориентации) @ (ориентации × сетка) дают
    Re Σ_θ b·e^{−ik·g·cosθ}; вершина по сетке (без пары — `nan`) ⊕ `shift` — сведение, рад. `sg` — σ каждой клетки в углах
    головы, каким её прочли (`_map_read`), на устройстве. Тем же чтением — СЛИЯНИЕ: вершина против Σ_θ |b| — какая доля биения
    сходится на этом сдвиге (оба глаза видят одно — единица). → (сдвиг правого против левого, рад головы, ⊕ сведение; слияние)."""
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
    """МЕЖГЛАЗНЫЙ КОНТРОЛЬ УСИЛЕНИЯ (Ding & Sperling 2006): вес глаза у клетки — какую долю её поля он покрывает (`cl`, `cr` —
    маска глаза, собранная гауссианой клетки: у края кадра вес уходит плавно) × его контрастная энергия ⊕ уровень населения (у
    ровного — неба — решает покрытие). Глаза равны: главного нет, серп — клетка, которую покрывает один. → (вес левого, вес
    правого), в сумме 1 там, где видит хоть один."""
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
    """Моды циклопической клетки — ЛИНЕЙНАЯ СУММА глаз весами (`_weights`): бинокулярная простая клетка (Ohzawa, DeAngelis &
    Freeman 1990). На горизонте фиксации фаза общая; содержимое, которое глаза не сливают, теряет энергию, а не перескакивает
    фазой (средняя фаза двух глаз при их расхождении около π переворачивалась целиком — ложный разрыв у близкого столба)."""
    return wl[..., None] * zl + wr[..., None] * zr


def _percept(zl, zr, sl, sr, cl, cr, ind, ri, sg, shift) -> tuple:
    """Всё, что после сбора, — там же, где читали (на устройстве): ЦИКЛОПИЧЕСКАЯ КЛЕТКА — моды двух глаз, сложенные
    (`_weights`, `_cyc_modes`), с весом независимости глаз (`ind`, `ri`), нормированные раз по населению сложенных; биение —
    нормированных глаз порознь, только где видят оба (прочим — `nan`, а не число), диспаритет и слияние (`_disparity_t`) →
    (моды, биение, диспаритет, слияние); без правого глаза — (моды, None, None, None)."""
    torch, _dev = torch_device()
    if zr is None:
        return _decorrelate_t(zl) * ind[..., None], None, None, None
    wl, wr = _weights(zl, zr, sl, sr, cl, cr)
    z = _decorrelate_t(_cyc_modes(zl, zr, wl, wr)) * (wl * ind + wr * ri)[..., None]
    zln, zrn = _decorrelate_t(zl) * ind[..., None], _decorrelate_t(zr) * ri[..., None]
    beat = torch.where((sl & sr)[..., None], zln * torch.conj(zrn), torch.full_like(zln, float("nan")))
    disp, fuse = _disparity_t(beat, sg, shift)
    return z, beat, disp, fuse


def _to_cam(geo, k: int, tx, ty) -> tuple:
    """Направления головы (tx, ty; рад, тензоры) → точки кадра камеры `k` законом источника (`_to_px`) ⊕ лежат ли они в кадре."""
    torch, _dev = torch_device()
    x, y, far, _r = _to_px(geo.cams[k], geo.lens, geo.f, geo.w, geo.h, tx, ty)
    inside = (~far) & (x >= 0.0) & (x <= geo.w - 1.0) & (y >= 0.0) & (y <= geo.h - 1.0)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), inside


def _lattice(geo, k: int, ax, ay, spacing, d) -> tuple:
    """ОТСЧЁТЫ КЛЕТОК — ЗАКОНОМ ИСТОЧНИКА ПРЯМО В КАДР: окрестность клетки — ровная решётка в УГЛАХ ГОЛОВЫ вокруг её центра
    (`ax`, `ay`; шаг `spacing`, рад; смещения `d` по обеим осям: строки — вниз, в строке — вправо, как у ядер). Закон источника
    (`_to_px`) кладёт в кадр камеры `k` центр клетки и шаг вправо и вниз от него — ЛОКАЛЬНАЯ КАРТА клетки (якобиан закона у
    клетки), — и окрестность ложится по этой карте: клетка читает свой угловой размер, где бы на кадре она ни лежала (у края
    дырочной камеры точек на угол больше). → (точки кадра отсчётов X, Y; в кадре ли отсчёт; шаг отсчёта в точках кадра у
    клетки — корень площади её карты)."""
    torch, _dev = torch_device()
    n = d.numel()
    dy, dx = d.repeat_interleave(n).float(), d.repeat(n).float()
    sp = spacing.double().expand_as(ax)
    x0, y0, seen = _to_cam(geo, k, ax, ay)
    x1, y1, _b = _to_cam(geo, k, ax + sp, ay)
    x2, y2, _c = _to_cam(geo, k, ax, ay - sp)
    jxx, jxy, jyx, jyy = (t.float()[..., None] for t in (x1 - x0, y1 - y0, x2 - x0, y2 - y0))
    X = x0.float()[..., None] + jxx * dx + jyx * dy
    Y = y0.float()[..., None] + jxy * dx + jyy * dy
    inside = seen[..., None] & (X >= 0.0) & (X <= geo.w - 1.0) & (Y >= 0.0) & (Y <= geo.h - 1.0)
    return X, Y, inside, torch.sqrt(torch.clamp((jxx * jyy - jxy * jyx).abs(), min=1.0))[..., 0]


def _index(octs, X, Y, pitch, base: int = 0, near: bool = False) -> tuple:
    """Отсчёты решётки (`_lattice`) в пирамиде `octs`: октава — по клетке, где шаг отсчёта ложится в кадре на столько точек,
    сколько их в точке октавы, — свет собран её средним, ложного узора нет; `base` — октава, с которой начинается пирамида (цвет —
    с половины); отсчёт за краем кадра читает его край. `near` — ближайшая точка октавы, без долей: так читается цвет — его клетка
    берёт среднее гауссианой, и полточки сдвига в нём тонут. → (адрес левого верхнего соседа в буфере пирамиды, ширина октавы,
    доли fx · fy) или (адрес ближайшей, None, None, None)."""
    torch, _dev = torch_device()
    off, hw = octave_meta(octs)
    o = torch.clamp(torch.floor(torch.log2(pitch)) - base, 0.0, float(off.numel() - 1)).long()
    sc = torch.pow(2.0, (o + base).float())[..., None]
    hh, ww = hw[o, 0].float()[..., None], hw[o, 1].float()[..., None]
    Xo = torch.minimum(torch.clamp((X - 0.5 * (sc - 1.0)) / sc, min=0.0), ww - 1.001)
    Yo = torch.minimum(torch.clamp((Y - 0.5 * (sc - 1.0)) / sc, min=0.0), hh - 1.001)
    if near:
        return off[o].long()[..., None] + torch.round(Yo).long() * ww.long() + torch.round(Xo).long(), None, None, None
    xf, yf = torch.floor(Xo), torch.floor(Yo)
    return off[o].long()[..., None] + yf.long() * ww.long() + xf.long(), ww.long(), Xo - xf, Yo - yf


def _sample_plan(geo, k: int, ax, ay, spacing, d, octs, base: int = 0) -> tuple:
    """Решётка клеток (`_lattice`) в одной пирамиде (`_index`) → (адрес, ширина октавы, fx, fy, в кадре ли отсчёт)."""
    X, Y, inside, pitch = _lattice(geo, k, ax, ay, spacing, d)
    return _index(octs, X, Y, pitch, base) + (inside,)


def _sampled(buf, plan):
    """Отсчёты клеток по плану (`_sample_plan`, `_index`) — билинейно из буфера пирамиды (у цвета — его Re и Im разом); план без
    долей — ближайшей точкой."""
    i, w, fx, fy, _in = plan
    if w is None:
        return buf[i]
    if buf.dim() > 1:
        fx, fy = fx[..., None], fy[..., None]
    a, b, c, d = buf[i], buf[i + 1], buf[i + w], buf[i + w + 1]
    return (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy


_MAP_SIGMA = 2.0 * _SIGMA_MIN    # σ ядра крупной клетки в его отсчётах: октава ставит отсчёт ядра в ½…1 точки кадра
_KER = None                      # (ядро σ = _MAP_SIGMA, смещения его окрестности) — на устройстве, раз на процесс (как `_DISP_T`)


def _map_kernel() -> tuple:
    """Ядро крупной клетки (σ = `_MAP_SIGMA` отсчётов) и смещения его окрестности — раз на процесс."""
    global _KER
    if _KER is None:
        torch, dev = torch_device()
        ker, rm, _k = _ring_kernels([_MAP_SIGMA])
        _KER = (ker[0], torch.arange(-rm, rm + 1, device=dev, dtype=torch.float64))
    return _KER


def _map_plan(geo, k: int, ax, ay, sig, octs) -> tuple:
    """КРУПНАЯ КЛЕТКА (путь движения — крупные клетки, они же пара): ядро изотропно в УГЛАХ ГОЛОВЫ, её собственного углового
    размера `sig` (не мельче остроты источника `_SIGMA_MIN`/f, не крупнее верхней октавы), отсчёты ядра — законом источника в
    кадр камеры `k` и билинейно из своей октавы (`_sample_plan`): фаза несущей — до доли точки (ход мира читается фазой).
    Бинокулярные клетки сравнивают глаза точка в точку в угле зрения (Barlow, Blakemore & Pettigrew 1967; Cumming & DeAngelis
    2001). → (план отсчётов, σ клетки в углах головы — каким её прочтут, вес независимости)."""
    torch, _dev = torch_device()
    _ker, d = _map_kernel()
    nat = sig * geo.f                                            # σ в точках кадра у оси камеры
    top = _MAP_SIGMA * 2.0 ** (OCTAVES - 1)
    sn = torch.clamp(nat, _SIGMA_MIN, top).expand_as(ax)
    plan = _sample_plan(geo, k, ax, ay, sn / geo.f / _MAP_SIGMA, d, octs)
    cap = 0.5 * min(geo.h, geo.w)
    indep = torch.clamp(nat / _SIGMA_MIN, max=1.0) * torch.clamp(cap / torch.clamp(nat, min=1e-9), max=1.0)
    return plan, sn / geo.f, indep.expand_as(ax)


def _map_read(octs, plan) -> tuple:
    """Крупные клетки по плану (`_map_plan`) → (моды — контрастом поля клетки, `_adapted`; свет клетки — среднее её гауссианы;
    доля поля клетки, которую кадр покрывает, — её гауссианой по отсчётам в кадре: у края кадра вес глаза уходит плавно)."""
    ker, _d = _map_kernel()
    out = _sampled(pyramid(octs)[0], plan) @ ker
    cover = plan[4].to(out.dtype) @ ker[:, 2 * ORIENTS]
    z = _adapted(torch_device()[0].complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]), out[..., 2 * ORIENTS])
    return z, out[..., 2 * ORIENTS], cover


_LOOKS: dict = {}                # (класс клеток, мелкие клетки, источники взгляда, прямой ли, оптика источника) → записанный взгляд (`Eye.look`)


class Form:
    """Путь ФОРМЫ за кадр — мелкие клетки прямого взгляда (парво, клетка в центре — пиксель), оставшиеся там, где их читали
    (на устройстве): моды, яркость и цвет клетки. Сетчатка одна, классов клеток два: крупные (магно, `LARGE_CELL_DEG`) несут
    ход мира и стоячее поле, мелкие — форму. Стоячим полем мелкие клетки не держатся: ход мира за кадр заворачивает их фазу,
    чей бы ход её ни предсказывал (мерено 09-25 на записи кольца: перенесённые ходом крупных клеток, они объясняют следующий
    взгляд на 0.30 — хуже, чем не двигая вовсе, 0.32; земля под колёсами — на 0.07…0.10). Их держит то, у чего ход известен:
    путь (линии дороги, `vision.look.Cone._lines`), и плотный слой поля — мир, каким его держит поле (`InnerEye`): его
    вид и узнаёт вещь (`InnerEye.view`)."""

    __slots__ = ("z", "hue", "seen", "geo", "lum", "col")

    def __init__(self, z, hue, seen, geo, lum, col):
        self.z = z                  # (кольца, спицы, ориентации) complex — моды тонких клеток (на устройстве)
        self.hue = hue              # (кольца, спицы) complex или None — оппонентный цвет тех же клеток
        self.seen = seen            # (кольца, спицы) bool — клетка попала в кадр источника
        self.geo = geo              # углы клеток класса на устройстве (`Eye._geom_t`)
        # СРЕДНЕЕ клетки — её поверхность: светлота (уровни серого) и цвет в единицах камеры (None у серого источника); габоры
        #   без среднего держат одну полосу контраста, мозаика средних — узнаваемый мир
        self.lum = lum              # (кольца, спицы) — светлота клетки её гауссианой
        self.col = col              # (кольца, спицы) complex или None — R − G ⊕ i(½(R + G) − B) клетки


class Eye:
    """Один класс клеток сетчатки, объявляющий свои углы, и один проход по нему. Состояния между взглядами нет. `cell_deg` —
    клетка в центре: крупные (`LARGE_CELL_DEG`, по умолчанию — путь движения) или мелкие (пиксель, `parvo_eye`)."""

    def __init__(self, cell_deg: float = LARGE_CELL_DEG, fovea_half_deg: float = FOVEA_HALF_DEG,
                 field_half_deg: float = FIELD_HALF_DEG):
        self.rings, self.spokes = retina_shape(fovea_half_deg, field_half_deg, cell_deg)   # выведены из оптики тела
        self.thf = float(np.radians(fovea_half_deg))
        self.ext = float(np.radians(field_half_deg))
        self._alpha = np.arange(self.spokes) * TWO_PI / self.spokes
        self._theta = np.arange(ORIENTS) * np.pi / ORIENTS
        self._ang = self._angles(self.ext)
        self._geo = None                         # углы клеток на устройстве (`_geom_t`)
        self._ring_cache: dict = {}              # кольца мелких клеток у источника (`_rings`), раз на источник

    # ── сетчатка: углы объявляются здесь и больше нигде ────────────────────
    def _angles(self, ext: "float | None" = None):
        """θ(u) = thf·(e^{u·k} − 1), k = ln(1 + ext/thf) — экспонента эксцентриситета от фовеи → (центры, границы
        колец), рад. `ext` — полуполе тела, а не кадра: источник у́же просто не покрывает внешние клетки (`seen = False`)."""
        e = self.ext if ext is None else float(ext)
        k = np.log(1.0 + e / self.thf)
        u = np.linspace(0.0, 1.0, self.rings + 1)
        edge = self.thf * (np.exp(u * k) - 1.0)
        return 0.5 * (edge[:-1] + edge[1:]), edge

    def _geom_t(self) -> SimpleNamespace:
        """Углы клеток на устройстве — раз на жизнь класса: эксцентриситеты центров и краёв колец, косинусы и синусы азимутов
        спиц и соседних спиц, float64; `sig` — угловой σ клетки кольца, рад: её собственный размер на сетчатке — половина
        среднего геометрического её радиального (ширина кольца) и касательного (хорда до соседней спицы) следа, то, что сбор
        мерил в пикселях (`_grid_t`), — в углах (`_map_read`)."""
        if self._geo is not None:
            return self._geo
        torch, dev = torch_device()
        ecc, edge = self._ang
        a, b = self._alpha, self._alpha + TWO_PI / self.spokes
        sig = 0.5 * np.sqrt(np.diff(edge) * 2.0 * ecc * np.sin(np.pi / self.spokes))
        t = torch.as_tensor(np.concatenate([ecc, edge, np.cos(a), np.sin(a), np.cos(b), np.sin(b), sig]), dtype=torch.float64,
                            device=dev)
        r, s = self.rings, self.spokes
        ecc_t, edge_t, ca, sa, cb, sb, sig_t = torch.split(t, [r, r + 1, s, s, s, s, r])
        self._geo = SimpleNamespace(ecc=ecc_t, edge=edge_t, ca=ca, sa=sa, cb=cb, sb=sb, sig=sig_t[:, None])
        return self._geo

    def _grid_t(self, geo, gaze, k: int = 0) -> tuple:
        """Сетка на устройстве при взгляде `gaze` (рад в системе головы, тензор (2,)): направления клеток в углах головы и видит ли
        их камера `k` (центр клетки ложится в её кадр, `_to_cam`) → (ax, ay, видит ли)."""
        c = self._geom_t()
        ax, ay = gaze[0] + c.ecc[:, None] * c.ca, gaze[1] + c.ecc[:, None] * c.sa
        return ax, ay, _to_cam(geo, k, ax, ay)[2]

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — они у тела и от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: все клетки разом — одно извлечение окрестностей и один матмул ─────────────
    def _rings(self, geo, rings: "int | None") -> SimpleNamespace:
        """КОЛЬЦА МЕЛКИХ КЛЕТОК У ИСТОЧНИКА — раз на источник (на хосте, из оптики тела и фокуса): σ клетки кольца в точках кадра у
        оси камеры, её октава и масштаб в ней q (до тысячной) — строка таблицы ядер; кольца — ГРУППАМИ ПО СВОЕЙ ОКРЕСТНОСТИ ЯДРА
        (±round(2.5q) отсчётов: у фовеи ядро в 121 отсчёт, а не в 441 общей окрестности) — их номера, смещения, шаг отсчёта (точка
        своей октавы у оси, рад), ядра; вес независимости кольца. `rings` — только эти первые кольца."""
        torch, dev = torch_device()
        key = (geo.key, rings)
        hit = self._ring_cache.get(key)
        if hit is not None:
            return hit
        sig = np.asarray(self._ang_sig(), dtype=float)[:rings]
        nat = sig * geo.f
        cap = 0.5 * min(geo.h, geo.w)
        sigma = np.clip(nat, _SIGMA_MIN, cap)
        oc = np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)), 0.0, OCTAVES - 1)
        sc = 2.0 ** oc
        ker_t, rm = _table()
        tidx = np.clip(np.round((np.round(np.maximum(sigma / sc, _SIGMA_MIN) * 1000.0) / 1000.0 - 2.0) * 1000.0), 0,
                       ker_t.shape[0] - 1).astype(int)
        rad = np.maximum(2, np.round(2.5 * (2.0 + tidx / 1000.0))).astype(int)    # своя окрестность строки таблицы
        side = 2 * rm + 1
        groups = []
        for r in sorted(set(rad.tolist())):
            idx = np.flatnonzero(rad == r)
            dd = np.arange(-r, r + 1)
            crop = ((dd[:, None] + rm) * side + (dd[None, :] + rm)).ravel()
            groups.append((torch.as_tensor(idx, device=dev), torch.as_tensor(dd, device=dev, dtype=torch.float64),
                           torch.as_tensor((sc[idx] / geo.f)[:, None], device=dev),
                           ker_t[torch.as_tensor(tidx[idx], device=dev)][:, torch.as_tensor(crop, device=dev), :]))
        indep = np.clip(nat / _SIGMA_MIN, None, 1.0) * np.clip(cap / np.maximum(nat, 1e-9), None, 1.0)
        hit = self._ring_cache[key] = SimpleNamespace(groups=groups, indep=torch.as_tensor(indep, device=dev))
        return hit

    def _ang_sig(self) -> np.ndarray:
        """Угловой σ клетки кольца, рад (на хосте) — тот же, что `_geom_t().sig`."""
        ecc, edge = self._ang
        return 0.5 * np.sqrt(np.diff(edge) * 2.0 * ecc * np.sin(np.pi / self.spokes))

    def _plan(self, geo, k: int, grid, pyramids, rings: "int | None" = None) -> dict:
        """ГДЕ клетки этого класса читают камеру `k` — одна решётка отсчётов на группу колец (`_rings`, `_lattice`) и её адреса в
        каждой пирамиде `pyramids` ((октавы, base) — светлота с полной, цвет с половины; None — пирамиды нет) → {группы: (номера
        колец, ядра, в кадре ли отсчёт, адреса по пирамидам), видит ли клетка, вес независимости колец}."""
        ax, ay, seen = grid
        if rings is not None:
            ax, ay, seen = ax[:rings], ay[:rings], seen[:rings]
        rs = self._rings(geo, rings)
        groups = []
        for ridx, d, spacing, ker in rs.groups:
            X, Y, inside, pitch = _lattice(geo, k, ax[ridx], ay[ridx], spacing, d)
            groups.append((ridx, ker, inside, [None if pm is None else _index(pm[0], X, Y, pitch, pm[1], near=pm[1] > 0)
                                               for pm in pyramids]))
        return {"groups": groups, "seen": seen, "indep": rs.indep}

    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def look(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
             fine: "Eye | None" = None, reach: "float | None" = None) -> Sight:
        """Взгляд целиком: чтение на устройстве (`launch`) и его строка наружу (`sight_of`)."""
        return self.sight_of(self.launch(left, right, fov_deg, gaze, verge, fine, reach))

    def launch(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
               fine: "Eye | None" = None, reach: "float | None" = None) -> SimpleNamespace:
        """Кадр (⊕ правый) → моды этого класса клеток у взгляда `gaze` (рад в системе головы) при сведении `verge` (рад);
        `fine` — мелкие клетки той же сетчатки, читаемые тем же взглядом (их путь формы — `Sight.fine`), в пределах `reach`
        (рад) от взгляда, если он дан. Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром
        (`vision.optics.frames`, он несёт и оптику источника) — тогда взгляд по нему бесплатен; сырые кадры читаются ровной дырочной парой.
        ВЗГЛЯД — ОДНО ЧТЕНИЕ КАДРА НА УСТРОЙСТВЕ в две ступени: ГДЕ читать (`_where`: сетки обоих глаз и планы) и ПРОЧЕСТЬ
        (`_read_look`: оба глаза в углах головы, циклопическая клетка, диспаритет). У записанной раскладки кадра (`_recorded`) это одна запись
        на класс, источники, цвет и оптику источника: у прямого взгляда «где» от кадра не зависит и считается раз — запись только
        читает; у взгляда в сторону туда едут взгляд и сведение. Наружу взгляд ещё не едет: прочитанное остаётся на устройстве
        (его следом читают поле и путь, `vision.look`), строку наружу снимает `sight_of`. → (прочитанное на устройстве, кадр,
        взгляд, сведение, мелкие клетки)."""
        torch, dev = torch_device()
        fr = left if isinstance(left, Frames) else frames(left, right, fov_deg)
        g, v = (float(gaze[0]), float(gaze[1])), float(verge)
        still = g == (0.0, 0.0) and v == 0.0
        rings = None if fine is None or reach is None else max(2, int(np.searchsorted(fine._ang[0], float(reach), side="right")))
        srcs = [o for o in (fr.grey, fr.opp if fine is not None else None, fr.right,
                            fr.ropp if fine is not None else None) if o is not None]   # цвет — мелким клеткам
        held = [kept(o) for o in srcs]
        if dev.type == "cuda" and all(k is not None for k in held):
            # оптику источника (поле, поворот глаз, объектив) граф держит постоянными сетки — она в ключе записи
            key = (id(self), None if fine is None else (id(fine), rings), tuple(id(k[1]) for k in held), still, fr.optics)
            rec = _LOOKS.get(key)
            if rec is None:
                rec = self._look_record(key, fr, fine, rings, still)
            if not still:
                rec.host.numpy()[:] = (g[0], g[1], v)
                rec.inp.copy_(rec.host, non_blocking=True)
            from house.device import replay
            # чтения взгляда — его собственные: буферы записи следующий повтор перепишет, а взгляд держат дольше (поле шагает
            #   им, проба копит их рядом)
            out = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in replay(rec).items()}
        else:
            inp = torch.tensor((g[0], g[1], v), dtype=torch.float64, device=dev)
            out = self._read_look(fr, self._where(fr, inp, fine, rings), inp, fine)
        return SimpleNamespace(out=out, fr=fr, g=g, v=v, fine=fine)

    def sight_of(self, h) -> Sight:
        """Строка взгляда наружу (`launch`) — одна передача: перцепт, биение, цвет, диспаритет, клетки."""
        out, fr, g, v, fine = h.out, h.fr, h.g, h.v, h.fine
        row = out["row"].cpu().numpy()                        # одна передача назад — перцепт, биение, цвет, диспаритет, клетки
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
        beat = modes((r, sp, ORIENTS)) if fr.right is not None else None
        disp = take(r * sp).reshape(r, sp) if fr.right is not None else None
        fuse = take(r * sp).reshape(r, sp) if fr.right is not None else None
        seen = take(r * sp).reshape(r, sp) > 0.5
        sigma = take(r).copy()
        ecc, edge = self._ang
        f = focal(fr.lens, fr.fov, fr.cam_shape[1])
        sight = Sight(z, beat, seen, ecc, sigma, g, v, _SIGMA_MIN / f, edge, alpha=self._alpha)
        # геометрия источника — острота ⊕ полукадр по осям (по высоте — тем же фокусом в плоскости) ⊕ поворот глаз ⊕ объектив
        #   ⊕ камера (клетки читают кадр камеры прямо; прожитое глазом на сфере глаз, до 10-05, не годится)
        sight.source = (round(float(_SIGMA_MIN / f), 6), round(0.5 * fr.fov, 4),
                        round(float(np.degrees(np.arctan(0.5 * fr.cam_shape[0] / f))), 4)) + fr.optics[1:] + ("camera",)
        if disp is not None:
            sight._disp = disp
        sight.fuse = fuse
        sight.dev = (out["z"], out["seen"], out["disp"], out["fuse"])
        if fine is not None:
            sight.fine = Form(out["fz"], out["fhue"], out["fseen"], fine._geom_t(), out["flum"], out["fcol"])
        return sight

    def _where(self, fr, inp, fine, rings) -> dict:
        """ГДЕ читает взгляд `inp` (Δx, Δy ⊕ сведение, тензор): сетки ОБОИХ ГЛАЗ — взгляд один, сведение поровну (закон Геринга:
        левый глаз на +½ сведения, правый на −½; ноль биения стоит на горизонте фиксации), каждый — своей камерой; планы крупных
        клеток каждого глаза (`_map_plan`) и мелких (`fine`, путь формы в пределах `rings` колец): светлота и цвет (крупные клетки
        цвета не читают: магно ахроматично)."""
        torch, _dev = torch_device()
        g, verge = inp[:2], inp[2]
        geo = fr.geo
        sig = self._geom_t().sig
        gl, gr = torch.stack((g[0] + 0.5 * verge, g[1])), torch.stack((g[0] - 0.5 * verge, g[1]))
        lg = self._grid_t(geo, gl, 0)
        w = {"grid": lg, "big": _map_plan(geo, 0, lg[0], lg[1], sig, fr.grey)}
        if fr.right is not None:
            rg = self._grid_t(geo, gr, 1)
            w["rgrid"], w["rbig"] = rg, _map_plan(geo, 1, rg[0], rg[1], sig, fr.right)
        if fine is not None:
            f = {"left": fine._plan(geo, 0, fine._grid_t(geo, gl, 0),
                                    ((fr.grey, 0), None if fr.opp is None else (fr.opp, 1)), rings)}
            if fr.right is not None:
                f["right"] = fine._plan(geo, 1, fine._grid_t(geo, gr, 1),
                                        ((fr.right, 0), None if fr.ropp is None else (fr.ropp, 1)), rings)
            w["fine"] = f
        return w

    def _read_look(self, fr, w, inp, fine) -> dict:
        """ПРОЧЕСТЬ взгляд: крупные клетки каждого глаза — своей камерой по плану (`_map_read`), их покрытие — гауссианой по
        отсчётам в кадре; всё после сбора — циклопическая клетка (`_percept`). Диспаритет наружу — законом пары в тангенсе оси
        головы, tg tx_L − tg tx_R (= B/Z при любом развороте глаз): из найденного сдвига Δ в углах головы у азимута клетки левого
        глаза; пару тоньше полуточки кадра у оси камеры от нуля не отличить. σ кольца — каким прочтены его клетки; кольцо, не
        видящее кадра, — свой σ сетчатки. → тензоры: строка наружу (перцепт · биение · диспаритет · слияние · видит ли · σ колец)
        и то, что остаётся там, где его читали (перцепт, видит ли, диспаритет — стоячему полю; путь формы)."""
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
        z, beat, disp, fuse = _percept(zl, zr, lseen, rseen, cl, cr, ind.float(), None if ri is None else ri.float(), sl,
                                       inp[2])
        if disp is not None:
            ax = inp[0] + 0.5 * inp[2] + geo.ecc[:, None] * geo.ca          # азимут клетки левого глаза в голове
            disp = torch.where(disp.abs() * fr.geo.f >= 0.5, torch.tan(ax) - torch.tan(ax - disp),
                               torch.full_like(disp, float("nan")))
        n = seen.sum(dim=1)
        sring = torch.tan(torch.where(n > 0, torch.where(seen, sl, torch.zeros_like(sl)).sum(dim=1) / torch.clamp(n, min=1),
                                      geo.sig[:, 0]))
        row = [z] + [t for t in (beat, disp, fuse) if t is not None] + [seen, sring]
        out = {"row": torch.cat([(torch.view_as_real(t) if t.is_complex() else t).reshape(-1).to(torch.float64) for t in row]),
               "z": z, "seen": seen, "disp": disp, "fuse": fuse}
        if fine is not None:
            out.update(fine._read_form(fr, w["fine"]))
        return out

    def _read_form(self, fr, w) -> dict:
        """Путь ФОРМЫ этого класса по его планам: оба глаза, сложенные той же циклопической клеткой (`_weights`): моды — контраст,
        светлота и цвет — свет поверхности весами глаз (цвет — средним той же гауссианы по тем же отсчётам, из пирамиды цвета);
        височный серп — клетка, которую покрывает один глаз. Пары нет — биение читают крупные клетки."""
        torch, _dev = torch_device()

        def eye(plan, grey, opp):
            """Один глаз по группам колец → (моды, светлота, цвет или None, покрытие)."""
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
        if "right" in w:
            rp = w["right"]
            rseen = rp["seen"]
            zr, lr, rc, cr = eye(rp, fr.right, fr.ropp)
            ri = rp["indep"][:n, None].expand_as(rseen).float()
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
            nn = torch.sqrt((col.abs() ** 2).mean())           # тон — тот же цвет, безразмерный своим населением
            hue = torch.where(nn > 1e-9, col / nn, col)
            # клетка, которой не видит ни один кадр, цвета не читала (nan, а не ноль: ровно серое прочтение — тоже прочтение)
            col = torch.where(cs, col, torch.full_like(col, complex(float("nan"), float("nan"))))
        return {"fz": z, "fhue": hue, "fseen": seen, "flum": lum, "fcol": col}

    def _look_record(self, key, fr, fine, rings, still: bool) -> SimpleNamespace:
        """Запись взгляда (`look`): закреплённый вход (взгляд ⊕ сведение) и его буфер на устройстве, граф — одним законом
        устройства (`house.device`). У прямого взгляда «где» от кадра не зависит — считается раз, до записи, и запись только
        читает; держится не больше восьми записей, старейшая уходит."""
        from house.device import capture
        torch, dev = torch_device()
        rec = SimpleNamespace(host=torch.zeros(3, dtype=torch.float64, pin_memory=True),
                              inp=torch.zeros(3, dtype=torch.float64, device=dev),
                              # где лежат октавы источников и сами их буферы — запись читает их по адресу и держит сама: из
                              #   общей памяти раскладок они вытесняются, и адрес отпущенного буфера достался бы новому
                              hold=[(octave_meta(o), pyramid(o)[0]) for o in (fr.grey, fr.opp, fr.right, fr.ropp)
                                    if o is not None],
                              where=None, out=None, graph=None, body=None)
        if still:
            rec.where = self._where(fr, rec.inp, fine, rings)

            def body(io):
                return self._read_look(fr, io.where, io.inp, fine)
        else:
            def body(io):
                return self._read_look(fr, self._where(fr, io.inp, fine, rings), io.inp, fine)
        rec.body = body
        capture(rec, body)
        if len(_LOOKS) >= 8:
            _LOOKS.pop(next(iter(_LOOKS)))
        _LOOKS[key] = rec
        return rec


_DEFAULT: "Eye | None" = None
_PARVO: "Eye | None" = None


def parvo_eye() -> "Eye":
    """Мелкие клетки сетчатки (клетка в центре — шаг Найквиста тончайшего габора источника, `FINE_CELL_DEG`) — путь формы
    (`Sight.fine`); кадр раскладывается раз (`Frames` от сетчатки не зависит), оба класса клеток читают его."""
    global _PARVO
    if _PARVO is None:
        _PARVO = Eye(FINE_CELL_DEG)
    return _PARVO


def default_eye() -> "Eye":
    """Крупные клетки сетчатки (`LARGE_CELL_DEG`) — путь движения: стоячее поле, ландшафт взгляда, пара и посадка."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
