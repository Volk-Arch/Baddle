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
# СЕТЧАТКА ОДНА, ФОВЕЯ ОДНА: у человека острота падает вдвое на E₂ ≈ 2.5° от центра (MAR₀·(1 + e/E₂)) — это и радиус фовеи;
#   клетки обоих классов растут с эксцентриситетом одним законом от неё (`Eye._angles`). ⊗ До 09-27 — три «фовеи» у одного
#   глаза: крупные клетки со своим коленом 0.3°, мелкие с коленом 2.5° и полоса «фовеи» 1.44° (край первой трети крупных колец)
#   для меток осмотра, файлов вещей и посадки.
FOVEA_HALF_DEG = 2.5
# Камеры тела — по одному факту на каждую; пиксель и полуполе выводятся.
SHARP_CAM = (1024, 90.0)   # острая камера тела: ширина в пикселях ⊕ поле в градусах
WIDE_CAM = (512, 150.0)    # широкая камера тела; сетчатка одна на обе камеры
FIELD_HALF_DEG = WIDE_CAM[1] * 0.5   # полуполе тела — докуда сетчатка простирается вообще
PIXEL_DEG = SHARP_CAM[1] / SHARP_CAM[0]   # предел, тоньше которого измерения нет
# Классов клеток два, как у зверя (карликовые и зонтичные ганглиозные клетки одной сетчатки): у МЕЛКИХ клетка в центре есть
#   пиксель источника (колбочка) — путь ФОРМЫ (`parvo_eye`); у КРУПНЫХ клетка в центре 0.70° — путь ДВИЖЕНИЯ (`default_eye`):
#   мельче стоячее поле не держат, фаза мелкой клетки заворачивается на ходе мира за кадр (мерено 09-27 на законе фовеи, запись
#   `carla_live20`: клетка в центре 0.26° · 0.35° · 0.53° · 0.70° · 0.88° — объяснено на ходу 0.437 · 0.477 · 0.538 · 0.568 ·
#   0.599 при 0.570 у прежних крупных клеток со своим коленом; 0.88° роняет ③ и ⑤). Крупная клетка всюду ≈ 7 мелких.
LARGE_CELL_DEG = 0.70


def retina_shape(fovea_half_deg: float = FOVEA_HALF_DEG, field_half_deg: float = FIELD_HALF_DEG,
                 cell_deg: float = PIXEL_DEG) -> tuple:
    """(колец, спиц) из оптики тела: клетка в центре — `cell_deg` (у мелких — пиксель источника), клетка квадратна —
    k = ln(1 + ext/thf), RINGS = k / ln(1 + cell/thf), SPOKES = 2π·RINGS/k."""
    k = np.log(1.0 + field_half_deg / fovea_half_deg)
    rings = max(4, int(round(k / np.log(1.0 + cell_deg / fovea_half_deg))))
    return rings, max(8, int(round(TWO_PI * rings / k)))


RINGS, SPOKES = retina_shape(cell_deg=LARGE_CELL_DEG)     # крупные клетки — путь движения
_BAND_EDGES = (0, RINGS // 3, 2 * RINGS // 3, RINGS)   # три полосы колец крупных клеток — ступени лестницы хода мира
_SIGMA_MIN = 2.0                            # ниже этого габор садится на решётку пикселя (σ огибающей, не несущей)
_DISP_GRID = 81                 # точек сетки диспаритета на ±σ клетки (`Sight.disparity`)
_OCTAVES = 6


class Sight:
    """Что глаз отдаёт за один взгляд; производные чтения считаются по разу и держатся."""

    __slots__ = ("z", "hue", "beat", "seen", "ecc", "alpha", "sigma_px", "gaze", "verge", "focal_px", "edge", "_disp", "dev")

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
        self.dev = None             # (моды, видит ли клетка, диспаритет) там, где их читали (на устройстве) — стоячему полю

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
        """(RINGS, SPOKES) px — абсолютный диспаритет клетки; `nan`, если клетка беспарна. Взгляд глаза читает его там же, где
        моды (`_disparity_t`), и привозит с ними; здесь — для взгляда, собранного не глазом.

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
    grey, opp = _light(f)
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    opp = opp()
    return grey, (opp if bool((opp.abs() > 1e-6).any()) else None)


def _light(f) -> tuple:
    """Свет трёх плоскостей на устройстве (float) → (яркость — среднее плоскостей, цвет по требованию): модуль — насыщенность,
    аргумент — тон (цветовой круг цикличен, и фаза ему родная); цвет — с половины разрешения."""
    torch, _dev = _torch()
    grey = (f[..., 0] + f[..., 1] + f[..., 2]) / 3.0          # среднее трёх плоскостей

    def opp():
        hp = _half(f)
        rh, gh, bh = hp[..., 0], hp[..., 1], hp[..., 2]
        return torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return grey, opp


def _grey(frame):
    return _channels(frame, colour=False)[0]       # только яркость: цвет берётся левым кадром


_RECORDED: dict = {}             # раскладка источника (формы кадров глаз) → записанное разложение кадра: граф ⊕ свет ⊕ октавы
_SIGHTED: dict = {}              # раскладки, виденные раз: записывается та, что повторилась (поток), а не всякий кадр своей формы


def _recorded(eyes) -> "dict | None":
    """РАЗЛОЖЕНИЕ КАДРА ЗАПИСАНО: раскладка источника, повторившаяся, записана графом устройства — каждый следующий кадр есть
    копия сырого света глаз (uint8) в закреплённую память хоста и один повтор записи (передача ⊕ яркость ⊕ цвет ⊕ октавы ⊕
    буферы пирамид — те же действия, что в `_channels` и `_octaves`, числа те же до бита). `eyes` — [(глаз, кадр или None),
    левый первым] → {глаз: октавы, "opp": октавы цвета, "any": есть ли цвет (на устройстве)} — или None, когда записи не
    место (не видеокарта; свет не uint8 трёх плоскостей; кадр мельче октавы) или раскладка ещё не повторилась: записывается
    раскладка, увиденная второй раз, — поток источника; кадр своей формы (карточка, вырезка пробы) раскладывается прямо, а
    записей держится не больше четырёх. Следующий кадр пишет в закреплённую память, когда прошлое уже доехало: его чтения тик
    забирал назад."""
    torch, dev = _torch()
    if dev.type != "cuda" or any(x is not None and not (x.ndim == 3 and x.shape[2] >= 3 and x.dtype == np.uint8)
                                 for _k, x in eyes):
        return None
    a = eyes[0][1]
    if (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return None
    key = tuple(None if x is None else x.shape for _k, x in eyes)
    rec = _RECORDED.get(key)
    fresh = rec is None
    if fresh and _SIGHTED.setdefault(key, 0) < 1:
        _SIGHTED[key] += 1
        if len(_SIGHTED) > 64:
            _SIGHTED.pop(next(iter(_SIGHTED)))
        return None
    if fresh:
        if len(_RECORDED) >= 4:                             # старейшая запись уходит вместе со своими буферами
            old = _RECORDED.pop(next(iter(_RECORDED)))
            for k in old["out"]["flat"]:
                del _KEPT[id(old["out"][k])]
        rec = {"pins": {k: torch.empty(x[..., :3].shape, dtype=torch.uint8, pin_memory=True) for k, x in eyes if x is not None}}
    for k, x in eyes:
        if x is not None:
            np.copyto(rec["pins"][k].numpy(), x[..., :3])
    if fresh:
        def decompose():
            grey, opp = _light(rec["pins"]["left"].to(dev, non_blocking=True).to(torch.float32))
            opp = opp()
            out = {"left": _octaves(grey), "opp": _octaves(opp), "any": (opp.abs() > 1e-6).any()}
            for k in rec["pins"]:
                if k != "left":
                    out[k] = _octaves(_light(rec["pins"][k].to(dev, non_blocking=True).to(torch.float32))[0])
            out["flat"] = {k: _flat(out[k]) for k in list(rec["pins"]) + ["opp"]}
            return out
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            decompose()                                        # разогрев вне записи
        torch.cuda.current_stream().wait_stream(side)
        rec["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rec["graph"], capture_error_mode="thread_local"):
            rec["out"] = decompose()
        for k, flat in rec["out"]["flat"].items():
            octs = rec["out"][k]
            _KEPT[id(octs)] = (octs,) + flat               # буферы пирамид живут с записью: повтор освежает их на месте
        _RECORDED[key] = rec
    rec["graph"].replay()
    return rec["out"]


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
_ORIENTS = None                  # (cos θ, sin θ) ориентаций габора — на устройстве, раз на процесс


def _orients() -> tuple:
    """(cos θ, sin θ) восьми ориентаций, float64 на устройстве — перенос несущей клетки к её истинному центру (`_plan`)."""
    global _ORIENTS
    if _ORIENTS is None:
        torch, dev = _torch()
        th = torch.arange(ORIENTS, device=dev, dtype=torch.float64) * (np.pi / ORIENTS)
        _ORIENTS = (torch.cos(th), torch.sin(th))
    return _ORIENTS


def _table() -> tuple:
    """Таблица ядер клетки (`_TABLE`): (ядра всех масштабов 2…4.199 шагом 0.001, радиус их общей окрестности) — раз на процесс."""
    global _TABLE
    if _TABLE is None:
        _TABLE = _ring_kernels(np.arange(2000, 4200) / 1000.0)[:2]
    return _TABLE


def _in_table(q) -> bool:
    return bool(np.min(q) >= 2.0 and np.max(q) <= 4.199)


def _bank(q) -> tuple:
    """Ядра колец масштабов `q` (σ отсчётов в своей октаве) → (ядра, радиус общей окрестности): строкой таблицы, если
    масштаб в ней (так живёт видящая клетка — её масштаб в октаве от 2 до 4 с небольшим), иначе — прямо из закона клетки."""
    q = np.round(np.asarray(q, dtype=float), 3)
    if not _in_table(q):
        return _ring_kernels(q)[:2]
    torch, dev = _torch()
    ker, rm = _table()
    return ker[torch.as_tensor(np.rint((q - 2.0) * 1000.0).astype(np.int64), device=dev)], rm


def _kernels(sigma: float):
    """Габор одной клетки масштаба `sigma` (`_ring_kernels`) → (ядро (ORIENTS, окрестность), радиус, k, Re ядраᵀ,
    Im ядраᵀ) — прибору, рисующему клетку."""
    ker, rm, k = _ring_kernels([sigma])
    kre, kim = ker[0, :, :ORIENTS].cpu().numpy(), ker[0, :, ORIENTS:2 * ORIENTS].cpu().numpy()
    return (kre + 1j * kim).T.astype(np.complex64), rm, float(k[0]), kre, kim


def _back(part: dict) -> dict:
    """Чтения с устройства на хост ОДНОЙ передачей → те же имена, numpy тех же форм и типов (значения — до бита: float32 и
    complex64 едут в float64 без потерь); None остаётся None."""
    torch, _dev = _torch()
    live = {k: t for k, t in part.items() if t is not None}
    real = {k: (torch.view_as_real(t) if t.is_complex() else t) for k, t in live.items()}
    host = torch.cat([t.reshape(-1).to(torch.float64) for t in real.values()]).cpu().numpy() if real else np.zeros(0)
    out, at = {k: None for k in part}, 0
    for k, t in real.items():
        a = host[at:at + t.numel()].reshape(tuple(t.shape))
        at += t.numel()
        src = live[k].dtype
        if live[k].is_complex():
            a = a.view(np.complex128)[..., 0]
            out[k] = a.astype(np.complex64) if src == torch.complex64 else a
        else:
            out[k] = a.astype(bool) if src == torch.bool else (a.astype(np.float32) if src == torch.float32 else a)
    return out


def _mask(post, name: str, host):
    """Маска клеток взгляда на устройстве: у прямого взгляда держится с его хранилищем (сетка одна на жизнь источника), у
    взгляда в сторону — свежая."""
    torch, dev = _torch()
    if post is not None and name in post:
        return post[name]
    t = torch.as_tensor(np.ascontiguousarray(host), device=dev)
    if post is not None:
        post[name] = t
    return t


def _weights(post, name: str, host, dtype=None):
    """Веса взгляда на устройстве (float32; `dtype` — иной) — как `_mask`: веса независимости клеток, масштабы колец."""
    torch, dev = _torch()
    if post is not None and name in post:
        return post[name]
    t = torch.as_tensor(np.ascontiguousarray(host), dtype=torch.float32 if dtype is None else dtype, device=dev)
    if post is not None:
        post[name] = t
    return t


def _decorrelate_t(z):
    """Делительная нормировка на амплитудах (у фазы делить нечего), на устройстве: знаменатель — энергия клетки ⊕ rms всего
    населения мод, свободного числа нет, и контраст из кода выпадает."""
    torch, _dev = _torch()
    a2 = z.real * z.real + z.imag * z.imag
    den = torch.sqrt(a2.mean()) + torch.sqrt(a2.sum(dim=2, keepdim=True))
    return z / torch.clamp(den, min=1e-12)


_DISP_T = None                   # (сетка ±1 однозначности, фазы восьми ориентаций на ней) — на устройстве, раз на процесс


def _disparity_t(beat, sg, shift):
    """Диспаритет клетки, px, из биения — на устройстве (закон `Sight.disparity`): сетка ±σ клетки при волне k = π/σ даёт
    k·g = π·u на всех кольцах — одна таблица фаз и один матмул (кольца × спицы × ориентации) @ (ориентации × сетка) дают
    Re Σ_θ b·e^{−ik·g·cosθ}; вершина по сетке (без пары — `nan`) ⊕ `shift` = f·tan(сведения). `sg` — σ колец, px, не мельче
    `_SIGMA_MIN`, на устройстве."""
    global _DISP_T
    torch, dev = _torch()
    if _DISP_T is None:
        th = torch.arange(ORIENTS, device=dev, dtype=torch.float64) * (np.pi / ORIENTS)
        u = torch.linspace(-1.0, 1.0, _DISP_GRID, device=dev, dtype=torch.float64)
        _DISP_T = (u, torch.exp(-1j * np.pi * torch.cos(th)[:, None].to(torch.complex128) * u[None, :]))
    u, table = _DISP_T
    sc = (beat.to(torch.complex128) @ table).real
    ok = torch.isfinite(sc).all(dim=2)
    idx = torch.argmax(torch.where(ok[..., None], sc, torch.full_like(sc, -float("inf"))), dim=2)
    return torch.where(ok, sg[:, None] * u[idx], torch.full_like(sc[..., 0], float("nan"))) + shift


def _percept(zl, zw, zr, take, ind, ri, pair, seen, sg, shift) -> tuple:
    """Всё, что после сбора, — там же, где читали (на устройстве): клетку вне острого кадра берёт широкая камера (`take`),
    делительная нормировка с весом независимости клетки (`ind`, `ri`), биение — только где оба глаза видели один источник
    (`pair`; прочим — `nan`, а не число), перцепт — полусумма глаз после сведения (на горизонте фиксации фазы складываются,
    прочь от него гасят друг друга — зона Панума как следствие; среднее, а не сумма — яркость не несёт «есть ли пара»;
    клетку одного глаза — этим глазом, `seen` — видит ли левый), диспаритет (`_disparity_t`) → (перцепт, биение, диспаритет);
    без правого глаза — (перцепт, None, None)."""
    torch, _dev = _torch()
    if take is not None:
        zl = torch.where(take[..., None], zw, zl)
    zl = _decorrelate_t(zl) * ind[..., None]
    if zr is None:
        return zl, None, None
    zr = _decorrelate_t(zr) * ri[..., None]
    pt = pair[..., None]
    beat = torch.where(pt, zl * torch.conj(zr), torch.full_like(zl, float("nan")))
    z = torch.where(pt, 0.5 * (zl + zr), torch.where(seen[..., None], zl, zr))
    return z, beat, _disparity_t(beat, sg, shift)


_PYR: dict = {}                  # id(пирамиды) → (пирамида, буфер на устройстве, смещения октав, формы) — по тождеству
_KEPT: dict = {}                 # то же у записанных раскладок (`_recorded`): буфер освежает повтор записи, и он не вытесняется


def _flat(octs) -> tuple:
    """Октавы одним буфером на устройстве — подряд, комплексные (цвет) парами (Re, Im) → (буфер, смещения октав, формы)."""
    torch, _dev = _torch()
    flat = torch.cat([a.reshape(-1) for a in octs])
    off = np.cumsum([0] + [int(a.numel()) for a in octs[:-1]]).astype(np.int64)
    return (torch.view_as_real(flat) if flat.is_complex() else flat), off, [tuple(a.shape[:2]) for a in octs]


def _pyramid(octs) -> tuple:
    """Пирамида кадра одним буфером на устройстве (`_flat`); раз на пирамиду, по её тождеству (кадр раскладывается раз,
    взгляды по нему ходят даром) → (буфер, смещения октав, формы октав). Октавы уже там (`_channels`): буфер собирается на
    месте, назад и туда ничего не едет."""
    hit = _KEPT.get(id(octs)) or _PYR.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1:]
    if len(_PYR) >= 8:
        _PYR.pop(next(iter(_PYR)))
    _PYR[id(octs)] = (octs,) + _flat(octs)
    return _PYR[id(octs)][1:]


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


def _plan_numbers(octs, cx, cy, sigma, oct_i, base: int, only) -> tuple:
    """Малые числа плана сетки — на хосте, из её пикселей (`Eye._grid`): на клетку — сдвиг до истинного центра по x и y,
    видит ли клетка кадр, ближайший отсчёт по x и y; на кольцо — начало его октавы в буфере пирамиды, высота и ширина октавы,
    волна несущей k = π/q → (на клетку (5, кольца, спицы), на кольцо (4, кольца), видит ли (на хосте), масштаб кольца q — σ
    отсчётов своей октавы). `only` — читать лишь эти клетки."""
    o, sc, px, py, ipx, ipy, inside = _cell_px(octs, cx, cy, oct_i, base)
    if only is not None:
        inside = inside & only
    q = np.round(np.maximum(_SIGMA_MIN, np.asarray(sigma, dtype=float) / sc), 3)   # масштаб клетки в её октаве
    q = np.where(inside.any(axis=1), q, _SIGMA_MIN)       # кольцо, не видящее кадра, окрестности не раздувает
    _buf, off, shapes = _pyramid(octs)
    hw = np.array([shapes[i] for i in o], dtype=float)
    return (np.stack([px - ipx, py - ipy, inside, ipx, ipy]), np.stack([off[o].astype(float), hw[:, 0], hw[:, 1], np.pi / q]),
            inside, q)


def _addresses(cell, ring, rm: int) -> tuple:
    """План на устройстве из малых чисел (`_plan_numbers`): адреса окрестностей всех клеток — начало октавы ⊕ строка·ширина ⊕
    столбец (кольца × спицы × окрестность самого крупного кольца), строки и столбцы окрестности зажаты порознь (край кадра
    продолжается своим последним отсчётом); перенос несущей в истинный центр клетки плоской волной e^{ik·δ} (ядро стоит в
    целом отсчёте); видит ли клетка кадр."""
    torch, dev = _torch()
    d = torch.arange(-rm, rm + 1, device=dev, dtype=torch.float64)
    off, h, w = ring[0][:, None, None], ring[1][:, None, None], ring[2][:, None, None]
    rows = (off + torch.minimum(torch.clamp(cell[4][..., None] + d, min=0.0), h - 1.0) * w).long()
    cols = torch.minimum(torch.clamp(cell[3][..., None] + d, min=0.0), w - 1.0).long()
    cth, sth = _orients()
    a = (ring[3][:, None, None] * (cell[0][..., None] * cth + cell[1][..., None] * sth)).float()
    return (rows[..., :, None] + cols[..., None, :]).flatten(2), torch.complex(torch.cos(a), torch.sin(a)), cell[2] > 0.5


def _read(buf, idx, ker, ramp, seen) -> tuple:
    """Габоры всех клеток по плану — окрестности одним извлечением из буфера пирамиды, отклики одним матмулом на кольцо →
    (z (кольца, спицы, ориентации), среднее клетки её гауссианой (кольца, спицы) — из ТОЙ ЖЕ окрестности, что и габор)."""
    torch, _dev = _torch()
    out = torch.bmm(buf[idx], ker)                                          # (кольца, спицы, Re · Im · среднее)
    z = torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]) * ramp * seen[..., None]
    return z, out[..., 2 * ORIENTS] * seen


def _read_dc(buf, idx, ker, seen):
    """Цвет клетки по плану — её среднее гауссианой по пирамиде оппонентности (Re и Im порознь), безразмерное своим
    населением, как и форма."""
    torch, _dev = _torch()
    g = ker[..., 2 * ORIENTS:]                                             # гауссиана среднего, (кольца, окрестность, 1)
    out = torch.complex(torch.bmm(buf[:, 0][idx], g)[..., 0], torch.bmm(buf[:, 1][idx], g)[..., 0]) * seen
    n = torch.sqrt((out.abs() ** 2).mean())
    return torch.where(n > 1e-9, out / n, out)


_ASIDE: dict = {}                # (глаз, источники взгляда) → записанный взгляд в сторону (`Eye._aside`)


class Frames:
    """Кадр, разложенный по разу пирамидами октав: яркость, цвет (с половины), правый глаз и широкий кадр.
    У тела две камеры и одна сетчатка: клетка читает тот источник, который покрывает её направление."""

    __slots__ = ("grey", "opp", "right", "shape", "fov", "wide", "wshape", "wfov")

    def __init__(self, grey, opp, right, shape, fov, wide=None, wshape=None, wfov=0.0):
        self.grey, self.opp, self.right, self.shape, self.fov = grey, opp, right, shape, fov
        self.wide, self.wshape, self.wfov = wide, wshape, float(wfov)


class Form:
    """Путь ФОРМЫ за кадр — мелкие клетки прямого взгляда (парво, клетка в центре — пиксель), оставшиеся там, где их читали
    (на устройстве): моды, яркость и цвет клетки. Сетчатка одна, классов клеток два: крупные (магно, `LARGE_CELL_DEG`) несут
    ход мира и стоячее поле, мелкие — форму. Стоячим полем мелкие клетки не держатся: ход мира за кадр заворачивает их фазу,
    чей бы ход её ни предсказывал (мерено 09-25 на записи кольца: перенесённые ходом крупных клеток, они объясняют следующий
    взгляд на 0.30 — хуже, чем не двигая вовсе, 0.32; земля под колёсами — на 0.07…0.10). Их держит то, у чего ход известен:
    земля поля в системе тела (линии дороги, `InnerEye.seen_lines`) и вид за миг (`InnerEye.hold_view`) — наружу едут
    только эти чтения."""

    __slots__ = ("z", "lum", "hue", "hue_read", "seen", "ecc", "alpha", "gaze")

    def __init__(self, z, lum, hue, hue_read, seen, ecc, alpha):
        self.z = z                  # (кольца, спицы, ориентации) complex — моды тонких клеток (на устройстве)
        self.lum = lum              # (кольца, спицы) — яркость контрастом Вебера к населению видящих; `nan` — не читана
        self.hue = hue              # (кольца, спицы) complex или None — оппонентный цвет тех же клеток
        self.hue_read = hue_read    # (кольца, спицы) bool или None — клетка читала цвет (острая камера; широкая бесцветна)
        self.seen = seen            # (кольца, спицы) bool — клетка попала в кадр источника
        self.ecc = ecc              # (кольца,) рад — эксцентриситет кольца (у тела)
        self.alpha = alpha          # (спицы,) рад — азимут спицы
        self.gaze = (0.0, 0.0)      # прямой взгляд — ось головы

    def energy(self, cells) -> np.ndarray:
        """Энергия мод клеток `cells` (плоские номера клеток на устройстве) по ориентациям → (клетки, ориентации) на
        хосте — одна передача."""
        z = self.z.reshape(-1, self.z.shape[2])[cells]
        return (z.real * z.real + z.imag * z.imag).cpu().numpy().astype(float)

    def apart(self):
        """Что две стороны взгляда говорят ПОРОЗНЬ — лево минус право, плоским вектором на устройстве: поверхности клеток
        (яркость ⊕ оппонентный цвет) ⊕ громкость их мод по ориентациям (у зеркала ориентация θ становится π − θ). Мода клетки
        среднего не несёт (у габора оно снято), а курс улицы живёт как раз в нём. Зеркало — по самой сетке (зеркальный угол
        `π − α`). Клетка, не читанная с любой из сторон, молчит нулём; цвет, которого клетка не читала, — `nan`, не ноль:
        ноль с ничтожным разбросом есть «бесконечная точность» того, чего никто не мерил (живьём клетки широкой камеры
        прибивали чувство курса к нулю). Прямая улица в среднем зеркальна, и нечётная часть её вида есть то, куда дорога
        уходит от оси тела (линейкой на незнакомой улице курс из поверхностей r +0.83…0.90 при любой сетчатке, из краёв —
        только тонкими клетками: +0.15 · +0.52 · +0.89 при фовее 0.3° · 1.0° · 2.5°, мерено 09-19). НАПРАВЛЕНИЕМ — единичным
        вектором, как всякий член ядра: связь читает, КУДА вид несимметричен, а не сколько в нём энергии (⊗ сырым вектором до
        09-24: посул рос с энергией вида — у фургона вплотную сбоку −0.24 1/м)."""
        torch, dev = _torch()
        nan = torch.full_like(self.lum, float("nan"))
        if self.hue is not None:
            ok = torch.isfinite(self.lum) & self.hue_read
            sf = torch.stack([self.lum, torch.where(ok, self.hue.real, nan), torch.where(ok, self.hue.imag, nan)], dim=2)
        else:
            sf = torch.stack([self.lum, nan, nan], dim=2)
        n = sf.shape[1]
        k = torch.arange(n, device=dev)

        def mirrored(a):
            # зеркальный угол π − α: при чётном числе спиц — спица n/2 − k, при нечётном — ровно между двумя соседними
            return a[:, (n // 2 - k) % n] if n % 2 == 0 else 0.5 * (a[:, (n // 2 - k) % n] + a[:, (n // 2 + 1 - k) % n])

        amp = torch.where(self.seen[..., None], self.z.abs(), float("nan"))
        o = amp.shape[2]
        flip = (o - torch.arange(o, device=dev)) % o
        v = torch.nan_to_num(torch.cat([(0.5 * (sf - mirrored(sf))).reshape(-1),
                                        (0.5 * (amp - mirrored(amp)[:, :, flip])).reshape(-1)]), nan=0.0)
        norm = torch.linalg.vector_norm(v)
        return torch.where(norm > 0.0, v / norm, v)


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
        # направление дальше четверти оборота от оси камеры она не изображает: тангенс заворачивается, и у широкой
        # камеры (150°) клетка на 120° от оси легла бы в кадр с ЧУЖОЙ стороны; у острой (90°) заворот и так за кадром
        def far(tx, ty):
            return (np.abs(tx) >= 0.5 * np.pi) | (np.abs(ty) >= 0.5 * np.pi)
        beyond = far(ax, ay)
        # масштаб кольца — геометрическое среднее радиального и касательного следа клетки в пикселях (одно число на кольцо:
        #   на прямом взгляде след клетки от следа кольца не отходит и на 4%) — по его клеткам, что лежат в кадре этой камеры:
        #   за кадром тангенс растёт без меры (за четвертью оборота заворачивается), и у взгляда в сторону (20°) внешние
        #   кольца раздувались до полукадра — клетка в кадре читала габором в полкадра (⊗ до 09-25: след по всем спицам)
        ex, ey = cell_dirs(edge, self._alpha, gaze)
        ix, iy = to_px(ex, ey)
        nx, ny = cell_dirs(ecc, self._alpha + TWO_PI / self.spokes, gaze)
        bx, by = to_px(nx, ny)
        imaged = (~(beyond | far(ex[:-1], ey[:-1]) | far(ex[1:], ey[1:]) | far(nx, ny))
                  & (cx >= 0.0) & (cx < w) & (cy >= 0.0) & (cy < h))
        k = imaged.sum(axis=1)
        whole = (k == self.spokes) | (k == 0)            # кольцо в кадре целиком (или вовсе нет) — среднее всех спиц

        def ring_mean(a):
            return np.where(whole, a.mean(axis=1), np.where(imaged, a, 0.0).sum(axis=1) / np.maximum(k, 1))
        rad = ring_mean(np.hypot(ix[1:] - ix[:-1], iy[1:] - iy[:-1]))
        tan = ring_mean(np.hypot(bx - cx, by - cy))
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
        """Сетка → как её клетки читают кадр: малые числа плана (`_plan_numbers`) едут на устройство одной передачей, адреса
        окрестностей всех клеток строятся там (`_addresses`), ядра колец — габор Re · Im ⊕ гауссиана среднего в общей
        окрестности, у меньших колец дополнены нулями (`_bank`) → (адреса, ядра, перенос несущей, видит ли клетка кадр — на
        хосте и на устройстве). Геометрия от кадра не зависит — у прямого взгляда план держится с сеткой."""
        torch, dev = _torch()
        cell, ring, inside, q = _plan_numbers(octs, cx, cy, sigma, oct_i, base, only)
        ker, rm = _bank(q)
        t = torch.as_tensor(np.concatenate([cell.ravel(), ring.ravel()]), device=dev)   # одна передача
        idx, ramp, seen = _addresses(t[:cell.size].view(cell.shape), t[cell.size:].view(ring.shape), rm)
        return idx, ker, ramp, inside, seen

    def _planned(self, octs, cx, cy, sigma, oct_i, base: int, only, keep):
        """План сетки (`_plan`) — из хранилища прямого взгляда, если оно есть (план от кадра не зависит и держится вместе с
        сеткой), иначе свежий."""
        plan = keep.get("plan") if keep is not None else None
        if plan is None:
            plan = self._plan(octs, cx, cy, sigma, oct_i, base, only)
            if keep is not None:
                keep["plan"] = plan
        return plan

    def _gather_t(self, octs, cx, cy, sigma, oct_i, base: int = 0, only=None, keep=None) -> tuple:
        """Габоры всех клеток — там, где их читали (на устройстве): (z (кольца, спицы, ориентации), среднее клетки её
        гауссианой (кольца, спицы) — из ТОЙ ЖЕ окрестности, что и габор, видит ли клетка кадр (на хосте)). Все клетки читают
        кадр разом (`_plan`): окрестности — одним извлечением, отклики — одним матмулом на кольцо. `only` — читать лишь эти
        клетки (широкую камеру спрашивают только о тех, кого острая не видит). `keep` — хранилище геометрии прямого взгляда."""
        idx, ker, ramp, inside, seen = self._planned(octs, cx, cy, sigma, oct_i, base, only, keep)
        z, mean = _read(_pyramid(octs)[0], idx, ker, ramp, seen)
        return z, mean, inside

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

    def _gather_dc_t(self, octs, cx, cy, sigma, oct_i, base: int = 1, keep=None) -> tuple:
        """Цвет клетки — её среднее гауссианой по пирамиде оппонентности (Re и Im порознь), безразмерное своим населением,
        как и форма, — на устройстве → (цвет, читала ли клетка (на хосте)). `base` — октава, с которой начинается пирамида
        (цвет строится с половины кадра); `keep` — хранилище адресов окрестностей прямого взгляда (`_keep`)."""
        idx, ker, _ramp, inside, seen = self._planned(octs, cx, cy, sigma, oct_i, base, None, keep)
        return _read_dc(_pyramid(octs)[0], idx, ker, seen), inside


    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = SHARP_CAM[1],
               wide=None, wide_fov: float = WIDE_CAM[1]) -> "Frames":
        """Кадр раскладывается по разу, взгляды ходят по нему даром: пирамида от взгляда не зависит, от него
        зависит только сетка. Раскладка источника, повторившаяся (поток), записана (`_recorded`): разложение живёт в буферах
        записи до следующего кадра той же раскладки — взгляды по кадру снимаются, пока он текущий."""
        eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right)),
                ("wide", None if wide is None else np.asarray(wide))]
        rec = _recorded(eyes)
        if rec is not None:                                   # раскладка источника записана — один повтор на кадр
            w = rec.get("wide")
            return Frames(rec["left"], rec["opp"] if bool(rec["any"]) else None, rec.get("right"),
                          tuple(rec["left"][0].shape), float(fov_deg), w, None if w is None else tuple(w[0].shape),
                          float(wide_fov))
        g, opp = _channels(eyes[0][1])
        rg = None if right is None else _grey(eyes[1][1])     # правый глаз — форма и биение; цвет берётся левым
        wg = None if wide is None else _grey(eyes[2][1])
        return Frames(_octaves(g), None if opp is None else _octaves(opp),
                      None if rg is None else _octaves(rg), tuple(g.shape), float(fov_deg),
                      None if wg is None else _octaves(wg),
                      None if wg is None else tuple(wg.shape), float(wide_fov))

    def look(self, left, right=None, fov_deg: float = SHARP_CAM[1],
             gaze=(0.0, 0.0), verge: float = 0.0, colour: bool = True) -> Sight:
        """Кадр (⊕ правый) → моды. `gaze` — рад от оси источника, `verge` — угол сведения (рад).
        Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром (`frames`) —
        тогда взгляд по нему бесплатен."""
        fr = left if isinstance(left, Frames) else self.frames(left, right, fov_deg)
        if float(gaze[0]) != 0.0 or float(gaze[1]) != 0.0:
            aside = self._aside(fr, gaze, float(verge), colour)
            if aside is not None:
                return aside
        fov_deg = fr.fov
        cx, cy, sigma, oct_i, ecc, indep, foc, edge = self._grid(fr.shape, fov_deg, gaze)
        straight = self._keep(fr, fov_deg, gaze)              # адреса окрестностей прямого взгляда — с геометрией сетки
        # все источники взгляда читают кадр разом на устройстве: левый глаз ⊕ широкая камера за острым кадром (её спрашивают
        #   только о клетках, которых острая не видит) ⊕ цвет ⊕ правый глаз
        zl, _m, seen = self._gather_t(fr.grey, cx, cy, sigma, oct_i, keep=straight("grey"))
        part = {"left": zl}
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gaze)
            part["wide"], _m, wseen = self._gather_t(fr.wide, wx, wy, wsg, woi, only=~seen, keep=straight("wide"))
        if fr.opp is not None and colour:                     # посадка цвета не читает
            part["hue"] = self._gather_dc_t(fr.opp, cx, cy, sigma, oct_i, keep=straight("opp"))[0]
        if fr.right is not None:
            # правый глаз смотрит в ту же точку мира: его сетка повёрнута на угол сведения, поэтому ноль биения
            # стои́т на горизонте фиксации, а не на бесконечности; у прямого взгляда без сведения сетка правого — та же,
            # что у левого, и её план держится с ней
            rx, ry, rs, ro, _, ri, _, _ = self._grid(fr.shape, fov_deg, (gaze[0] - verge, gaze[1]))
            part["right"], _m, seen_r = self._gather_t(fr.right, rx, ry, rs, ro,
                                                       keep=straight("right") if verge == 0.0 else None)
        # всё, что после сбора, — там же, где читали (`_percept`); назад — одной передачей (`_back`)
        post = straight("post") if verge == 0.0 else None   # маски прямого взгляда держатся с его хранилищем
        torch, dev = _torch()
        # вес независимости — на клетку: у одного кольца часть спиц читает острая камера, часть — широкая
        ind = np.broadcast_to(indep[:, None], seen.shape)
        take = mono = pair = ri_w = seen_m = None
        # клетку вне острого кадра читает широкий — та же сетка, свой источник и масштаб (`indep` сам решает,
        # независимо ли измерение)
        if fr.wide is not None:
            t = (~seen) & wseen
            if t.any():
                take = _mask(post, "take", t)
                ind = np.where(t, wind[:, None], ind)       # клетка, взятая широкой, — с её весом, а не всё кольцо
                seen = seen | t
                mono = t                         # эти клетки видит только широкая камера
        if fr.right is not None:
            # биение — только где оба глаза видели один источник: периферия одноглаза (широкая камера одна), а клетке, чья
            # правая сетка ушла за кадр, отвечать нечем
            pair = _mask(post, "pair", seen & seen_r if mono is None else (seen & seen_r & ~mono))
            ri_w = _weights(post, "ri", np.broadcast_to(ri[:, None], seen.shape))
            seen_m = _mask(post, "seen", seen)
            seen = seen | seen_r          # клетку, которую видит только правый, тоже держим
            # цвет — одним глазом: в сведённой точке оба видят один цвет
        z, beat, disp = _percept(part["left"], part.get("wide"), part.get("right"), take, _weights(post, "ind", ind), ri_w,
                                 pair, seen_m, torch.clamp(_weights(post, "sigma", sigma, torch.float64), min=_SIGMA_MIN),
                                 float(foc) * np.tan(float(verge)))
        host = _back({"z": z, "beat": beat, "hue": part.get("hue"), "disp": disp})
        sight = Sight(host["z"], host["hue"], host["beat"], seen, ecc, sigma, (float(gaze[0]), float(gaze[1])), float(verge),
                      foc, edge, alpha=self._alpha)
        if disp is not None:
            sight._disp = host["disp"]
        sight.dev = (z, _mask(post, "seen_all", seen), disp)
        return sight

    def _aside(self, fr, gaze, verge: float, colour: bool) -> "Sight | None":
        """ВЗГЛЯД В СТОРОНУ — одной записью устройства. Сетки источников считает хост (дёшево), из них — малые числа планов
        (`_plan_numbers`); всё, что после сбора, хост знает заранее (какие клетки берёт широкая камера и с каким весом, пара,
        масштабы колец, сведение) — и это едет туда ОДНОЙ передачей: запись строит адреса, читает кадр, складывает перцепт и
        диспаритет теми же законами, что прямой взгляд (числа те же до бита), назад — одна строка. Запись — на глаз и
        источники взгляда. None — записи не место (разложение кадра не записано и буферы пирамид не стоят; кольцо вне таблицы
        ядер): взгляд идёт прямо (`look`)."""
        torch, dev = _torch()
        srcs = {k: o for k, o in (("left", fr.grey), ("wide", fr.wide), ("hue", fr.opp if colour else None),
                                  ("right", fr.right)) if o is not None}
        kept = {k: _KEPT.get(id(o)) for k, o in srcs.items()}
        if dev.type != "cuda" or any(v is None or v[0] is not srcs[k] for k, v in kept.items()):
            return None
        cx, cy, sigma, oct_i, ecc, indep, foc, edge = self._grid(fr.shape, fr.fov, gaze)
        cl, rl, seen, ql = _plan_numbers(fr.grey, cx, cy, sigma, oct_i, 0, None)
        plans = {"left": (cl, rl, ql)}
        take = np.zeros_like(seen)
        ind = np.broadcast_to(indep[:, None], seen.shape)
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gaze)
            cw, rw, wseen, qw = _plan_numbers(fr.wide, wx, wy, wsg, woi, 0, ~seen)
            plans["wide"] = (cw, rw, qw)
            take = (~seen) & wseen
            ind = np.where(take, wind[:, None], ind)
        seen_l = seen | take
        if "hue" in srcs:
            ch, rh, _hs, qh = _plan_numbers(fr.opp, cx, cy, sigma, oct_i, 1, None)
            plans["hue"] = (ch, rh, qh)
        pair, ri, seen_all = np.zeros_like(seen), np.zeros(seen.shape), seen_l
        if fr.right is not None:
            rx, ry, rs, ro, _re, rind, _rf, _rd = self._grid(fr.shape, fr.fov, (float(gaze[0]) - verge, float(gaze[1])))
            cr, rr, seen_r, qr = _plan_numbers(fr.right, rx, ry, rs, ro, 0, None)
            plans["right"] = (cr, rr, qr)
            pair = seen_l & seen_r & ~take
            ri = np.broadcast_to(rind[:, None], seen.shape)
            seen_all = seen_l | seen_r
        if not all(_in_table(q) for _c, _r, q in plans.values()):
            return None                                   # кольцо вне таблицы ядер — план со своими ядрами (прямо)
        pack = np.concatenate([a.ravel() for c, r, q in plans.values() for a in (c, r, np.rint((q - 2.0) * 1000.0))]
                              + [a.ravel() for a in (take, ind, ri, pair, seen_l)]
                              + [np.maximum(np.asarray(sigma, dtype=float), _SIGMA_MIN), [float(foc) * np.tan(verge)]])
        key = (id(self), tuple((k, id(v[1])) for k, v in kept.items()))
        rec = _ASIDE.get(key)
        if rec is None:
            rec = self._aside_record(key, plans, {k: v[1] for k, v in kept.items()}, seen.shape, pack)
        np.copyto(rec["host"].numpy(), pack)
        rec["inp"].copy_(rec["host"], non_blocking=True)
        rec["graph"].replay()
        out = rec["out"].cpu().numpy()                        # одна передача назад — перцепт, биение, цвет, диспаритет
        r, sp = seen.shape
        at = 0

        def modes(shape):
            nonlocal at
            n = 2 * int(np.prod(shape))
            a = out[at:at + n].view(np.complex128).reshape(shape).astype(np.complex64)
            at += n
            return a
        z = modes((r, sp, ORIENTS))
        beat = modes((r, sp, ORIENTS)) if fr.right is not None else None
        hue = modes((r, sp)) if "hue" in plans else None
        sight = Sight(z, hue, beat, seen_all, ecc, sigma, (float(gaze[0]), float(gaze[1])), verge, foc, edge, alpha=self._alpha)
        if fr.right is not None:
            sight._disp = out[at:at + r * sp].reshape(r, sp)
        return sight

    def _aside_record(self, key, plans: dict, bufs: dict, shape, pack) -> dict:
        """Запись взгляда в сторону (`_aside`): буферы входа (закреплённый на хосте и на устройстве) и выхода, граф устройства
        — разогрев вне записи, запись; держится не больше восьми, старейшая уходит."""
        torch, dev = _torch()
        r, sp = shape
        parts = []
        for k in plans:
            parts += [(k + ".cell", (5, r, sp)), (k + ".ring", (4, r)), (k + ".tidx", (r,))]
        parts += [("take", (r, sp)), ("ind", (r, sp)), ("ri", (r, sp)), ("pair", (r, sp)), ("seen", (r, sp)), ("sg", (r,)),
                  ("shift", ())]
        rec = {"host": torch.empty(pack.size, dtype=torch.float64, pin_memory=True),
               "inp": torch.zeros(pack.size, dtype=torch.float64, device=dev)}
        ker_t, rm = _table()

        def body():
            v, at = {}, 0
            for nm, shp in parts:
                n = int(np.prod(shp))
                v[nm] = rec["inp"][at:at + n].view(shp)
                at += n
            got = {}
            for k in plans:
                idx, ramp, seen = _addresses(v[k + ".cell"], v[k + ".ring"], rm)
                ker = ker_t[v[k + ".tidx"].long()]
                got[k] = _read_dc(bufs[k], idx, ker, seen) if k == "hue" else _read(bufs[k], idx, ker, ramp, seen)[0]
            z, beat, disp = _percept(got["left"], got.get("wide"), got.get("right"), v["take"] > 0.5 if "wide" in got else None,
                                     v["ind"].float(), v["ri"].float(), v["pair"] > 0.5, v["seen"] > 0.5, v["sg"], v["shift"])
            out = [z] + ([beat] if beat is not None else []) + ([got["hue"]] if "hue" in got else []) + (
                [disp] if disp is not None else [])
            return torch.cat([(torch.view_as_real(t) if t.is_complex() else t).reshape(-1).to(torch.float64) for t in out])
        np.copyto(rec["host"].numpy(), pack)
        rec["inp"].copy_(rec["host"])
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            body()                                                # разогрев вне записи
        torch.cuda.current_stream().wait_stream(side)
        rec["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rec["graph"], capture_error_mode="thread_local"):
            rec["out"] = body()
        if len(_ASIDE) >= 8:
            _ASIDE.pop(next(iter(_ASIDE)))
        _ASIDE[key] = rec
        return rec

    def form(self, fr: "Frames") -> "Form":
        """Прямой взгляд пути ФОРМЫ — тем же разложением кадра, что и взгляды пути движения, и там, где его читали (на
        устройстве): левый глаз ⊕ широкая камера за острым кадром ⊕ цвет; пары нет — биение читает путь движения. Сетка
        прямого взгляда одна на всю жизнь источника, и всё, что от кадра не зависит (планы, какие клетки берёт широкая
        камера и с каким весом независимости), держится с её хранилищем (`_keep`)."""
        torch, dev = _torch()
        gz = (0.0, 0.0)
        cx, cy, sigma, oct_i, ecc, indep, _foc, _edge = self._grid(fr.shape, fr.fov, gz)
        straight = self._keep(fr, fr.fov, gz)
        z, lm, seen = self._gather_t(fr.grey, cx, cy, sigma, oct_i, keep=straight("grey"))
        const = straight("form")                              # что от кадра не зависит — на устройстве, раз на источник
        wide = None
        if fr.wide is not None:
            wx, wy, wsg, woi, _we, wind, _wf, _wd = self._grid(fr.wshape, fr.wfov, gz)
            wide = self._gather_t(fr.wide, wx, wy, wsg, woi, only=~seen, keep=straight("wide"))
        if "seen" not in const:
            take = (~seen) & wide[2] if wide is not None else np.zeros_like(seen)
            # клетка, взятая широкой камерой, — с её весом независимости, а не всё кольцо
            ind = np.where(take, wind[:, None], indep[:, None]) if take.any() else np.broadcast_to(indep[:, None], seen.shape)
            const.update(take=torch.as_tensor(take, device=dev) if take.any() else None,
                         ind=torch.as_tensor(np.ascontiguousarray(ind), dtype=torch.float32, device=dev)[..., None],
                         seen=torch.as_tensor(seen | take, device=dev))
        if const["take"] is not None:
            z = torch.where(const["take"][..., None], wide[0], z)
            lm = torch.where(const["take"], wide[1], lm)
        seen = const["seen"]
        z = _decorrelate_t(z) * const["ind"]
        hue = hue_read = None
        if fr.opp is not None:
            hue, inside = self._gather_dc_t(fr.opp, cx, cy, sigma, oct_i, keep=straight("opp"))
            if "hue_read" not in const:
                const["hue_read"] = torch.as_tensor(inside, device=dev)
            hue_read = const["hue_read"]
        # яркость — контрастом Вебера к населению видящих клеток: общая яркость кадра (экспозиция, время суток) выпадает
        mean = (lm * seen).sum() / torch.clamp(seen.sum(), min=1)
        lum = torch.where(seen, torch.where(mean > 1e-9, (lm - mean) / mean, torch.zeros_like(lm)),
                          torch.full_like(lm, float("nan")))
        return Form(z, lum, hue, hue_read, seen, ecc, self._alpha)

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
    """Мелкие клетки сетчатки (клетка в центре — пиксель источника) — путь формы (`Eye.form`); кадр раскладывается раз
    (`Frames` от сетчатки не зависит), оба класса клеток читают его."""
    global _PARVO
    if _PARVO is None:
        _PARVO = Eye(PIXEL_DEG)
    return _PARVO


def default_eye() -> "Eye":
    """Крупные клетки сетчатки (`LARGE_CELL_DEG`) — путь движения: стоячее поле, ландшафт взгляда, пара и посадка."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
