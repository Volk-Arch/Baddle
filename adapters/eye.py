"""Глаз: свет → лог-полярная сетчатка от взгляда → габор в собственном масштабе клетки → делительная нормировка
амплитуд → комплексные моды z (`docs/eye.md` §4). Масштаб — не отдельная ось, а эксцентриситет: клетка дальше от
фовеи крупнее, её габор длиннее. Модуль моды несёт «что», мелкие клетки — ещё светлоту и цвет поверхности, биение двух глаз
`beat = z_L·conj(z_R)` — «где» и «одно ли видят оба глаза» (`disparity` — в тангенсе угла, сведение `verge`, слияние `fuse`);
энергию Σ|z| читает `saccade_field`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

TWO_PI = 2.0 * np.pi

ORIENTS = 8          # ориентаций габора (22.5°)

# Сетчатка — постоянная тела в углах: фовея, полуполе и клетка в центре каждого класса объявлены здесь, кольца и спицы
# выводятся из них (`retina_shape`). Камера — только свет: источник решает, в какой пиксель попадает направление клетки,
# попадает ли вообще и насколько резко (габор не тоньше `_SIGMA_MIN` его отсчётов); устройство сетчатки от камеры не зависит,
# и дальше сбора клеток пикселей нет (Игорь 09-28: «субстрат не должен чувствовать разрешения вообще»).
# СЕТЧАТКА ОДНА, ФОВЕЯ ОДНА: у человека острота падает вдвое на E₂ ≈ 2.5° от центра (MAR₀·(1 + e/E₂)) — это и радиус фовеи;
#   клетки обоих классов растут с эксцентриситетом одним законом от неё (`Eye._angles`).
FOVEA_HALF_DEG = 2.5
# КАМЕРЫ ТЕЛА — ПАРА (Игорь 10-01: «остаться должно 2 камеры, угол максимально возможный, ближе к человеку… слева вдали не видно,
#   справа вдали тоже»): каждый глаз — дырочная камера `CAM`, развёрнутая наружу на `toe` закона источника (левый на −toe, правый
#   на +toe): вдвоём видят середину ±(поле/2 − toe), дальний край — каждый свой, височный серп человека (бинокулярное поле к
#   полному у человека ≈ 60/100°, у пары 45/75°). Источник без `toe` — параллельные глаза (записи до 10-01, карточки, столы).
# ФОВЕЯ — ФОКУС, ПЕРИФЕРИЯ — ПРОТЯЖЁННОСТЬ: 3584 точки на 120° — фокус 1034.6, тот же, что у прежней острой камеры 2048 на 90°
#   (1024; 09-27, Игорь: «камеру 2048 насовсем» — запись квартала `carla_live2048`, пять сидов: своё на следующих кругах 104
#   из 602 взглядов в названное; те же кадры, сжатые до 1024 — фокус 512, — 1 из 683: клетки фовеи упирались в пол пикселя). Фовея
#   (18.1 точки/° у оси камеры, у 2048 на 90° — 17.9), `FINE_CELL_DEG` и острота остаются; ширина выбирает только
#   протяжённость (кадр 16:9 — ±60° × ±44.3° у каждого глаза).
CAM = (3584, 120.0)        # глаз тела: ширина в пикселях ⊕ поле в градусах (знание хоста о камере, не сетчатки)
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
_OCTAVES = 6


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
        #   прожито прожитое глаза (свидетели пути, `Vision._way`)
        self.source = None
        # акт хранится в радианах; безразмерное сведение выводит `verge_norm`
        self.gaze = gaze            # (2,) рад в системе головы — куда смотрю
        self.verge = float(verge)   # рад — на какой дальности свожу
        self.edge = edge            # (RINGS+1,) рад — границы колец
        self._disp = None
        self.dev = None             # (моды, видит ли клетка) там, где их читали (на устройстве) — стоячему полю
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
        его сдвигом в углах головы, прочитанным картой каждой камеры (`_map_read`). `nan`, если клетка беспарна (или, у взгляда
        глаза, её сдвиг тоньше полуточки левого глаза — пара его от нуля не отличает). Взгляд глаза читает его там же, где моды
        (`_disparity_t`), и привозит с ними; здесь — для взгляда, собранного не глазом.

        Горизонтальный сдвиг поворачивает фазу клетки на k·d·cosθ; сложение фазоров по ориентациям и есть
        взвешивание апертурой. Однозначность ±σ клетки: периферия груба, фовея тонка. Биение меряет остаток от
        точки сведения, поэтому к нему прибавлен tan(verge). Популяция каналов дальности вместо argmax по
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
                sg = np.asarray(self.sigma, dtype=float)
                grid = np.linspace(-sg, sg, _DISP_GRID, axis=-1)                  # (кольца, сетка), тангенс угла
                self._disp = np.where(ok, np.take_along_axis(grid, idx, axis=1), np.nan) + np.tan(self.verge)
        return self._disp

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
        # сведение — сдвиг сетки правого глаза в углах головы у этой клетки: диспаритет — tg tx_L − tg tx_R
        return 0.0 if not np.isfinite(d) else float(ax[r, sp] - np.arctan(np.tan(ax[r, sp]) - d))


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


def _channels(frame, colour: bool = True, planes: str = "RGB") -> tuple:
    """Один проход по кадру → (яркость, оппонентность) — на устройстве (`_torch`): туда уходит сырой свет кадра (uint8, одна
    передача, плоскости как их отдал источник — `planes`, `_light`), а яркость, цвет и октавы делаются там же, где их читают
    клетки. Цвет строится сразу с половины разрешения: парво несёт тон, а не край. Серый кадр отдаёт цвет None."""
    torch, dev = _torch()
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev), None
    f = torch.from_numpy(np.require(a, requirements=["C", "W"])).to(dev).to(torch.float32)   # один перевод
    grey, opp = _light(f, planes)
    if not colour or (a.shape[0] // 2) * 2 < 8 or (a.shape[1] // 2) * 2 < 8:
        return grey, None
    opp = opp()
    return grey, (opp if bool((opp.abs() > 1e-6).any()) else None)


def _light(f, planes: str = "RGB") -> tuple:
    """Свет плоскостей источника на устройстве (float) → (яркость — среднее красного, зелёного и синего, цвет по требованию):
    модуль — насыщенность, аргумент — тон (цветовой круг цикличен, и фаза ему родная); цвет — с половины разрешения.
    `planes` — порядок плоскостей, как их отдаёт источник («RGB» дома, «BGRA» у движка мира): цвета берутся по нему там же, где
    их читают. """
    torch, _dev = _torch()
    ri, gi, bi = (planes.index(c) for c in "RGB")
    grey = (f[..., ri] + f[..., gi] + f[..., bi]) / 3.0      # среднее трёх цветов

    def opp():
        hp = _half(f)
        rh, gh, bh = hp[..., ri], hp[..., gi], hp[..., bi]
        return torch.complex(rh - gh, 0.5 * (rh + gh) - bh)
    return grey, opp


def _grey(frame, planes: str = "RGB"):
    return _channels(frame, colour=False, planes=planes)[0]       # только яркость — приборам


_RECORDED: dict = {}             # раскладка источника (формы кадров глаз) → записанное разложение кадра: граф ⊕ свет ⊕ октавы
_SIGHTED: dict = {}              # раскладки, виденные раз: записывается та, что повторилась (поток), а не всякий кадр своей формы


def _recorded(eyes, planes: str = "RGB") -> "dict | None":
    """РАЗЛОЖЕНИЕ КАДРА ЗАПИСАНО: раскладка источника, повторившаяся, записана графом устройства — каждый следующий кадр есть
    копия сырого света глаз (uint8) в закреплённую память хоста и один повтор записи (передача ⊕ яркость ⊕ цвет ⊕ октавы ⊕
    буферы пирамид — те же действия, что в `_channels` и `_octaves`, числа те же до бита; плоскости едут как их отдал источник,
    `planes`). `eyes` — [(глаз, кадр или None), левый первым] → {глаз: октавы, "opp": октавы цвета, "any": есть ли цвет (на устройстве)} — или None, когда записи не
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
    key = (planes,) + tuple(None if x is None else x.shape for _k, x in eyes)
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
            gone = set()
            for k in old["out"]["flat"]:
                gone.add(id(_KEPT[id(old["out"][k])][1]))
                del _KEPT[id(old["out"][k])]
            # …и с записями взглядов по этим буферам: адрес освобождённого буфера достаётся новому, и старая запись взгляда
            #   читала бы чужую память
            for key in [key for key in _LOOKS if any(i in gone for i in key[2])]:
                del _LOOKS[key]
        rec = {"pins": {k: torch.empty(x.shape, dtype=torch.uint8, pin_memory=True) for k, x in eyes if x is not None}}
    for k, x in eyes:
        if x is not None:
            np.copyto(rec["pins"][k].numpy(), x)                    # плоскости как есть — одна сплошная копия
    if fresh:
        def decompose():
            grey, opp = _light(rec["pins"]["left"].to(dev, non_blocking=True).to(torch.float32), planes)
            opp = opp()
            out = {"left": _octaves(grey), "opp": _octaves(opp), "any": (opp.abs() > 1e-6).any()}
            for k in rec["pins"]:
                if k != "left":
                    g_k, o_k = _light(rec["pins"][k].to(dev, non_blocking=True).to(torch.float32), planes)
                    out[k], out["ropp"] = _octaves(g_k), _octaves(o_k())          # каждый глаз — светлота ⊕ цвет
            out["flat"] = {k: _flat(out[k]) for k in out if k != "any"}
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


def _kernels(sigma: float):
    """Габор одной клетки масштаба `sigma` (`_ring_kernels`) → (ядро (ORIENTS, окрестность), радиус, k, Re ядраᵀ,
    Im ядраᵀ) — прибору, рисующему клетку."""
    ker, rm, k = _ring_kernels([sigma])
    kre, kim = ker[0, :, :ORIENTS].cpu().numpy(), ker[0, :, ORIENTS:2 * ORIENTS].cpu().numpy()
    return (kre + 1j * kim).T.astype(np.complex64), rm, float(k[0]), kre, kim


def _decorrelate_t(z):
    """Делительная нормировка на амплитудах (у фазы делить нечего), на устройстве: знаменатель — энергия клетки ⊕ rms всего
    населения мод, свободного числа нет, и контраст из кода выпадает."""
    torch, _dev = _torch()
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
    torch, dev = _torch()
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


def _percept(zl, zr, take, ind, ri, pair, sg, shift) -> tuple:
    """Всё, что после сбора, — там же, где читали (на устройстве): клетку, которую видит только правый глаз (`take`, его край
    поля), берёт он; делительная нормировка с весом независимости клетки (`ind`, `ri`), биение — только где видят оба глаза
    (`pair`; прочим — `nan`, а не число), диспаритет и слияние (`_disparity_t`) → (моды, биение, диспаритет, слияние); без
    правого глаза — (моды, None, None, None). МОДЫ — ОДНОГО ГЛАЗА там, где он видит: форма и ход мира читаются левым, за его
    краем — правым; биение — где видят оба."""
    torch, _dev = _torch()
    if take is not None:
        zl = torch.where(take[..., None], zr, zl)
        ind = torch.where(take, ri, ind)
    zl = _decorrelate_t(zl) * ind[..., None]
    if zr is None:
        return zl, None, None, None
    zr = _decorrelate_t(zr) * ri[..., None]
    beat = torch.where(pair[..., None], zl * torch.conj(zr), torch.full_like(zl, float("nan")))
    disp, fuse = _disparity_t(beat, sg, shift)
    return zl, beat, disp, fuse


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


def _octaves_t(octs) -> tuple:
    """Где лежат октавы пирамиды в её буфере — на устройстве (смещения, высоты и ширины октав, float64): план строится там
    (`_plan_t`). Раз на пирамиду, по её тождеству."""
    torch, dev = _torch()
    hit = _META.get(id(octs))
    if hit is not None and hit[0] is octs:
        return hit[1]
    _buf, off, shapes = _pyramid(octs)
    t = torch.as_tensor(np.concatenate([off.astype(float), np.asarray(shapes, dtype=float).ravel()]), device=dev)
    meta = (t[:len(shapes)], t[len(shapes):].view(len(shapes), 2))
    if len(_META) >= 16:
        _META.pop(next(iter(_META)))
    _META[id(octs)] = (octs, meta)
    return meta


def _plan_t(meta, cx, cy, sigma, oct_i, base: int, only) -> tuple:
    """План сетки на устройстве: клетки в своих октавах (номер октавы кольца от `base`, её масштаб, центр клетки в пикселях
    октавы и ближайший отсчёт; видит ли клетка кадр; `only` — читать лишь эти клетки), масштаб кольца в его октаве q (σ
    отсчётов до тысячной; кольцо, не видящее кадра, окрестности не раздувает) и его строка таблицы ядер → (на клетку
    (5, кольца, спицы): сдвиг до истинного центра x · y, видит ли, ближайший отсчёт x · y; на кольцо (4, кольца): начало его
    октавы в буфере пирамиды, её высота и ширина, волна несущей π/q; видит ли; строка таблицы ядер). Кольцо крупнее таблицы
    (q за 4.199 — σ за 134 px в верхней октаве: клетка шире четверти кадра, у края поля) читается её крайней строкой."""
    torch, _dev = _torch()
    off, hw = meta
    o = torch.clamp(oct_i - base, 0, off.numel() - 1)
    sc = torch.pow(2.0, (o + base).double())
    px, py = cx / sc[:, None], cy / sc[:, None]
    ipx, ipy = torch.round(px), torch.round(py)
    inside = (ipx >= 0.0) & (ipx < hw[o, 1][:, None]) & (ipy >= 0.0) & (ipy < hw[o, 0][:, None])
    if only is not None:
        inside = inside & only
    q = torch.round(torch.clamp(sigma / sc, min=_SIGMA_MIN) * 1000.0) / 1000.0       # масштаб клетки в её октаве
    q = torch.where(inside.any(dim=1), q, torch.full_like(q, _SIGMA_MIN))
    ker_t, _rm = _table()
    tidx = torch.clamp(torch.round((q - 2.0) * 1000.0), 0.0, float(ker_t.shape[0] - 1)).long()
    return (torch.stack([px - ipx, py - ipy, inside.double(), ipx, ipy]), torch.stack([off[o], hw[o, 0], hw[o, 1], np.pi / q]),
            inside, tidx)


def _addresses(cell, ring, rm: int) -> tuple:
    """План на устройстве из чисел плана (`_plan_t`): адреса окрестностей всех клеток — начало октавы ⊕ строка·ширина ⊕
    столбец (кольца × спицы × окрестность самого крупного кольца), строки и столбцы окрестности зажаты порознь (край кадра
    продолжается своим последним отсчётом); перенос несущей в истинный центр клетки плоской волной e^{ik·δ} (ядро стоит в
    целом отсчёте); видит ли клетка кадр."""
    torch, dev = _torch()
    d = torch.arange(-rm, rm + 1, device=dev, dtype=torch.float64)
    off, h, w = ring[0][:, None, None], ring[1][:, None, None], ring[2][:, None, None]
    rows = (off + torch.minimum(torch.clamp(cell[4][..., None] + d, min=0.0), h - 1.0) * w).long()
    cols = torch.minimum(torch.clamp(cell[3][..., None] + d, min=0.0), w - 1.0).long()
    cth, sth = _orients()
    a = (-ring[3][:, None, None] * (cell[0][..., None] * cth + cell[1][..., None] * sth)).float()
    return (rows[..., :, None] + cols[..., None, :]).flatten(2), torch.complex(torch.cos(a), torch.sin(a)), cell[2] > 0.5


def _read(buf, idx, ker, ramp, seen) -> tuple:
    """Габоры всех клеток по плану — окрестности одним извлечением из буфера пирамиды, отклики одним матмулом на кольцо →
    (z (кольца, спицы, ориентации), среднее клетки её гауссианой (кольца, спицы) — из ТОЙ ЖЕ окрестности, что и габор)."""
    torch, _dev = _torch()
    out = torch.bmm(buf[idx], ker)                                          # (кольца, спицы, Re · Im · среднее)
    z = torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]) * ramp * seen[..., None]
    return z, out[..., 2 * ORIENTS] * seen


def _read_mean(buf, idx, ker, seen):
    """Цвет клетки по плану — её среднее гауссианой по пирамиде оппонентности (Re и Im порознь), в единицах самой камеры (уровни
    серого: Re = R − G, Im = ½(R + G) − B)."""
    torch, _dev = _torch()
    g = ker[..., 2 * ORIENTS:]                                             # гауссиана среднего, (кольца, окрестность, 1)
    return torch.complex(torch.bmm(buf[:, 0][idx], g)[..., 0], torch.bmm(buf[:, 1][idx], g)[..., 0]) * seen


_MAP_SIGMA = 2.0 * _SIGMA_MIN    # σ ядра клетки в отсчётах её карты: октава ставит отсчёт ядра в ½…1 отсчёта кадра
_KER = None                      # (ядро σ = _MAP_SIGMA, смещения его окрестности) — на устройстве, раз на процесс (как `_DISP_T`)


def _map_read(octs, grid, sig, shape) -> tuple:
    """КЛЕТКА ЧИТАЕТ КАМЕРУ ЕЁ ЛОКАЛЬНОЙ КАРТОЙ (путь движения — крупные клетки, они же пара; Игорь 10-01: «дело не в
    разрешении, а в алгоритме преобразования»): ядро клетки живёт в углах головы — изотропное, её собственного углового размера
    `sig`, — а точки его отсчётов суть угловые смещения, пронесённые якобианом камеры у клетки (`_grid_t`: масштаб, вытяжка края,
    перекос от разворота глаза), и читаются билинейно из октавы клетки. Ядро одно на все клетки (σ = `_MAP_SIGMA` его отсчётов):
    октава ставит отсчёт ядра в ½…1 отсчёта кадра. Источник грубее клетки (σ мельче `_SIGMA_MIN` его точек) отдаёт ей размытый
    свет — клетка шире ровно настолько; клетка крупнее верхней октавы читается её пределом. Под разворотом глаз один кусок мира
    ложится в два кадра разным масштабом и перекосом (на 30° вбок вытяжка p50 1.60, перекос края ±7°), и габор одного σ в точках
    кадра биения не держит: диспаритет в полосе 15–30° — r −0.11, ошибка 0.15 σ; прочитанный картой каждой камеры — r 0.90,
    0.06 σ (мерено 10-01 на синтетической паре, `scratchpad/rebuild/steps/s7_pair`). Бинокулярные клетки сравнивают глаза точка
    в точку в угле зрения, не в точках сетчатки (Barlow, Blakemore & Pettigrew 1967; Cumming & DeAngelis 2001). → (моды (кольца,
    спицы, ориентации), видит ли, σ клетки в углах головы — каким её прочли, вес независимости)."""
    global _KER
    torch, dev = _torch()
    if _KER is None:
        ker, rm, _k = _ring_kernels([_MAP_SIGMA])
        _KER = (ker[0], torch.arange(-rm, rm + 1, device=dev, dtype=torch.float32))
    ker, d = _KER
    cx, cy, _s, _o, _i, (jxx, jyx, jyy) = grid
    h, w = int(shape[0]), int(shape[1])
    s = torch.sqrt(jxx * jyy)                                   # точек на радиан — среднее геометрическое осей карты
    off, hw = _octaves_t(octs)
    top = _MAP_SIGMA * 2.0 ** (off.numel() - 1)
    nat = sig * s
    sp = torch.clamp(nat, _SIGMA_MIN, top)
    o = torch.clamp(torch.floor(torch.log2(sp / _SIGMA_MIN)), 0.0, float(off.numel() - 1)).long()
    sc = torch.pow(2.0, o.double())
    seff = sp / s
    k = seff / (_MAP_SIGMA * sc)                                # радиан головы на отсчёт ядра, в отсчётах октавы
    n = d.numel()
    dy, dx = d.repeat_interleave(n), d.repeat(n)                # окрестность ядра: строки — y, в строке — x (`_ring_kernels`)
    hh, ww = hw[o, 0].float()[..., None], hw[o, 1].float()[..., None]
    X = torch.minimum(torch.clamp((cx / sc).float()[..., None] + (jxx * k).float()[..., None] * dx, min=0.0), ww - 1.001)
    Y = torch.minimum(torch.clamp((cy / sc).float()[..., None] + (jyx * k).float()[..., None] * dx
                                  + (jyy * k).float()[..., None] * dy, min=0.0), hh - 1.001)
    x0, y0 = torch.floor(X), torch.floor(Y)
    fx, fy = X - x0, Y - y0
    wi = hw[o, 1].long()[..., None]
    base = off[o].long()[..., None] + y0.long() * wi + x0.long()
    buf = _pyramid(octs)[0]
    a, b, c_, d_ = buf[base], buf[base + 1], buf[base + wi], buf[base + wi + 1]
    v = (a + (b - a) * fx) * (1.0 - fy) + (c_ + (d_ - c_) * fx) * fy
    out = v @ ker
    seen = (cx >= 0.0) & (cx < w) & (cy >= 0.0) & (cy < h)
    z = torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]) * seen[..., None]
    cap = 0.5 * min(h, w)
    indep = torch.clamp(nat / _SIGMA_MIN, max=1.0) * torch.clamp(cap / torch.clamp(nat, min=1e-9), max=1.0)
    return z, seen, seff, indep


_META: dict = {}                 # id(пирамиды) → (пирамида, где лежат её октавы на устройстве) — `_octaves_t`
_LOOKS: dict = {}                # (класс клеток, мелкие клетки, источники взгляда, прямой ли, разворот глаз) → записанный взгляд (`Eye.look`)


class Frames:
    """Кадры пары, разложенные по разу пирамидами октав: яркость и цвет (с половины) каждого глаза. Глаза —
    дырочные камеры одного поля `fov`, развёрнутые наружу на `toe` (рад; левый на −toe, правый на +toe; 0 — параллельны):
    сетчатка одна, клетку читает глаз, что покрывает её направление."""

    __slots__ = ("grey", "opp", "right", "ropp", "shape", "fov", "toe")

    def __init__(self, grey, opp, right, shape, fov, toe=0.0, ropp=None):
        self.grey, self.opp, self.right, self.shape, self.fov, self.toe = grey, opp, right, shape, fov, float(toe)
        self.ropp = ropp


class Form:
    """Путь ФОРМЫ за кадр — мелкие клетки прямого взгляда (парво, клетка в центре — пиксель), оставшиеся там, где их читали
    (на устройстве): моды, яркость и цвет клетки. Сетчатка одна, классов клеток два: крупные (магно, `LARGE_CELL_DEG`) несут
    ход мира и стоячее поле, мелкие — форму. Стоячим полем мелкие клетки не держатся: ход мира за кадр заворачивает их фазу,
    чей бы ход её ни предсказывал (мерено 09-25 на записи кольца: перенесённые ходом крупных клеток, они объясняют следующий
    взгляд на 0.30 — хуже, чем не двигая вовсе, 0.32; земля под колёсами — на 0.07…0.10). Их держит то, у чего ход известен:
    путь (линии дороги, `process.vision.Vision._lines`), и плотный слой поля — мир, каким его держит поле (`InnerEye`): его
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
        torch, dev = _torch()
        ecc, edge = self._ang
        a, b = self._alpha, self._alpha + TWO_PI / self.spokes
        sig = 0.5 * np.sqrt(np.diff(edge) * 2.0 * ecc * np.sin(np.pi / self.spokes))
        t = torch.as_tensor(np.concatenate([ecc, edge, np.cos(a), np.sin(a), np.cos(b), np.sin(b), sig]), dtype=torch.float64,
                            device=dev)
        r, s = self.rings, self.spokes
        ecc_t, edge_t, ca, sa, cb, sb, sig_t = torch.split(t, [r, r + 1, s, s, s, s, r])
        self._geo = SimpleNamespace(ecc=ecc_t, edge=edge_t, ca=ca, sa=sa, cb=cb, sb=sb, sig=sig_t[:, None])
        return self._geo

    def _grid_t(self, shape, fov_deg: float, gaze, yaw: float = 0.0) -> tuple:
        """Сетка на устройстве при взгляде `gaze` (рад в системе головы, тензор (2,)) для камеры, развёрнутой на `yaw` (рад,
        вправо — плюс) → (cx, cy, σ, октава, вес независимости, локальная карта). Направление (tg tx, tg ty, 1) поворачивается в
        камеру (x′ = X·cos t − sin t, z′ = X·sin t + cos t) и ложится в кадр дырочной камерой (px = W/2 + f·x′/z′, py = H/2 −
        f·Y/z′; у параллельной z′ ≡ 1 — закон прежний до бита). Масштаб кольца — геометрическое среднее радиального и
        касательного следа клетки в пикселях, одно число на кольцо (на прямом взгляде след клетки от следа кольца не отходит и
        на 3%) — по его клеткам, что лежат в кадре этой камеры: за кадром тангенс растёт без меры (за четвертью оборота
        заворачивается), и у взгляда в сторону на 20° внешние кольца раздувались до полукадра. Направление за плоскостью камеры
        (z′ ≤ 0) или дальше четверти оборота от оси она не изображает. Зажим масштаба: клетка крупнее кадра источником не
        мерится, у края поля tan → ∞ — зажим спасает от аллокации. Вес независимости: кольцо тоньше пикселя повторяет тот же
        отсчёт, шире кадра — его среднее. ЛОКАЛЬНАЯ КАРТА камеры у клетки — якобиан, точек на радиан головы (∂x/∂tx, ∂y/∂tx,
        ∂y/∂(−ty)) = (f·sec²tx/z′², f·tg ty·sin t·sec²tx/z′², f·sec²ty/z′): ею клетка читает кадр (`_map_read`); у параллельной
        камеры на оси это f·I."""
        torch, _dev = _torch()
        c = self._geom_t()
        h, w = int(shape[0]), int(shape[1])
        f = focal_px(fov_deg, w)                     # один фокус на обе оси — закон дырочной камеры
        gx, gy = gaze[0], gaze[1]
        ct, st = float(np.cos(yaw)), float(np.sin(yaw))

        def depth(tx):
            return torch.tan(tx) * st + ct

        def to_px(tx, ty):
            z = torch.clamp(depth(tx), min=1e-6)
            return w * 0.5 + f * (torch.tan(tx) * ct - st) / z, h * 0.5 - f * torch.tan(ty) / z

        def far(tx, ty):
            return (tx.abs() >= 0.5 * np.pi) | (ty.abs() >= 0.5 * np.pi) | (depth(tx) <= 0.0)
        ax, ay = gx + c.ecc[:, None] * c.ca, gy + c.ecc[:, None] * c.sa
        cx, cy = to_px(ax, ay)
        beyond = far(ax, ay)
        ex, ey = gx + c.edge[:, None] * c.ca, gy + c.edge[:, None] * c.sa
        ix, iy = to_px(ex, ey)
        nx, ny = gx + c.ecc[:, None] * c.cb, gy + c.ecc[:, None] * c.sb
        bx, by = to_px(nx, ny)
        imaged = (~(beyond | far(ex[:-1], ey[:-1]) | far(ex[1:], ey[1:]) | far(nx, ny))
                  & (cx >= 0.0) & (cx < w) & (cy >= 0.0) & (cy < h))
        k = imaged.sum(dim=1)
        whole = (k == self.spokes) | (k == 0)             # кольцо в кадре целиком (или вовсе нет) — среднее всех спиц

        def ring_mean(a):
            return torch.where(whole, a.mean(dim=1), torch.where(imaged, a, torch.zeros_like(a)).sum(dim=1)
                               / torch.clamp(k, min=1))
        rad = ring_mean(torch.hypot(ix[1:] - ix[:-1], iy[1:] - iy[:-1]))
        tan = ring_mean(torch.hypot(bx - cx, by - cy))
        cx = torch.where(beyond, torch.full_like(cx, -1e9), cx)
        cy = torch.where(beyond, torch.full_like(cy, -1e9), cy)
        nat = 0.5 * torch.sqrt(torch.clamp(rad, min=1e-3) * torch.clamp(tan, min=1e-3))
        cap = 0.5 * min(h, w)
        sigma = torch.clamp(nat, _SIGMA_MIN, cap)
        oct_i = torch.clamp(torch.floor(torch.log2(sigma / _SIGMA_MIN)), 0.0, float(_OCTAVES - 1)).long()
        indep = torch.clamp(nat / _SIGMA_MIN, max=1.0) * torch.clamp(cap / torch.clamp(nat, min=1e-9), max=1.0)
        z = torch.clamp(depth(ax), min=1e-6)
        sx, sy = 1.0 / torch.cos(ax) ** 2, 1.0 / torch.cos(ay) ** 2
        jac = (f * sx / (z * z), f * torch.tan(ay) * st * sx / (z * z), f * sy / z)
        return cx, cy, sigma, oct_i, indep, jac

    def _grid(self, shape, fov_deg: float, gaze) -> tuple:
        """Сетка на хосте — приборам, рисующим клетки (`_grid_t`) → (cx, cy, σ, октава, ecc, indep, f, edge)."""
        torch, dev = _torch()
        cx, cy, sigma, oct_i, indep, _jac = self._grid_t(shape, fov_deg,
                                                         torch.as_tensor(np.asarray(gaze, dtype=float), device=dev))
        return (cx.cpu().numpy(), cy.cpu().numpy(), sigma.cpu().numpy(), oct_i.cpu().numpy(), self._ang[0],
                indep.cpu().numpy(), focal_px(fov_deg, int(shape[1])), self._ang[1])

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — они у тела и от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: все клетки разом — одно извлечение окрестностей и один матмул ─────────────
    def _plan(self, octs, grid, base: int = 0, only=None, rings: "int | None" = None) -> tuple:
        """ГДЕ клетки этого класса читают один источник — план на устройстве: из сетки (`_grid_t`) номера отсчётов
        окрестностей всех клеток (`_plan_t` · `_addresses`), их ядра (строки таблицы), перенос несущей к истинному центру,
        видит ли клетка кадр → (адреса, ядра, перенос, видит ли) — то, что читают `_read` и `_read_mean`. `only` — читать лишь
        эти клетки (правый глаз спрашивают о тех, кого левый не видит); `rings` — только эти первые кольца."""
        cx, cy, sigma, oct_i = grid[:4]
        if rings is not None:
            cx, cy, sigma, oct_i = cx[:rings], cy[:rings], sigma[:rings], oct_i[:rings]
        cell, ring, _inside, tidx = _plan_t(_octaves_t(octs), cx, cy, sigma, oct_i, base, only)
        ker_t, rm = _table()
        idx, ramp, seen = _addresses(cell, ring, rm)
        return idx, ker_t[tidx], ramp, seen

    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = CAM[1], toe_deg: float = 0.0, planes: str = "RGB") -> "Frames":
        """Кадры пары раскладываются по разу, взгляды ходят по ним даром: пирамида от взгляда не зависит, от него
        зависит только сетка. Раскладка источника, повторившаяся (поток), записана (`_recorded`): разложение живёт в буферах
        записи до следующего кадра той же раскладки — взгляды по кадру снимаются, пока он текущий. `fov_deg` · `toe_deg` — поле
        глаза и его разворот наружу, град (закон источника; 0 — глаза параллельны); `planes` — порядок плоскостей источника
        (`_light`)."""
        eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right))]
        rec = _recorded(eyes, planes)
        toe = float(np.radians(float(toe_deg)))
        if rec is not None:                                   # раскладка источника записана — один повтор на кадр
            return Frames(rec["left"], rec["opp"] if bool(rec["any"]) else None, rec["right"] if "right" in rec else None,
                          tuple(rec["left"][0].shape), float(fov_deg), toe,
                          ropp=rec["ropp"] if "ropp" in rec and bool(rec["any"]) else None)
        g, opp = _channels(eyes[0][1], planes=planes)
        rg, ro = (None, None) if right is None else _channels(eyes[1][1], planes=planes)     # правый глаз — биение и свой край поля, светлота и цвет
        return Frames(_octaves(g), None if opp is None else _octaves(opp), None if rg is None else _octaves(rg),
                      tuple(g.shape), float(fov_deg), toe, ropp=None if ro is None or opp is None else _octaves(ro))

    def look(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
             fine: "Eye | None" = None, reach: "float | None" = None) -> Sight:
        """Кадр (⊕ правый) → моды этого класса клеток у взгляда `gaze` (рад в системе головы) при сведении `verge` (рад);
        `fine` — мелкие клетки той же сетчатки, читаемые тем же взглядом (их путь формы — `Sight.fine`), в пределах `reach`
        (рад) от взгляда, если он дан. Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром
        (`frames`, он несёт и разворот глаз) — тогда взгляд по нему бесплатен; сырые кадры читаются параллельными глазами.
        ВЗГЛЯД — ОДНО ЧТЕНИЕ КАДРА НА УСТРОЙСТВЕ в две ступени: ГДЕ читать (`_where`: сетки обоих глаз и планы) и ПРОЧЕСТЬ
        (`_read_look`: локальные карты камер, перцепт, диспаритет). У записанной раскладки кадра (`_recorded`) это одна запись
        на класс, источники, цвет и разворот глаз: у прямого взгляда «где» от кадра не зависит и считается раз — запись только
        читает; у взгляда в сторону туда едут взгляд и сведение; назад — одна строка. Иначе то же прямо."""
        torch, dev = _torch()
        fr = left if isinstance(left, Frames) else self.frames(left, right, fov_deg)
        g, v = (float(gaze[0]), float(gaze[1])), float(verge)
        still = g == (0.0, 0.0) and v == 0.0
        rings = None if fine is None or reach is None else max(2, int(np.searchsorted(fine._ang[0], float(reach), side="right")))
        srcs = [o for o in (fr.grey, fr.opp if fine is not None else None, fr.right,
                            fr.ropp if fine is not None else None) if o is not None]   # цвет — мелким клеткам
        kept = [_KEPT.get(id(o)) for o in srcs]
        if dev.type == "cuda" and all(k is not None and k[0] is o for k, o in zip(kept, srcs)):
            # разворот глаз граф держит постоянными сетки — он в ключе записи
            key = (id(self), None if fine is None else (id(fine), rings), tuple(id(k[1]) for k in kept), still, fr.toe)
            rec = _LOOKS.get(key)
            if rec is None:
                rec = self._look_record(key, fr, fine, rings, still)
            if not still:
                rec.host.numpy()[:] = (g[0], g[1], v)
                rec.inp.copy_(rec.host, non_blocking=True)
            from adapters.device import replay
            # чтения взгляда — его собственные: буферы записи следующий повтор перепишет, а взгляд держат дольше (поле шагает
            #   им, проба копит их рядом)
            out = {k: (v.clone() if hasattr(v, "clone") else v) for k, v in replay(rec).items()}
        else:
            inp = torch.tensor((g[0], g[1], v), dtype=torch.float64, device=dev)
            out = self._read_look(fr, self._where(fr, inp, fine, rings), inp, fine)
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
        f = focal_px(fr.fov, fr.shape[1])
        sight = Sight(z, beat, seen, ecc, sigma, g, v, _SIGMA_MIN / f, edge, alpha=self._alpha)
        sight.source = (round(float(_SIGMA_MIN / f), 6), round(0.5 * fr.fov, 4),
                        round(float(np.degrees(np.arctan(0.5 * fr.shape[0] / f))), 4), round(float(np.degrees(fr.toe)), 4))
        if disp is not None:
            sight._disp = disp
        sight.fuse = fuse
        sight.dev = (out["z"], out["seen"])
        if fine is not None:
            sight.fine = Form(out["fz"], out["fhue"], out["fseen"], fine._geom_t(), out["flum"], out["fcol"])
        return sight

    def _where(self, fr, inp, fine, rings) -> dict:
        """ГДЕ читает взгляд `inp` (Δx, Δy ⊕ сведение, тензор): сетки обоих глаз этого класса — левый развёрнут на −toe, правый
        на +toe, сетка правого повёрнута на угол сведения (ноль биения стоит на горизонте фиксации); каждый глаз крупные клетки
        читают своей локальной картой (`_read_look`); у мелких клеток (`fine`) — их путь формы в пределах `rings` колец: левый
        глаз ⊕ правый за краем левого ⊕ цвет тем же порядком — планом левого, за его краем планом правого (крупные клетки цвета не
        читают: магно ахроматично)."""
        torch, _dev = _torch()
        g, verge = inp[:2], inp[2]
        grid = self._grid_t(fr.shape, fr.fov, g, -fr.toe)
        w = {"grid": grid}
        gr = torch.stack((g[0] - verge, g[1]))
        if fr.right is not None:
            w["rgrid"] = self._grid_t(fr.shape, fr.fov, gr, fr.toe)
        if fine is not None:
            fgrid = fine._grid_t(fr.shape, fr.fov, g, -fr.toe)
            f = {"grid": fgrid, "left": fine._plan(fr.grey, fgrid, 0, None, rings)}
            if fr.right is not None:
                f["rgrid"] = fine._grid_t(fr.shape, fr.fov, gr, fr.toe)
                f["right"] = fine._plan(fr.right, f["rgrid"], 0, ~f["left"][3], rings)
            if fr.opp is not None:
                f["hue"] = fine._plan(fr.opp, fgrid, 1, None, rings)
                if fr.ropp is not None:              # цвет серпа — правого глаза, его же сеткой
                    f["rhue"] = fine._plan(fr.ropp, f["rgrid"], 1, ~f["hue"][3], rings)
            w["fine"] = f
        return w

    def _read_look(self, fr, w, inp, fine) -> dict:
        """ПРОЧЕСТЬ взгляд: оба глаза своей локальной картой (`_map_read`); клетку, которую видит только правый глаз (его край
        поля), берёт он — с тем σ, каким её прочёл он; всё после сбора — `_percept`. Диспаритет наружу — законом пары в тангенсе
        оси головы, tg tx_L − tg tx_R (= B/Z при любом развороте глаз): из найденного сдвига Δ в углах головы у азимута клетки;
        пару тоньше полуточки левого глаза от нуля не отличить. σ кольца — средним того, каким прочтены его клетки; кольцо, не
        видящее кадра, — свой σ сетчатки. → тензоры: строка наружу (перцепт · биение · диспаритет · слияние · видит ли ·
        σ колец) и то, что остаётся там, где его читали (перцепт, видит ли, диспаритет — стоячему полю; путь формы)."""
        torch, _dev = _torch()
        grid, geo = w["grid"], self._geom_t()
        sig = geo.sig
        zl, seen, sl, ind = _map_read(fr.grey, grid, sig, fr.shape)
        zr = pair = ri = take = None
        if "rgrid" in w:
            zr, rseen, sr, ri = _map_read(fr.right, w["rgrid"], sig, fr.shape)
            take = rseen & ~seen                             # край поля, который видит только правый глаз
            pair = seen & rseen
            seen = seen | rseen
            sl = torch.where(take, sr, sl)                   # клетка серпа прочтена правым — и σ у неё правого
        z, beat, disp, fuse = _percept(zl, zr, take, ind.float(), None if ri is None else ri.float(), pair, sl, inp[2])
        if disp is not None:
            ax = inp[0] + geo.ecc[:, None] * geo.ca          # азимут клетки в голове (закон `cell_dirs`)
            disp = torch.where(disp.abs() * grid[5][0] >= 0.5, torch.tan(ax) - torch.tan(ax - disp),
                               torch.full_like(disp, float("nan")))
        n = seen.sum(dim=1)
        sring = torch.tan(torch.where(n > 0, torch.where(seen, sl, torch.zeros_like(sl)).sum(dim=1) / torch.clamp(n, min=1),
                                      sig[:, 0]))
        row = [z] + [t for t in (beat, disp, fuse) if t is not None] + [seen, sring]
        out = {"row": torch.cat([(torch.view_as_real(t) if t.is_complex() else t).reshape(-1).to(torch.float64) for t in row]),
               "z": z, "seen": seen, "disp": disp}
        if fine is not None:
            out.update(fine._read_form(fr, w["fine"]))
        return out

    def _read_form(self, fr, w) -> dict:
        """Путь ФОРМЫ этого класса по его планам: левый глаз ⊕ правый за краем левого — и светлота, и цвет (височный серп
        монокулярен и у зверя: его видит и красит один глаз); пары нет — биение читают крупные клетки."""
        torch, _dev = _torch()
        z, lum = _read(_pyramid(fr.grey)[0], *w["left"])
        seen = w["left"][3]
        n = seen.shape[0]
        ind = w["grid"][4][:n, None].expand_as(seen)
        if "right" in w:
            zr, lr = _read(_pyramid(fr.right)[0], *w["right"])
            take = (~seen) & w["right"][3]
            z = torch.where(take[..., None], zr, z)
            lum = torch.where(take, lr, lum)
            ind = torch.where(take, w["rgrid"][4][:n, None], ind)   # клетка, взятая правым, — с его весом, а не всё кольцо
            seen = seen | take
        z = _decorrelate_t(z) * ind.float()[..., None]
        col = _read_mean(_pyramid(fr.opp)[0], w["hue"][0], w["hue"][1], w["hue"][3]) if "hue" in w else None
        hue = None
        if col is not None:
            cs = w["hue"][3]
            if "rhue" in w:                                   # клетку серпа красит правый глаз — тот, чья у неё и светлота
                col = torch.where(cs, col, _read_mean(_pyramid(fr.ropp)[0], w["rhue"][0], w["rhue"][1], w["rhue"][3]))
                cs = cs | w["rhue"][3]
            n = torch.sqrt((col.abs() ** 2).mean())           # тон — тот же цвет, безразмерный своим населением
            hue = torch.where(n > 1e-9, col / n, col)
            # клетка, которой не видит ни один кадр, цвета не читала (nan, а не ноль: ровно серое прочтение — тоже прочтение)
            col = torch.where(cs, col, torch.full_like(col, complex(float("nan"), float("nan"))))
        return {"fz": z, "fhue": hue, "fseen": seen, "flum": lum, "fcol": col}

    def _look_record(self, key, fr, fine, rings, still: bool) -> SimpleNamespace:
        """Запись взгляда (`look`): закреплённый вход (взгляд ⊕ сведение) и его буфер на устройстве, граф — одним законом
        устройства (`adapters.device`). У прямого взгляда «где» от кадра не зависит — считается раз, до записи, и запись только
        читает; держится не больше восьми записей, старейшая уходит."""
        from adapters.device import capture
        torch, dev = _torch()
        rec = SimpleNamespace(host=torch.zeros(3, dtype=torch.float64, pin_memory=True),
                              inp=torch.zeros(3, dtype=torch.float64, device=dev),
                              # где лежат октавы источников — запись читает эти тензоры по адресу, и держит их сама: из
                              #   общей памяти раскладок (`_META`) они вытесняются
                              hold=[_octaves_t(o) for o in (fr.grey, fr.opp, fr.right, fr.ropp) if o is not None],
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


def gaze_frac(rad, shape, fov_deg: float = CAM[1], yaw: float = 0.0):
    """Угол головы (x, y; рад) → доля кадра камеры, развёрнутой на `yaw` (рад, вправо — плюс), тем же законом, каким глаз кладёт
    направление в пиксель (`Eye._grid_t`), — рисовальщику и приборам, что рисуют кадр (взгляду кадр не нужен). Доля может выйти
    за [0, 1] — направление за краем кадра этого глаза покрывает другой."""
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    X, Y = np.tan(float(rad[0])), np.tan(float(rad[1]))
    z = max(X * np.sin(yaw) + np.cos(yaw), 1e-6)
    return 0.5 + f * (X * np.cos(yaw) - np.sin(yaw)) / z / w, 0.5 - f * Y / z / h


def focal_px(fov_deg: float, width: float) -> float:
    """Фокус в пикселях из поля зрения, градусы (`width = 1` — в долях ширины); один на обе оси. Одно тело этого
    закона на весь дом."""
    return 0.5 * float(width) / max(np.tan(np.radians(float(fov_deg)) * 0.5), 1e-9)


# ── КАРТА ГОЛОВЫ — что этот взгляд говорит о направлениях головы ─────────────────────────────────
def _look_cell(x, y) -> tuple:
    """Крупная клетка сетчатки вокруг её центра, покрывающая направление (x, y), рад от центра: кольцо — по краям колец, спица —
    ближайшая → (плоский номер, внутри ли поля)."""
    eye = default_eye()
    n_r, n_s = eye.rings, eye.spokes
    e = np.hypot(x, y)
    a = np.remainder(np.arctan2(y, x), TWO_PI)
    r = np.searchsorted(np.asarray(eye._ang[1], dtype=float), e, side="right") - 1
    ok = (r >= 0) & (r < n_r)
    sp = np.remainder(np.floor(a / (TWO_PI / n_s) + 0.5).astype(np.int64), n_s)
    return np.clip(r, 0, n_r - 1) * n_s + sp, ok


def head_view(sight, amp, col) -> SimpleNamespace:
    """КАРТА ГОЛОВЫ — что поле говорит о направлениях ГОЛОВЫ: крупные клетки сетки головы (та же сетчатка с фовеей на оси
    головы) берут громкость мод (`amp` — (R, S, O) клеток взгляда: громкость мод стоячего поля) и цвет (`col` — (R, S): цвет
    поверхности поля, увиденный фовеей и перенесённый) у клетки взгляда, что покрывает их направление. Сцену узнают за одну фиксацию по грубой периферии (Larson & Loschky 2009; PPA — в поясе периферии, где
    поля широки), и куда бы ни смотрел глаз, место одно: раскладка места и ожидание места живут на карте головы. У взгляда по
    оси головы карта и взгляд — одно. → (громкость (R, S, O), цвет (R, S), клетка головы у каждой клетки взгляда (R, S; −1 —
    вне поля) — обратный путь)."""
    eye = default_eye()
    ecc, alpha = np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye._alpha, dtype=float)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    hx, hy = cell_dirs(ecc, alpha)                                  # центры клеток головы
    idx, ok = _look_cell(hx - g[0], hy - g[1])                      # клетка взгляда, покрывающая направление
    a = np.asarray(amp)
    amp = np.where(ok[..., None], a.reshape(-1, a.shape[2])[idx], 0.0)
    hue = np.where(ok, np.asarray(col).reshape(-1)[idx], 0.0)
    back, bok = _look_cell(*cell_dirs(ecc, alpha, g))               # клетки взгляда в системе головы
    return SimpleNamespace(amp=amp, hue=hue, back=np.where(bok, back, -1))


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
