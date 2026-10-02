"""Глаз: свет камер → СФЕРА ГЛАЗ (закон источника кладёт кадр каждой камеры в углы головы) → лог-полярная сетчатка от
взгляда → габор в собственном масштабе клетки, контрастом против света её поля → циклопическая клетка двух глаз →
делительная нормировка амплитуд → комплексные моды z (`docs/eye.md` §4). Масштаб — не отдельная ось, а эксцентриситет: клетка дальше от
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

# ── ОБЪЕКТИВ — закон источника: куда направление головы ложится в кадр ─────────────────────────────────────────────
# Камера — объектив ⊕ фокус ⊕ её поворот в голове (Игорь 10-02: «максимум от двух камер, потом в робота»: у робота и в другом
#   симуляторе пара — возможно «рыбьи глаза», возможно на одной поворотной голове): факты камеры живут в ЗАКОНЕ ИСТОЧНИКА, глаз
#   читает любой объявленный (`optics_of`). Объектив — радиус точки кадра от оси при угле θ от оси камеры, в фокусах, ⊕ его
#   производная: дырочный r = tg θ, равноугольный r = θ, равновеликий r = 2·sin θ/2, стереографический r = 2·tg θ/2, Каннала —
#   Брандт r = θ + k₁θ³ + k₂θ⁵ + k₃θ⁷ + k₄θ⁹ (Kannala & Brandt 2006 — «рыбий глаз» OpenCV). Дырочный к краю всё плотнее (точек на
#   стерадиан f²·sec³θ: у 3584 на 120° — 18 → 72 точки/°, сетчатка в полном разрешении читает 2% кадра), равновеликий — одной
#   плотности всюду (f²), и пара «рыбьих глаз» отдаёт поле 160° × 135° при тех же точках.
_RADIAL = {
    "pinhole": (lambda t, k, xp: xp.tan(t), lambda t, k, xp: 1.0 / xp.cos(t) ** 2),
    "equidistant": (lambda t, k, xp: t, lambda t, k, xp: 1.0 + 0.0 * t),
    "equisolid": (lambda t, k, xp: 2.0 * xp.sin(0.5 * t), lambda t, k, xp: xp.cos(0.5 * t)),
    "stereographic": (lambda t, k, xp: 2.0 * xp.tan(0.5 * t), lambda t, k, xp: 1.0 / xp.cos(0.5 * t) ** 2),
    "kannala_brandt": (lambda t, k, xp: t * (1.0 + t * t * (k[0] + t * t * (k[1] + t * t * (k[2] + t * t * k[3])))),
                       lambda t, k, xp: 1.0 + t * t * (3 * k[0] + t * t * (5 * k[1] + t * t * (7 * k[2] + 9 * k[3] * t * t)))),
}
PINHOLE = ("pinhole", 0.0, 0.0, 0.0, 0.0)               # объектив закона без «lens»: все источники и записи до 10-02
AXIS = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)    # камера по оси головы (`mount` без поворота)


def lens_of(law) -> tuple:
    """Объектив из закона источника → (имя, k₁…k₄): «lens» — имя закона (`_RADIAL`), «lens_k» — коэффициенты Каннала — Брандт;
    без «lens» — дырочная камера."""
    if "lens" not in law:
        return PINHOLE
    assert str(law["lens"]) in _RADIAL, law["lens"]
    k = tuple(float(v) for v in law["lens_k"]) if "lens_k" in law else ()
    return (str(law["lens"]),) + (k + (0.0,) * 4)[:4]


def optics_of(law) -> dict:
    """ОПТИКА ИСТОЧНИКА — одно чтение его закона на весь дом (её берут `Eye.frames` и рисовальщик фовеи): поле глаза «fov_deg» —
    сколько охватывает ширина кадра через объектив; разворот глаз наружу «toe», наклон пары «tilt» (вверх — плюс) и её крен «roll»
    (правым краем вниз — плюс), град; объектив (`lens_of`); порядок плоскостей кадра «planes». Чего закон не объявил, того у
    источника нет: глаз тела `CAM`, глаза параллельны и ровны, дырочная камера, плоскости дома (RGB)."""
    return {"fov_deg": float(law["fov_deg"]) if "fov_deg" in law else CAM[1],
            "toe_deg": float(law["toe"]) if "toe" in law else 0.0,
            "tilt_deg": float(law["tilt"]) if "tilt" in law else 0.0,
            "roll_deg": float(law["roll"]) if "roll" in law else 0.0,
            "lens": lens_of(law), "planes": str(law["planes"]) if "planes" in law else "RGB"}


def mount(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> tuple:
    """Поворот камеры в голове (рад) → её оси в осях головы строками (вправо, вверх, вперёд — 9 чисел; у головы x — вправо,
    y — вверх, z — вперёд): связка камер наклонена на `pitch` и накренена на `roll`, камера в ней развёрнута на `yaw` (вправо —
    плюс) — ПОВОРОТЫ, а не сумма углов (сумма углов вращала развёрнутый глаз вокруг его собственной оси, и пара расходилась по
    вертикали — `carla_host`, 10-02): C = R_наклон · R_крен · R_разворот, строки — Cᵀ."""
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    cr, sr = float(np.cos(roll)), float(np.sin(roll))
    c = (np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]]) @ np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]])
         @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]))
    return tuple(float(v) for v in c.T.ravel())


def eye_cams(toe_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> tuple:
    """Камеры пары в голове (`mount`; закон источника, град): левая развёрнута наружу на −toe, правая на +toe, обе — одной
    связкой, наклонённой на `tilt_deg` и накренённой на `roll_deg`."""
    toe, tilt, roll = (float(np.radians(float(v))) for v in (toe_deg, tilt_deg, roll_deg))
    return mount(-toe, tilt, roll), mount(toe, tilt, roll)


def _to_px(cam, lens, f: float, w: int, h: int, tx, ty) -> tuple:
    """Направление головы (tx, ty; рад, тензоры) → точка кадра (x, y) камеры `cam` (`mount`) с объективом `lens` и фокусом `f`
    (точки) ⊕ не изображает ли его камера ⊕ луч в её осях (x′, y′, z′, tg tx, tg ty). Направление (tg tx, tg ty, 1) поворачивается
    в камеру; ДЫРОЧНАЯ кладёт его в свою плоскость (f·x′/z′, f·y′/z′ — у камеры без наклона закон прежний до бита) и не изображает
    за ней (z′ ≤ 0), ИНОЙ объектив — на радиус f·r(θ) по азимуту луча (θ — угол от оси камеры): одна запись f·(x′, y′)/d, где d —
    глубина луча у дырочной и ρ/r(θ) у прочих (у самой оси — z′). Дальше четверти оборота от оси головы направления нет ни у
    какой камеры (закон направлений головы, `cell_dirs`)."""
    torch, _dev = _torch()
    X, Y = torch.tan(tx), torch.tan(ty)
    xc, yc, zc = X * cam[0] + Y * cam[1] + cam[2], X * cam[3] + Y * cam[4] + cam[5], X * cam[6] + Y * cam[7] + cam[8]
    far = (tx.abs() >= 0.5 * np.pi) | (ty.abs() >= 0.5 * np.pi)
    if lens[0] == "pinhole":
        d, far = torch.clamp(zc, min=1e-6), far | (zc <= 0.0)
    else:
        rho = torch.hypot(xc, yc)
        d = torch.where(rho > 0.0, rho / _RADIAL[lens[0]][0](torch.atan2(rho, zc), lens[1:], torch), zc)
    return w * 0.5 + f * xc / d, h * 0.5 - f * yc / d, far, (xc, yc, zc, X, Y)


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
        его сдвигом в углах головы, прочитанным на сфере глаз (`_map_read`). `nan`, если клетка беспарна (или, у взгляда
        глаза, её сдвиг тоньше полуузла сферы — пара его от нуля не отличает). Взгляд глаза читает его там же, где моды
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


def _channels(frame, colour: bool = True, planes: str = "RGB", onto=None) -> tuple:
    """Один проход по кадру → (яркость, оппонентность) — на устройстве (`_torch`): туда уходит сырой свет кадра (uint8, одна
    передача, плоскости как их отдал источник — `planes`, `_light`), кадр ложится на сферу глаз (`onto`, `_onto`), а яркость,
    цвет и октавы делаются там же, где их читают клетки. Цвет строится сразу с половины разрешения: парво несёт тон, а не край.
    Серый кадр отдаёт цвет None."""
    torch, dev = _torch()
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        g = torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
        return (g if onto is None else onto(g)), None
    f = torch.from_numpy(np.require(a, requirements=["C", "W"])).to(dev).to(torch.float32)   # один перевод
    if onto is not None:
        f = onto(f)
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


def _recorded(eyes, sph, planes: str = "RGB") -> "dict | None":
    """РАЗЛОЖЕНИЕ КАДРА ЗАПИСАНО: раскладка источника, повторившаяся, записана графом устройства — каждый следующий кадр есть
    копия сырого света глаз (uint8) в закреплённую память хоста и один повтор записи (передача ⊕ яркость ⊕ цвет ⊕ октавы ⊕
    буферы пирамид — те же действия, что в `_channels` и `_octaves`, числа те же до бита, кадры ложатся на сферу глаз `sph`;
    плоскости едут как их отдал источник, `planes`). `eyes` — [(глаз, кадр или None), левый первым] → {глаз: октавы, "opp": октавы цвета, "any": есть ли цвет (на устройстве)} — или None, когда записи не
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
    key = (planes, sph.key) + tuple(None if x is None else x.shape for _k, x in eyes)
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
            grey, opp = _light(_onto(sph, 0, rec["pins"]["left"].to(dev, non_blocking=True).to(torch.float32)), planes)
            opp = opp()
            out = {"left": _octaves(grey), "opp": _octaves(opp), "any": (opp.abs() > 1e-6).any()}
            for k in rec["pins"]:
                if k != "left":
                    g_k, o_k = _light(_onto(sph, 1, rec["pins"][k].to(dev, non_blocking=True).to(torch.float32)), planes)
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


def _adapted(z, lum):
    """СВЕТ АДАПТИРОВАН — ответ клетки есть контраст, а не свет (Вебер, ΔL/L): моды клетки делятся на светлоту её же поля
    (гауссианы той же окрестности, что читает её габор, — последний столбец ядра) ⊕ светлоту населения клеток этого глаза
    (полунасыщение Наки — Раштона: тёмная клетка — тень, шина, капот — не отвечает огромным контрастом), у каждого глаза порознь,
    до того как глаза сложены. Сетчатка приспосабливается к местному свету (Shapley & Enroth-Cugell 1984; Rieke & Rudd 2009):
    свет, потерянный к краю кадра, и тёмный глаз — не тише светлого. Поле без света — ноль."""
    torch, _dev = _torch()
    lit = (lum > 0.0).to(lum.dtype)
    pop = (lum * lit).sum() / torch.clamp(lit.sum(), min=1.0)
    return torch.where(lum[..., None] > 0.0, z / torch.clamp(lum + pop, min=1e-12)[..., None], torch.zeros_like(z))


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


def _weights(zl, zr, sl, sr, cl, cr) -> tuple:
    """МЕЖГЛАЗНЫЙ КОНТРОЛЬ УСИЛЕНИЯ (Ding & Sperling 2006): вес глаза у клетки — какую долю её поля он покрывает (`cl`, `cr` —
    маска глаза, собранная гауссианой клетки: у края кадра вес уходит плавно) × его контрастная энергия ⊕ уровень населения (у
    ровного — неба — решает покрытие). Глаза равны: главного нет, серп — клетка, которую покрывает один. → (вес левого, вес
    правого), в сумме 1 там, где видит хоть один."""
    torch, _dev = _torch()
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
    torch, _dev = _torch()
    if zr is None:
        return _decorrelate_t(zl) * ind[..., None], None, None, None
    wl, wr = _weights(zl, zr, sl, sr, cl, cr)
    z = _decorrelate_t(_cyc_modes(zl, zr, wl, wr)) * (wl * ind + wr * ri)[..., None]
    zln, zrn = _decorrelate_t(zl) * ind[..., None], _decorrelate_t(zr) * ri[..., None]
    beat = torch.where((sl & sr)[..., None], zln * torch.conj(zrn), torch.full_like(zln, float("nan")))
    disp, fuse = _disparity_t(beat, sg, shift)
    return z, beat, disp, fuse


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
    # узел j октавы o пирамиды средних 2×2 стоит на 2^o·j + (2^o − 1)/2 узла сферы
    px, py = (cx - 0.5 * (sc[:, None] - 1.0)) / sc[:, None], (cy - 0.5 * (sc[:, None] - 1.0)) / sc[:, None]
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
    # моды — контрастом поля клетки (`_adapted`), среднее — светом
    z = _adapted(torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]) * ramp, out[..., 2 * ORIENTS]) * seen[..., None]
    return z, out[..., 2 * ORIENTS] * seen


def _read_mean(buf, idx, ker, seen):
    """Цвет клетки по плану — её среднее гауссианой по пирамиде оппонентности (Re и Im порознь), в единицах самой камеры (уровни
    серого: Re = R − G, Im = ½(R + G) − B)."""
    torch, _dev = _torch()
    g = ker[..., 2 * ORIENTS:]                                             # гауссиана среднего, (кольца, окрестность, 1)
    return torch.complex(torch.bmm(buf[:, 0][idx], g)[..., 0], torch.bmm(buf[:, 1][idx], g)[..., 0]) * seen


_MAP_SIGMA = 2.0 * _SIGMA_MIN    # σ ядра клетки в отсчётах её карты: октава ставит отсчёт ядра в ½…1 отсчёта кадра
_KER = None                      # (ядро σ = _MAP_SIGMA, смещения его окрестности) — на устройстве, раз на процесс (как `_DISP_T`)


def _map_read(octs, cx, cy, sig, sp) -> tuple:
    """КРУПНАЯ КЛЕТКА ЧИТАЕТ СФЕРУ БИЛИНЕЙНО (путь движения — крупные клетки, они же пара): ядро клетки живёт в углах головы —
    изотропное, её собственного углового размера `sig`; на сфере углы ровные (узлов на радиан — 1/шаг сферы `sp`), и отсчёты
    ядра читаются билинейно из октавы клетки — фаза несущей до доли узла (ход мира читается фазой). Ядро одно на все клетки
    (σ = `_MAP_SIGMA` его отсчётов): октава ставит отсчёт ядра в ½…1 узла. Клетка мельче узла читает его размытый свет,
    крупнее верхней октавы — её предел. Бинокулярные клетки сравнивают глаза точка в точку в угле зрения (Barlow, Blakemore &
    Pettigrew 1967; Cumming & DeAngelis 2001). → (моды — контрастом поля клетки, `_adapted`; σ клетки в углах головы — каким её
    прочли; вес независимости; свет клетки — среднее её гауссианы)."""
    global _KER
    torch, dev = _torch()
    if _KER is None:
        ker, rm, _k = _ring_kernels([_MAP_SIGMA])
        _KER = (ker[0], torch.arange(-rm, rm + 1, device=dev, dtype=torch.float32))
    ker, d = _KER
    h, w = sp.h, sp.w
    s = 1.0 / sp.step                                            # узлов сферы на радиан
    off, hw = _octaves_t(octs)
    top = _MAP_SIGMA * 2.0 ** (off.numel() - 1)
    nat = (sig * s).expand_as(cx)
    sn = torch.clamp(nat, _SIGMA_MIN, top)
    o = torch.clamp(torch.floor(torch.log2(sn / _SIGMA_MIN)), 0.0, float(off.numel() - 1)).long()
    sc = torch.pow(2.0, o.double())
    k = (sn / (_MAP_SIGMA * sc)).float()[..., None]              # узлов октавы на отсчёт ядра
    n = d.numel()
    dy, dx = d.repeat_interleave(n), d.repeat(n)                # окрестность ядра: строки — y, в строке — x (`_ring_kernels`)
    hh, ww = hw[o, 0].float()[..., None], hw[o, 1].float()[..., None]
    half = 0.5 * (sc - 1.0)                                     # узел октавы стоит на 2^o·j + (2^o − 1)/2 узла сферы
    X = torch.minimum(torch.clamp(((cx - half) / sc).float()[..., None] + k * dx, min=0.0), ww - 1.001)
    Y = torch.minimum(torch.clamp(((cy - half) / sc).float()[..., None] + k * dy, min=0.0), hh - 1.001)
    x0, y0 = torch.floor(X), torch.floor(Y)
    fx, fy = X - x0, Y - y0
    wi = hw[o, 1].long()[..., None]
    base = off[o].long()[..., None] + y0.long() * wi + x0.long()
    buf = _pyramid(octs)[0]
    a, b, c_, d_ = buf[base], buf[base + 1], buf[base + wi], buf[base + wi + 1]
    v = (a + (b - a) * fx) * (1.0 - fy) + (c_ + (d_ - c_) * fx) * fy
    out = v @ ker
    seen = (cx >= 0.0) & (cx < w) & (cy >= 0.0) & (cy < h)
    mean = out[..., 2 * ORIENTS] * seen
    # моды — контрастом поля клетки (`_adapted`: последний столбец ядра — его гауссиана, свет той же окрестности)
    z = _adapted(torch.complex(out[..., :ORIENTS], out[..., ORIENTS:2 * ORIENTS]), out[..., 2 * ORIENTS]) * seen[..., None]
    cap = 0.5 * min(h, w)
    indep = torch.clamp(nat / _SIGMA_MIN, max=1.0) * torch.clamp(cap / torch.clamp(nat, min=1e-9), max=1.0)
    return z, sn / s, indep, mean


_META: dict = {}                 # id(пирамиды) → (пирамида, где лежат её октавы на устройстве) — `_octaves_t`
_LOOKS: dict = {}                # (класс клеток, мелкие клетки, источники взгляда, прямой ли, оптика источника) → записанный взгляд (`Eye.look`)


_SPHERES: dict = {}              # (оптика источника, кадр камеры) → сфера глаз (`_sphere`) — на устройстве, раз на источник


def _sphere(optics, shape) -> SimpleNamespace:
    """СФЕРА ГЛАЗ — куда закон источника кладёт кадр каждой камеры: плоскость самой сетчатки, углы головы (tx, ty) ровным шагом
    (Игорь 10-02: «глаза синхронно, поле одно на основе двух глаз, без склейки»; камера становится глазом — у человека
    сетчатка есть сфера, её координаты — углы, а не точки). Объектив, фокус и поворот камеры в голове живут только здесь
    (`_to_px`), раз на источник: дальше у глаза камер нет, оба глаза — одинаковые картинки в одних координатах, и клетка читает
    их своим угловым размером — ровным у каждой клетки, куда бы глаз ни смотрел. Шаг — 1/f, плотность камеры у её оси (у
    дырочной к краю точек на угол больше — их свет собирается своей октавой, `_onto`); охват — где видит хоть одна камера. →
    (x0, y1 — угол левого верхнего узла, рад; шаг; h, w — узлов; на глаз: точка кадра у узла `X` · `Y`, видит ли глаз узел
    `mask`, та же маска пирамидой `cover` — покрытие поля клетки, сколько точек кадра ложится на узел — октава `lod` и их
    наибольшая `top`; `key`)."""
    torch, dev = _torch()
    key = (float(optics["fov_deg"]), float(optics["toe_deg"]), float(optics["tilt_deg"]), float(optics["roll_deg"]),
           tuple(optics["lens"]), int(shape[0]), int(shape[1]))
    hit = _SPHERES.get(key)
    if hit is not None:
        return hit
    h, w = int(shape[0]), int(shape[1])
    lens = tuple(optics["lens"])
    f = focal(lens, optics["fov_deg"], w)
    cams = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])
    step = 1.0 / f
    lim = 0.5 * np.pi - step                                   # охват — сканом направлений головы до четверти оборота
    g = torch.linspace(-lim, lim, 721, dtype=torch.float64, device=dev)
    ty, tx = torch.meshgrid(g, g, indexing="ij")
    lo, hi = [], []
    for cam in cams:
        x, y, far, _r = _to_px(cam, lens, f, w, h, tx, ty)
        ok = (~far) & (x >= 0.0) & (x <= w - 1.0) & (y >= 0.0) & (y <= h - 1.0)
        lo.append(torch.stack((tx[ok].min(), ty[ok].min())))
        hi.append(torch.stack((tx[ok].max(), ty[ok].max())))
    lo, hi = torch.stack(lo).min(dim=0).values, torch.stack(hi).max(dim=0).values
    pad = float(g[1] - g[0])                                  # шаг скана — охват не уже настоящего
    x0, y1 = float(lo[0]) - pad, float(hi[1]) + pad
    nx = int(np.ceil((float(hi[0]) + pad - x0) / step)) + 1
    ny = int(np.ceil((y1 - float(lo[1]) + pad) / step)) + 1
    TY, TX = torch.meshgrid(y1 - step * torch.arange(ny, dtype=torch.float64, device=dev),
                            x0 + step * torch.arange(nx, dtype=torch.float64, device=dev), indexing="ij")
    xs, ys, masks, covers, lods, tops = [], [], [], [], [], []
    for cam in cams:
        X, Y, far, _r = _to_px(cam, lens, f, w, h, TX, TY)
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        Y = torch.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
        m = (~far) & (X >= 0.0) & (X <= w - 1.0) & (Y >= 0.0) & (Y <= h - 1.0)
        masks.append(m)
        # сколько точек кадра ложится на узел — √|det| якобиана кадр/узел; где камера плотнее сферы, узел берёт свет своей
        #   октавы кадра (у дырочной у края кадра до 4×: без этого мелкая фактура ложилась на сферу ложным крупным узором)
        (xi, xj), (yi, yj) = torch.gradient(X), torch.gradient(Y)
        lod = torch.log2(torch.clamp(torch.sqrt(torch.abs(xj * yi - xi * yj)), min=1.0))
        top = int(np.ceil(float(lod[m].max()))) if bool(m.any()) else 0
        lods.append(torch.clamp(lod, max=float(top)).float())
        tops.append(top)
        xs.append(X.clamp(0.0, w - 1.0).float())
        ys.append(Y.clamp(0.0, h - 1.0).float())
        cov = _octaves(m.float())                             # покрытие — постоянно, буферы живут со сферой
        _KEPT[id(cov)] = (cov,) + _flat(cov)
        covers.append(cov)
    sp = SimpleNamespace(x0=x0, y1=y1, step=step, h=ny, w=nx, X=xs, Y=ys, lod=lods, top=tops, mask=masks, cover=covers, key=key)
    _SPHERES[key] = sp
    return sp


def _onto(sp, k: int, f):
    """Кадр глаза `k` на устройстве (h, w[, плоскости], float) → на сферу глаз (узлы h, w[, плоскости]): билинейно из октав
    кадра (средние 2×2), каждый узел — своей октавой, плавно между двумя соседними (`lod`: сколько точек кадра ложится на узел;
    рецептор собирает свет своей апертурой, и у края кадра, где камера плотнее, фактура не наслаивается ложным узором); за
    краем кадра — его край (клетка у края кадра читает продолженный край, как читала его в кадре)."""
    torch, _dev = _torch()
    lev = (f[..., None] if f.dim() == 2 else f).permute(2, 0, 1)[None]
    out = None
    for o in range(sp.top[k] + 1):
        if o:
            lev = torch.nn.functional.avg_pool2d(lev, 2)
        sc = float(2 ** o)
        hh, ww = lev.shape[-2], lev.shape[-1]
        g = torch.stack((((sp.X[k] - 0.5 * (sc - 1.0)) / sc).clamp(0.0, ww - 1.0) / max(ww - 1.0, 1.0) * 2.0 - 1.0,
                         ((sp.Y[k] - 0.5 * (sc - 1.0)) / sc).clamp(0.0, hh - 1.0) / max(hh - 1.0, 1.0) * 2.0 - 1.0), dim=-1)
        s = torch.nn.functional.grid_sample(lev, g[None], mode="bilinear", padding_mode="border", align_corners=True)
        part = s * torch.clamp(1.0 - torch.abs(sp.lod[k] - o), min=0.0)
        out = part if out is None else out + part
    out = out[0].permute(1, 2, 0)
    return out[..., 0] if f.dim() == 2 else out


class Frames:
    """Кадры пары, положенные на сферу глаз (`_sphere`) и разложенные по разу пирамидами октав: яркость и цвет (с половины)
    каждого глаза. `optics` — оптика источника числами (поле · разворот · наклон · крен, град ⊕ объектив) — ключ свидетелей и
    записанных взглядов; `cam_shape` — кадр камеры (острота источника)."""

    __slots__ = ("grey", "opp", "right", "ropp", "fov", "lens", "optics", "sphere", "cam_shape")

    def __init__(self, grey, opp, right, optics, sphere, cam_shape, ropp=None):
        self.grey, self.opp, self.right, self.fov = grey, opp, right, float(optics["fov_deg"])
        self.sphere, self.cam_shape = sphere, cam_shape
        self.ropp = ropp
        self.lens = tuple(optics["lens"])
        self.optics = (self.fov,) + tuple(round(float(optics[k]), 4) for k in ("toe_deg", "tilt_deg", "roll_deg")) + self.lens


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

    def _grid_t(self, sphere, gaze, k: int = 0) -> tuple:
        """Сетка на устройстве при взгляде `gaze` (рад в системе головы, тензор (2,)) на сфере глаз (`_sphere`): направление
        клетки — узел сферы; масштаб кольца — его угловой σ в узлах, один на кольцо и точный у каждой клетки (шаг сферы всюду
        один), октава кольца от взгляда не зависит; видит ли клетку глаз `k` — маска сферы у её центра. Вес независимости:
        кольцо тоньше узла повторяет тот же отсчёт, шире кадра — его среднее. → (cx, cy, σ, октава, вес независимости, видит
        ли)."""
        torch, _dev = _torch()
        c = self._geom_t()
        sp = sphere
        ax, ay = gaze[0] + c.ecc[:, None] * c.ca, gaze[1] + c.ecc[:, None] * c.sa
        cx, cy = (ax - sp.x0) / sp.step, (sp.y1 - ay) / sp.step
        nat = c.sig[:, 0] / sp.step
        cap = 0.5 * min(sp.h, sp.w)
        sigma = torch.clamp(nat, _SIGMA_MIN, cap)
        oct_i = torch.clamp(torch.floor(torch.log2(sigma / _SIGMA_MIN)), 0.0, float(_OCTAVES - 1)).long()
        indep = torch.clamp(nat / _SIGMA_MIN, max=1.0) * torch.clamp(cap / torch.clamp(nat, min=1e-9), max=1.0)
        ix, iy = torch.round(cx).long(), torch.round(cy).long()
        inside = (ix >= 0) & (ix < sp.w) & (iy >= 0) & (iy < sp.h)
        seen = inside & sp.mask[k][iy.clamp(0, sp.h - 1), ix.clamp(0, sp.w - 1)]
        return cx, cy, sigma, oct_i, indep, seen

    def _grid(self, sphere, gaze, k: int = 0) -> tuple:
        """Сетка на хосте — приборам, рисующим клетки (`_grid_t`), в узлах сферы глаз → (cx, cy, σ, октава, ecc, indep, видит
        ли, edge)."""
        torch, dev = _torch()
        cx, cy, sigma, oct_i, indep, seen = self._grid_t(sphere, torch.as_tensor(np.asarray(gaze, dtype=float), device=dev), k)
        return (cx.cpu().numpy(), cy.cpu().numpy(), sigma.cpu().numpy(), oct_i.cpu().numpy(), self._ang[0],
                indep.cpu().numpy(), seen.cpu().numpy(), self._ang[1])

    def ecc_of(self) -> np.ndarray:
        """Эксцентриситеты колец, рад — они у тела и от источника не зависят."""
        return self._ang[0]

    # ── габор клетки: все клетки разом — одно извлечение окрестностей и один матмул ─────────────
    def _plan(self, octs, grid, base: int = 0, only=None, rings: "int | None" = None) -> tuple:
        """ГДЕ клетки этого класса читают один источник — план на устройстве: из сетки (`_grid_t`) номера отсчётов
        окрестностей всех клеток (`_plan_t` · `_addresses`), их ядра (строки таблицы), перенос несущей к истинному центру,
        видит ли клетка кадр → (адреса, ядра, перенос, видит ли) — то, что читают `_read` и `_read_mean`. `only` — читать лишь
        эти клетки (те, кого глаз видит на сфере); `rings` — только эти первые кольца."""
        cx, cy, sigma, oct_i = grid[:4]
        if rings is not None:
            cx, cy, sigma, oct_i = cx[:rings], cy[:rings], sigma[:rings], oct_i[:rings]
        cell, ring, _inside, tidx = _plan_t(_octaves_t(octs), cx, cy, sigma, oct_i, base, only)
        ker_t, rm = _table()
        idx, ramp, seen = _addresses(cell, ring, rm)
        return idx, ker_t[tidx], ramp, seen

    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = CAM[1], toe_deg: float = 0.0, planes: str = "RGB",
               lens=PINHOLE, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> "Frames":
        """Кадры пары раскладываются по разу, взгляды ходят по ним даром: пирамида от взгляда не зависит, от него
        зависит только сетка. Раскладка источника, повторившаяся (поток), записана (`_recorded`): разложение живёт в буферах
        записи до следующего кадра той же раскладки — взгляды по кадру снимаются, пока он текущий. `fov_deg` · `toe_deg` ·
        `tilt_deg` · `roll_deg` · `lens` — оптика источника (`optics_of`: поле глаза через объектив, разворот глаз наружу, наклон
        и крен пары, град; объектив; без закона — ровная дырочная пара): ею кадры ложатся на сферу глаз (`_sphere`); `planes` —
        порядок плоскостей источника (`_light`)."""
        eyes = [("left", np.asarray(left)), ("right", None if right is None else np.asarray(right))]
        opt = {"fov_deg": float(fov_deg), "toe_deg": float(toe_deg), "tilt_deg": float(tilt_deg), "roll_deg": float(roll_deg),
               "lens": tuple(lens)}
        cam_shape = tuple(eyes[0][1].shape[:2])
        sph = _sphere(opt, cam_shape)
        rec = _recorded(eyes, sph, planes)
        if rec is not None:                                   # раскладка источника записана — один повтор на кадр
            return Frames(rec["left"], rec["opp"] if bool(rec["any"]) else None, rec["right"] if "right" in rec else None,
                          opt, sph, cam_shape, ropp=rec["ropp"] if "ropp" in rec and bool(rec["any"]) else None)
        g, opp = _channels(eyes[0][1], planes=planes, onto=lambda a: _onto(sph, 0, a))
        rg, ro = (None, None) if right is None else _channels(eyes[1][1], planes=planes, onto=lambda a: _onto(sph, 1, a))
        return Frames(_octaves(g), None if opp is None else _octaves(opp), None if rg is None else _octaves(rg),
                      opt, sph, cam_shape, ropp=None if ro is None or opp is None else _octaves(ro))

    def look(self, left, right=None, fov_deg: float = CAM[1], gaze=(0.0, 0.0), verge: float = 0.0,
             fine: "Eye | None" = None, reach: "float | None" = None) -> Sight:
        """Кадр (⊕ правый) → моды этого класса клеток у взгляда `gaze` (рад в системе головы) при сведении `verge` (рад);
        `fine` — мелкие клетки той же сетчатки, читаемые тем же взглядом (их путь формы — `Sight.fine`), в пределах `reach`
        (рад) от взгляда, если он дан. Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром
        (`frames`, он несёт и оптику источника) — тогда взгляд по нему бесплатен; сырые кадры читаются ровной дырочной парой.
        ВЗГЛЯД — ОДНО ЧТЕНИЕ КАДРА НА УСТРОЙСТВЕ в две ступени: ГДЕ читать (`_where`: сетки обоих глаз и планы) и ПРОЧЕСТЬ
        (`_read_look`: оба глаза на сфере, циклопическая клетка, диспаритет). У записанной раскладки кадра (`_recorded`) это одна запись
        на класс, источники, цвет и оптику источника: у прямого взгляда «где» от кадра не зависит и считается раз — запись только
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
            # оптику источника (поле, поворот глаз, объектив) граф держит постоянными сетки — она в ключе записи
            key = (id(self), None if fine is None else (id(fine), rings), tuple(id(k[1]) for k in kept), still, fr.optics)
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
        f = focal(fr.lens, fr.fov, fr.cam_shape[1])
        sight = Sight(z, beat, seen, ecc, sigma, g, v, _SIGMA_MIN / f, edge, alpha=self._alpha)
        # геометрия источника — острота ⊕ полукадр по осям (по высоте — тем же фокусом в плоскости) ⊕ поворот глаз ⊕ объектив
        #   ⊕ сфера глаз (прожитое глазом на кадре камеры, до сферы, не годится)
        sight.source = (round(float(_SIGMA_MIN / f), 6), round(0.5 * fr.fov, 4),
                        round(float(np.degrees(np.arctan(0.5 * fr.cam_shape[0] / f))), 4)) + fr.optics[1:] + ("sphere",)
        if disp is not None:
            sight._disp = disp
        sight.fuse = fuse
        sight.dev = (out["z"], out["seen"])
        if fine is not None:
            sight.fine = Form(out["fz"], out["fhue"], out["fseen"], fine._geom_t(), out["flum"], out["fcol"])
        return sight

    def _where(self, fr, inp, fine, rings) -> dict:
        """ГДЕ читает взгляд `inp` (Δx, Δy ⊕ сведение, тензор): сетки ОБОИХ ГЛАЗ на сфере глаз — взгляд один, сведение поровну
        (закон Геринга: левый глаз на +½ сведения, правый на −½; ноль биения стоит на горизонте фиксации), — и планы мелких
        клеток (`fine`, путь формы в пределах `rings` колец) каждого глаза: светлота и цвет (крупные клетки цвета не читают:
        магно ахроматично)."""
        torch, _dev = _torch()
        g, verge = inp[:2], inp[2]
        sp = fr.sphere
        gl, gr = torch.stack((g[0] + 0.5 * verge, g[1])), torch.stack((g[0] - 0.5 * verge, g[1]))
        w = {"grid": self._grid_t(sp, gl, 0)}
        if fr.right is not None:
            w["rgrid"] = self._grid_t(sp, gr, 1)
        if fine is not None:
            def only(gd):
                return gd[5] if rings is None else gd[5][:rings]
            fgrid = fine._grid_t(sp, gl, 0)
            f = {"grid": fgrid, "left": fine._plan(fr.grey, fgrid, 0, only(fgrid), rings)}
            if fr.right is not None:
                f["rgrid"] = fine._grid_t(sp, gr, 1)
                f["right"] = fine._plan(fr.right, f["rgrid"], 0, only(f["rgrid"]), rings)
            if fr.opp is not None:
                f["hue"] = fine._plan(fr.opp, fgrid, 1, only(fgrid), rings)
                if fr.ropp is not None:
                    f["rhue"] = fine._plan(fr.ropp, f["rgrid"], 1, only(f["rgrid"]), rings)
            w["fine"] = f
        return w

    def _read_look(self, fr, w, inp, fine) -> dict:
        """ПРОЧЕСТЬ взгляд: крупные клетки каждого глаза — билинейно картой сферы (`_map_read`), их покрытие — тем же чтением
        маски глаза; всё после сбора — циклопическая клетка (`_percept`). Диспаритет наружу — законом пары в тангенсе оси
        головы, tg tx_L − tg tx_R (= B/Z при любом развороте глаз): из найденного сдвига Δ в углах головы у азимута клетки левого
        глаза; пару тоньше полуузла от нуля не отличить. σ кольца — каким прочтены его клетки; кольцо, не видящее кадра, — свой
        σ сетчатки. → тензоры: строка наружу (перцепт · биение · диспаритет · слияние · видит ли · σ колец) и то, что остаётся
        там, где его читали (перцепт, видит ли, диспаритет — стоячему полю; путь формы)."""
        torch, _dev = _torch()
        grid, geo = w["grid"], self._geom_t()
        sp = fr.sphere

        def big(octs, gd):
            z, sg, ind, mean = _map_read(octs, gd[0], gd[1], geo.sig, sp)
            return z * gd[5][..., None], sg, ind.float(), mean
        zl, sl, ind, _m = big(fr.grey, grid)
        lseen = grid[5]
        zr = rseen = ri = cl = cr = None
        seen = lseen
        if "rgrid" in w:
            zr, _sr, ri, _m = big(fr.right, w["rgrid"])
            rseen = w["rgrid"][5]
            cl, cr = big(fr.sphere.cover[0], grid)[3], big(fr.sphere.cover[1], w["rgrid"])[3]
            seen = lseen | rseen
        z, beat, disp, fuse = _percept(zl, zr, lseen, rseen, cl, cr, ind, ri, sl, inp[2])
        if disp is not None:
            ax = inp[0] + 0.5 * inp[2] + geo.ecc[:, None] * geo.ca          # азимут клетки левого глаза в голове
            disp = torch.where(disp.abs() / sp.step >= 0.5, torch.tan(ax) - torch.tan(ax - disp),
                               torch.full_like(disp, float("nan")))
        n = seen.sum(dim=1)
        sring = torch.tan(torch.where(n > 0, torch.where(seen, sl, torch.zeros_like(sl)).sum(dim=1) / torch.clamp(n, min=1),
                                      geo.sig[:, 0]))
        row = [z] + [t for t in (beat, disp, fuse) if t is not None] + [seen, sring]
        out = {"row": torch.cat([(torch.view_as_real(t) if t.is_complex() else t).reshape(-1).to(torch.float64) for t in row]),
               "z": z, "seen": seen, "disp": disp}
        if fine is not None:
            out.update(fine._read_form(fr, w["fine"]))
        return out

    def _read_form(self, fr, w) -> dict:
        """Путь ФОРМЫ этого класса по его планам: оба глаза, сложенные той же циклопической клеткой (`_weights`): моды — контраст,
        светлота и цвет — свет поверхности весами глаз; височный серп — клетка, которую покрывает один глаз. Пары нет — биение
        читают крупные клетки."""
        torch, _dev = _torch()
        sp = fr.sphere
        z, lum = _read(_pyramid(fr.grey)[0], *w["left"])
        seen = w["left"][3]
        n = seen.shape[0]
        ind = w["grid"][4][:n, None].expand_as(seen).float()
        wl = wr = None
        if "right" in w:
            zr, lr = _read(_pyramid(fr.right)[0], *w["right"])
            rseen = w["right"][3]
            ri = w["rgrid"][4][:n, None].expand_as(rseen).float()
            cl = _read(_pyramid(sp.cover[0])[0], *w["left"])[1]
            cr = _read(_pyramid(sp.cover[1])[0], *w["right"])[1]
            wl, wr = _weights(z, zr, seen, rseen, cl, cr)
            z = _cyc_modes(z, zr, wl, wr)
            lum = wl * lum + wr * lr
            ind = wl * ind + wr * ri
            seen = seen | rseen
        z = _decorrelate_t(z) * ind[..., None]
        col = _read_mean(_pyramid(fr.opp)[0], w["hue"][0], w["hue"][1], w["hue"][3]) if "hue" in w else None
        hue = None
        if col is not None:
            cs = w["hue"][3]
            if "rhue" in w:
                rc = _read_mean(_pyramid(fr.ropp)[0], w["rhue"][0], w["rhue"][1], w["rhue"][3])
                col = wl * col + wr * rc
                cs = cs | w["rhue"][3]
            nn = torch.sqrt((col.abs() ** 2).mean())           # тон — тот же цвет, безразмерный своим населением
            hue = torch.where(nn > 1e-9, col / nn, col)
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
                              hold=[_octaves_t(o) for o in (fr.grey, fr.opp, fr.right, fr.ropp) + tuple(fr.sphere.cover)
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


def gaze_frac(rad, shape, fov_deg: float = CAM[1], cam=AXIS, lens=PINHOLE):
    """Угол головы (x, y; рад — числа или массивы) → доля кадра камеры `cam` (`mount`) с объективом `lens` ТЕМ ЖЕ законом, каким
    глаз кладёт направление в пиксель (`_to_px`), — рисовальщику и приборам, что рисуют кадр (взгляду кадр не нужен). Доля может
    выйти за [0, 1] — направление за краем кадра этого глаза покрывает другой."""
    torch, _dev = _torch()
    h, w = int(shape[0]), int(shape[1])
    tx, ty = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (rad[0], rad[1]))
    x, y, _far, _ray = _to_px(cam, lens, focal(lens, fov_deg, w), w, h, tx, ty)
    u, v = x.numpy() / w, y.numpy() / h
    return (float(u), float(v)) if u.ndim == 0 else (u, v)


def focal(lens, fov_deg: float, width: float) -> float:
    """Фокус в точках у объектива `lens`, чей кадр шириной `width` охватывает `fov_deg` (град): f·r(поле/2) = полуширина; один на
    обе оси. Одно тело этого закона на весь дом."""
    return 0.5 * float(width) / max(float(_RADIAL[lens[0]][0](np.radians(float(fov_deg)) * 0.5, lens[1:], np)), 1e-9)


def focal_px(fov_deg: float, width: float) -> float:
    """Фокус дырочной камеры в пикселях из поля зрения, градусы (`width = 1` — в долях ширины) — приборам, что рисуют кадр
    дырочной камеры (`focal`)."""
    return focal(PINHOLE, fov_deg, width)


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
