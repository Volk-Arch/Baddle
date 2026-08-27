"""ГЛАЗ — один проход от света до фазового алфавита субстрата.

Здесь нет ни одного вердикта, ни одной карты дальности, ни одного детектора вещи. Есть ЧЕТЫРЕ
преобразования, записанные подряд, и то, что из них выходит, кладётся в те же поля, где живёт мысль:

    свет → [СЕТЧАТКА: лог-полярная сетка ОТ ВЗГЛЯДА, шаг клетки растёт как e^u]
         → [ГАБОР в собственном масштабе клетки: z = A·e^{iφ}, среднего у ядра нет]
         → [ДЕЛИТЕЛЬНАЯ НОРМИРОВКА по АМПЛИТУДАМ — к фазе делить нечего (закон дентата)]
         → [ξ: фаза как алфавит belief]

⭐ ЗАЧЕМ ЗАНОВО, а не правка. Прежний вход в кору (`phase_visual.encode`) брал СРЕДНЕЕ ПО ВСЕМУ
КАДРУ на каждую пару (ориентация, октава) — 24 числа, в которых нет «где»: два разных мира с
одинаковой статистикой краёв давали один код. Здесь те же 24 канала слота несут ЭКСЦЕНТРИСИТЕТ
вместо октавы — что в фовее, что вокруг, что на краю. Это ровно та ось, которую двигает
СОБСТВЕННЫЙ АКТ глаза, поэтому зрительный и моторный слоты впервые говорят об одном.

⭐ МАСШТАБ — НЕ ОСЬ, А ЭКСЦЕНТРИСИТЕТ. Отдельного банка октав нет: клетка дальше от фовеи БОЛЬШЕ,
и её габор длиннее ровно во столько же. Разрешение падает как e^{−u} — это и есть биология, и это
же даёт лог-полярной сетке инвариантность к масштабу (объект вырос ⇒ узор сдвинулся по кольцам).

⭐ ГЛУБИНА НЕ СЧИТАЕТСЯ, ОНА ЕСТЬ БИЕНИЕ. `beat = z_L · conj(z_R)`: аргумент — фазовый диспаритет
относительно точки сведения, модуль — согласие двух глаз. Однозначность биения ±λ/2, а λ у клетки
её собственная ⇒ периферия отвечает грубо и без обмана, фовея тонко — крупное-к-мелкому выходит из
геометрии сетки, а не из отдельного алгоритма.

⊙ ТРИ АКТА ГЛАЗА суть степени свободы, а не ручки: `gaze` (куда смотрю — ДВЕ оси) и `verge` (на
какой дальности свожу). Каждый уходит в моторный слот, потому что зрение обязано отличать «карта
поехала, потому что Я повернулся» от «мир изменился», и отличить это можно только СВОЕЙ командой.
⊗ Четвёртым стоя́л `zoom`, и он снят: сужение охвата пере-размечает кольца, то есть делает глаз
ДРУГИМ, а не сузившимся — см. `_grid`.

⭐ И ФОВЕАЦИЯ ЗДЕСЬ — ВЗГЛЯД, А НЕ ВЫРЕЗКА. Кроп существовал потому, что прежняя сетчатка была
РАВНОМЕРНОЙ и другого способа дать вещи разрешение не было. Мерено на буквах, выученных по
центрированным карточкам: смещение до ±3% кадра — кроп 72.7% против взгляда 93.9%; ±20% — 72.7
против 90.9; ±40% — 27.3 против 75.8. Кроп меняет УГЛОВОЙ РАЗМЕР вещи (окно постоянное, вещь
разная), а взгляд его сохраняет — то самое, за что лог-полярность и берут.

Потребители названы до того, как орган объявлен готовым:
    `key`      → belief_core.plant_node / recognize      — узнавание вещи (фаза, не вектор)
    `slot`     → CORTICAL_VISUAL_SLOTS                    — связывание момента
    `act`      → CORTICAL_MOTOR_SLOTS                     — собственный акт в поле
    `salience` → саккадное поле                           — куда смотреть дальше
    `beat`     → where-поле                               — дальность как биение
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi

RINGS = 16           # колец эксцентриситета от фовеи до края поля
SPOKES = 16          # меридианов (22.5°)
ORIENTS = 8          # ориентаций габора (22.5°)
KEY_DIM = RINGS * SPOKES * ORIENTS          # 2048 — ключ узнавания есть ВСЯ сетчатка (мерено)
BANDS = 3            # фовея · окрестность · периферия
SLOT_DIM = BANDS * ORIENTS                  # 24 — ширина зрительного слота, та же, что была
CHROMA_DIM = BANDS                          # цвет тех же полос — ОДНА сетчатка, а не вторая сетка
# ⭐⭐⭐ РАЗРЕШЕНИЕ ФОВЕИ — ФИЗИКА, А НЕ ВКУС, И ИМЕННО ОНО РЕШАЕТ, МОЖНО ЛИ ЧИТАТЬ.
# Было 2.2°, отчего внутреннее кольцо выходило шириной ~1° — в шестьдесят раз грубее человеческой
# фовеи (~1 угловая минута). При такой сетчатке буква ФИЗИЧЕСКОГО размера (0.5-0.6° высотой, как её
# видит человек за столом) не разрешается вовсе, и прежний тракт прятал это `_canonical_glyph`-ом:
# патч пересчитывался к постоянным 24 px, то есть орган ДЕЛАЛ ВИД, что буква всегда крупная.
# ⊙ Мерено на странице текста с соседями в периферии, буква 0.6°, без единой вырезки:
#       2.2° · 8×8    54.5%        2.2° · 16×16   78.8%
#       0.30° · 16×16 100.0%       0.05° · 20×16  100.0%
# ⊙ 0.30° даёт внутреннее кольцо 0.11°, то есть 1.25 пикселя на источнике 1024@90° — тоньше
# источника уже некуда, а тоньше пикселя клетка читает тот пиксель, в который попал её центр
# (закон 5 контракта). Дальше в микрометры лезть нечем: это упрётся в камеру, а не в глаз.
# ⚠ ГЕОМЕТРИЯ СЕТЧАТКИ ФИКСИРОВАНА НАВСЕГДА. Она размечает кольца, и узор, выученный при одной
# разметке, при другой читается ДРУГИМИ клетками — потому же снят и `zoom`.
FOVEA_HALF_DEG = 0.30                       # полуугол фовеи
_BAND_EDGES = (0, RINGS // 3, 2 * RINGS // 3, RINGS)   # границы колец по полосам слота
_SIGMA_MIN = 2.0                            # ниже этого габор садится на решётку пикселя
_OCTAVES = 6


def key_phases(z: np.ndarray) -> np.ndarray:
    """ФАЗА КАК АЛФАВИТ: (RINGS,SPOKES,ORIENTS) → (KEY_DIM,) фазы ∈ [0,2π).

    ⭐⭐ ЧТО ИМЕННО НЕСЁТ ЛИЧНОСТЬ, РЕШЕНО ЗАМЕРОМ, А НЕ ВКУСОМ (`scripts/eye_probe.py`, две задачи,
    у каждой соперник). Спрошены обе стороны одной и той же моды:

        код                       буквы AUC / узнал      место AUC / узнал
        несущая (фаза габора)        0.933 / 68.7%          0.823 / 41.7%
        ОГИБАЮЩАЯ (модуль) КАК ФАЗА  0.966 / 85.9%          0.957 / 75.0%
        нынешний вход в кору         0.522 /  3.0%          0.834 / 16.7%
        retinotopic encode_local     0.828 / 34.3%          0.953 / 75.0%

    ⇒ носителем стоит ОГИБАЮЩАЯ: несущая сдвигается на k·δ при подпиксельном дрожании самой вещи,
    и это ровно то, чем она полезна ДРУГОМУ вопросу — диспаритету. Одна и та же мода отвечает на
    два вопроса двумя своими сторонами: модуль говорит ЧТО, аргумент говорит ГДЕ. Это не выбор
    между ними, а разделение труда, и обе стороны имеют потребителя.

    ⭐ И КЛЮЧ ЕСТЬ ВСЯ СЕТЧАТКА, А НЕ ФОВЕЯ. Отдельного «фовеального ключа» не понадобилось:
    внутренние четыре кольца берут букву (80.8%), но слепы к месту (29.2%), а полная сетчатка
    берёт и то и другое — потому что эксцентриситет УЖЕ есть шкала, и периферия несёт лайаут
    сцены там, где фовея несёт вещь. Одним кодом закрываются оба вопроса, которые сегодня
    разведены по трём разным признакам (`encode` · `encode_local` · DINOv2).

    Значение кладётся в фазу той же формой, которой субстрат кладёт всякое своё число
    (`belief_core._project`): (tanh(z-score) + 1)·π — знак сохраняется, круг занят весь.
    """
    a = np.abs(z).ravel()
    return (np.pi * (1.0 + np.tanh((a - a.mean()) / (a.std() + 1e-12)))) % TWO_PI


def slot_chroma(hue) -> tuple:
    """(BANDS,) фазы тона ⊕ насыщенность — оппонентность, собранная по ТЕМ ЖЕ полосам, что и форма.

    ⊙ Прежний парво-слот брал 2×2 по ВСЕМУ кадру, то есть жил на СВОЕЙ сетке: у кого две сетки,
    у того две правды (закон 7 контракта). Здесь цвет и форма — один глаз, один взгляд, одни
    полосы, поэтому цвет фовеи и форма фовеи говорят про одно место."""
    if hue is None:
        return np.zeros(CHROMA_DIM), np.zeros(CHROMA_DIM)
    s = np.array([hue[a:b].sum() for a, b in zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])])
    mag = np.abs(s)
    return (np.angle(s) % TWO_PI), mag / (mag.max() + 1e-12)


def slot_phases(z: np.ndarray) -> tuple:
    """(BANDS×ORIENTS,) фазы ⊕ усиление — фазорная сумма по кольцам полосы, по одной на ориентацию."""
    s = np.stack([z[a:b].reshape(-1, z.shape[2]).sum(axis=0) for a, b in
                  zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])], axis=0).ravel()
    mag = np.abs(s)
    return (np.angle(s) % TWO_PI), mag / (mag.max() + 1e-12)


class Sight:
    """ЧТО ГЛАЗ ОТДАЁТ ЗА ОДИН ВЗГЛЯД. Всё считается по разу и держится."""

    __slots__ = ("z", "hue", "beat", "seen", "ecc", "sigma_px", "act",
                 "_key", "_slot", "_sal", "_chr")

    def __init__(self, z, hue, beat, seen, ecc, sigma_px, act):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды сетчатки
        self.hue = hue              # (RINGS, SPOKES) complex — оппонентный цвет ТЕХ ЖЕ клеток (или None)
        self.beat = beat            # то же или None — биение двух глаз (арг = диспаритет)
        self.seen = seen            # (RINGS, SPOKES) bool — клетка попала в кадр источника
        self.ecc = ecc              # (RINGS,) рад — эксцентриситет кольца
        self.sigma_px = sigma_px    # (RINGS,) px — собственный масштаб клетки на этом источнике
        self.act = act              # (3,) ∈ [−1,1] — gaze_x · gaze_y · verge
        self._key = self._slot = self._sal = self._chr = None

    @property
    def key(self) -> np.ndarray:
        """(KEY_DIM,) фазы — ключ узнавания вещи и места ОДНИМ кодом (см. `key_phases`)."""
        if self._key is None:
            self._key = key_phases(self.z)
        return self._key

    @property
    def env(self) -> np.ndarray:
        """ЛИЧНОСТЬ ВЕЩИ — модуль спектра огибающей ПО КОЛЬЦАМ, ((RINGS//2+1)·SPOKES·ORIENTS,).

        ⭐⭐⭐ ЭТО И ЕСТЬ ОБЕЩАНИЕ ЛОГ-ПОЛЯРНОСТИ, НАКОНЕЦ ВЗЯТОЕ. Вещь выросла вдвое — узор
        СДВИНУЛСЯ по кольцам ровно на ln 2; модуль спектра к сдвигу глух, значит код перестаёт
        зависеть от того, под каким углом вещь предъявлена. Прежде это стояло в докстринге как
        свойство и НЕ БЫЛО СДЕЛАНО: сырая огибающая ковариантна, а не инвариантна.
        ⊙ Мерено (учим буквы под 4°, спрашиваем под другими):
              сырая огибающая   6% · 27% · 100% · 27% ·  3%   (1° · 2° · 4° · 8° · 16°)
              |ДПФ| по кольцам  9% · 91% · 100% · 100% · 100%
        Ниже ~1.5° кончается не код, а ИСТОЧНИК: глиф садится в единицы пикселей.
        ⊙ Спектр берётся ТОЛЬКО по кольцам. По спицам он дал бы инвариантность к ПОВОРОТУ, а она
        здесь вредна и мерено хуже (58% · 97% · 82%): «Ь» и «Ъ», «П» и «Н» различаются именно тем,
        что где вокруг центра, и поворотная слепота стёрла бы это.
        ⊙ Именно ЭТИМ старый орган букв держался за `_canonical_glyph` — пересчёт патча к 24 px был
        рукотворной заменой той самой инвариантности, которую сетчатка даёт своей геометрией."""
        return np.abs(np.fft.rfft(np.abs(self.z), axis=0)).ravel()

    @property
    def cells(self) -> np.ndarray:
        """(RINGS,SPOKES,ORIENTS) модули мод КАК ЕСТЬ — чтение для того, кому нужен эксцентриситет
        сам по себе (место читается периферией, и там «как далеко от взгляда» есть часть ответа)."""
        return np.abs(self.z)

    @property
    def colour(self) -> np.ndarray:
        """(2·RINGS·SPOKES,) — оппонентность как вектор (Re ⊕ Im). Серый кадр отдаёт нули: молчащий
        канал, который всякая мера сходства сама и обесценит."""
        if self.hue is None:
            return np.zeros(2 * self.z.shape[0] * self.z.shape[1], dtype=float)
        return np.concatenate([self.hue.real.ravel(), self.hue.imag.ravel()]).astype(float)

    @property
    def slot(self) -> tuple:
        """((24,) фазы, (24,) усиление) — зрительный кортикальный слот: полоса × ориентация."""
        if self._slot is None:
            self._slot = slot_phases(self.z)
        return self._slot

    @property
    def chroma_slot(self) -> tuple:
        """((BANDS,) фазы тона, (BANDS,) насыщенность) — парво-слот с ТОЙ ЖЕ сетчатки."""
        if self._chr is None:
            self._chr = slot_chroma(self.hue)
        return self._chr

    @property
    def salience(self) -> np.ndarray:
        """(RINGS, SPOKES) — энергия клетки: ландшафт, по которому саккадное поле ищет свой минимум."""
        if self._sal is None:
            self._sal = np.abs(self.z).sum(axis=2)
        return self._sal


def _channels(frame) -> tuple:
    """ОДИН ПРОХОД ПО КАДРУ отдаёт ОБА, что глазу нужно: яркость и оппонентность. Порознь они
    читали одни и те же три плоскости дважды — по замеру 7.3 ⊕ 6.0 мс на кадре 1024×576, то есть
    больше, чем вся сетчатка вместе с габорами.

    Оппонентность строится СРАЗУ ВПОЛОВИНУ разрешения: цвет пространственно грубее формы (парво
    несёт тон, а не край), и держать его на полной решётке значит платить за то, чего в нём нет."""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        return np.asarray(a, dtype=np.float32), None
    f = a[..., :3].astype(np.float32)                        # единственный перевод по кадру
    grey = f.mean(axis=2)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    if h < 8 or w < 8:
        return grey, None
    hp = f[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    rh, gh, bh = hp[..., 0], hp[..., 1], hp[..., 2]
    # Модуль есть насыщенность, аргумент — тон: цветовой круг ЦИКЛИЧЕН по природе, и фаза ему
    # родная. Серый кадр отдаёт None — молчащий канал, а не выдуманный цвет.
    opp = ((rh - gh) + 1j * (0.5 * (rh + gh) - bh)).astype(np.complex64)
    return grey, (opp if np.any(np.abs(opp) > 1e-6) else None)


def _grey(frame) -> np.ndarray:
    return _channels(frame)[0]


def _octaves(g: np.ndarray) -> list:
    """Пирамида средним по 2×2 — и сглаживание, и прореживание одним действием."""
    out = [g]
    for _ in range(_OCTAVES - 1):
        a = out[-1]
        h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        if h < 8 or w < 8:
            break
        out.append(a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)))
    return out


_KER_CACHE: dict = {}
_GAUSS_CACHE: dict = {}


def _gauss(sigma: float):
    """Ядро БЕЗ несущей — им берётся цвет: оппонентность живёт в постоянной составляющей клетки,
    и снимать у неё среднее (как у габора) значило бы стереть сам цвет."""
    q = round(float(sigma), 3)
    hit = _GAUSS_CACHE.get(q)
    if hit is not None:
        return hit
    r = max(2, int(round(2.5 * q)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    g = np.exp(-(x * x + y * y) / (2.0 * q * q))
    out = ((g / g.sum()).ravel().astype(np.float32), r)
    if len(_GAUSS_CACHE) < 256:
        _GAUSS_CACHE[q] = out
    return out


def _kernels(sigma: float):
    """Комплексный габор клетки: гаусс × несущая, λ = 2σ, СРЕДНЕЕ СНЯТО — у клетки нет отклика на
    постоянный свет, и это есть центр-окружение, снятое линейно, а не вторым органом.

    ⊗ ЗДЕСЬ СТОЯЛ ДРОБНЫЙ ЦЕНТР — ядро ставилось в истинную точку клетки, а не в ближайший
    отсчёт, — и он СНЯТ ЗАМЕРОМ. Я завёл его, объявив округление до полпикселя виновником потери
    при сдвиге карточки; виновником оказался неверный перевод пикселей в угол (`gaze_px`), а
    дробный центр не прибавил НИЧЕГО (100% против 100% на сдвигах 5 и 16 px) при вдесятеро
    большей цене: у каждой клетки становилось своё ядро, и общий матмул рассыпался на einsum."""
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
    out = (ker.reshape(ORIENTS, -1), r, k)
    if len(_KER_CACHE) < 256:
        _KER_CACHE[q] = out
    return out


class Frames:
    """Кадр, разложенный по разу: пирамида яркости, пирамида цвета (с половины) и правый глаз."""

    __slots__ = ("grey", "opp", "right", "shape", "fov")

    def __init__(self, grey, opp, right, shape, fov):
        self.grey, self.opp, self.right, self.shape, self.fov = grey, opp, right, shape, fov


class Eye:
    """Сетчатка, объявляющая свои углы, и один проход по ней. Состояния между взглядами нет."""

    def __init__(self, rings: int = RINGS, spokes: int = SPOKES,
                 fovea_half_deg: float = FOVEA_HALF_DEG):
        self.rings, self.spokes = int(rings), int(spokes)
        self.thf = float(np.radians(fovea_half_deg))
        self._alpha = np.arange(self.spokes) * TWO_PI / self.spokes
        self._theta = np.arange(ORIENTS) * np.pi / ORIENTS
        self._geom: dict = {}

    # ── сетчатка: углы объявляются ЗДЕСЬ и больше нигде ────────────────────
    def _angles(self, ext: float):
        """θ(u) = thf·(e^{u·k} − 1), k = ln(1 + ext/thf) — экспонента эксцентриситета от фовеи."""
        k = np.log(1.0 + ext / self.thf)
        u = np.linspace(0.0, 1.0, self.rings + 1)
        edge = self.thf * (np.exp(u * k) - 1.0)
        return 0.5 * (edge[:-1] + edge[1:]), edge

    def _grid(self, shape, fov_deg: float, gaze):
        """Пиксельные центры клеток ⊕ собственный масштаб кольца. Кэш по (форма, оптика, поза).

        ⊗ ЗДЕСЬ БЫЛ `zoom` — И ЭТО БЫЛА НЕ СТЕПЕНЬ СВОБОДЫ, А ПЕРЕБАЗИРОВАНИЕ КОДА. Сужение поля
        меняет `k` в экспоненте эксцентриситета, то есть саму разметку колец: узор, выученный при
        одном охвате, при другом читается ДРУГИМИ клетками, и «посмотреть вблизи» превращалось в
        «стать другим глазом». У человека аккомодация не трогает геометрию сетчатки вовсе — она
        меняет, ЧТО РЕЗКО; ближе рассматривают, ПОДХОДЯ, и тогда растёт угловой размер вещи, с
        чем лог-полярная сетка справляется сама. Ручка снята, канал `zoom` из моторного слота — с
        ней."""
        h, w = int(shape[0]), int(shape[1])
        key = (h, w, round(float(fov_deg), 4), round(float(gaze[0]), 5), round(float(gaze[1]), 5))
        hit = self._geom.get(key)
        if hit is not None:
            return hit
        half = np.radians(float(fov_deg)) * 0.5
        f = (w * 0.5) / np.tan(half)
        ecc, edge = self._angles(half)
        ca, sa = np.cos(self._alpha), np.sin(self._alpha)

        def to_px(tx, ty):
            return (w * 0.5) + f * np.tan(tx), (h * 0.5) - f * np.tan(ty)

        cx, cy = to_px(gaze[0] + ecc[:, None] * ca[None, :], gaze[1] + ecc[:, None] * sa[None, :])
        # Масштаб кольца — геометрическое среднее его радиального и касательного следа в пикселях.
        # ⊙ Клетка не круглая: стороны идут по ДВУМ независимым осям, и одно число на кольцо есть
        # честное огрубление, а не забытая анизотропия.
        ix, iy = to_px(gaze[0] + edge[:, None] * ca[None, :], gaze[1] + edge[:, None] * sa[None, :])
        rad = np.hypot(ix[1:] - ix[:-1], iy[1:] - iy[:-1]).mean(axis=1)
        bx, by = to_px(gaze[0] + ecc[:, None] * np.cos(self._alpha + TWO_PI / self.spokes)[None, :],
                       gaze[1] + ecc[:, None] * np.sin(self._alpha + TWO_PI / self.spokes)[None, :])
        tan = np.hypot(bx - cx, by - cy).mean(axis=1)
        nat = 0.5 * np.sqrt(np.maximum(rad, 1e-3) * np.maximum(tan, 1e-3))
        sigma = np.maximum(_SIGMA_MIN, nat)
        oct_i = np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)).astype(int), 0, _OCTAVES - 1)
        # ⭐⭐ КОЛЬЦО ТОНЬШЕ ПИКСЕЛЯ НЕ ЕСТЬ НЕЗАВИСИМОЕ ИЗМЕРЕНИЕ, и считать его наравне значит
        # считать один и тот же отсчёт дважды. При фовее 0.3° на источнике 1024@90° внутренние
        # четыре кольца имеют натуральный масштаб 0.2-1.7 px и все зажаты в `_SIGMA_MIN` — то есть
        # это ОДНО И ТО ЖЕ рецептивное поле, сдвинутое на доли пикселя. Энергия у них при этом
        # высокая (они сидят на штрихе), и в косинусе они топят кольца, которые бит реально несут.
        # ⊙ Мерено покольцевым AUC на буквах: кольца 3-5 дают 0.90/0.88/0.83, кольца 0-1 — 0.64/0.71
        # при вчетверо большей энергии. Вес по доле независимости поднял узнавание 21.2 → 39.4%.
        # ⊙ Это НЕ подстройка под источник: геометрия сетчатки не меняется, меняется лишь вес,
        # и на источнике подробнее он сам уходит в единицу.
        indep = np.minimum(1.0, nat / _SIGMA_MIN)
        out = (cx, cy, sigma, oct_i, ecc, indep)
        if len(self._geom) < 64:
            self._geom[key] = out
        return out

    # ── габор клетки: один проход, ни одного цикла по пикселям ─────────────
    def _gather(self, octs, cx, cy, sigma, oct_i, base: int = 0):
        z = np.zeros(cx.shape + (ORIENTS,), dtype=np.complex64)
        seen = np.zeros(cx.shape, dtype=bool)
        for r in range(cx.shape[0]):
            o = min(max(0, int(oct_i[r]) - base), len(octs) - 1)
            img, sc = octs[o], 2 ** (o + base)
            ker, rad, k = _kernels(max(_SIGMA_MIN, float(sigma[r]) / sc))
            # Край кадра продолжается СВОИМ последним отсчётом: ноль здесь означал бы чёрное,
            # то есть выдуманный контраст (закон 35 контракта).
            pad = np.pad(img, rad, mode="edge")
            px, py = cx[r] / sc, cy[r] / sc
            ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
            inside = (ipx >= 0) & (ipx < img.shape[1]) & (ipy >= 0) & (ipy < img.shape[0])
            seen[r] = inside
            if not inside.any():
                continue
            j = np.where(inside)[0]
            side = 2 * rad + 1
            patch = np.stack([pad[ipy[t]:ipy[t] + side, ipx[t]:ipx[t] + side].ravel() for t in j])
            resp = patch.astype(np.complex64) @ ker.T                       # (клетки, ориентации)
            # Ядро стояло в ЦЕЛОМ отсчёте — НЕСУЩАЯ переносится в истинный центр клетки: плоская
            # волна даёт e^{i k·δ}, и это ровно тот же перенос, которым живёт диспаритет.
            dx, dy = px[j] - ipx[j], py[j] - ipy[j]
            resp *= np.exp(1j * k * (dx[:, None] * np.cos(self._theta)[None]
                                     + dy[:, None] * np.sin(self._theta)[None]))
            z[r, j] = resp
        return z, seen

    def _gather_dc(self, octs, cx, cy, sigma, oct_i, base: int = 1):
        """Цвет клетки — среднее её же гауссианой по той же сетке. Один глаз, две колбочковых оси.
        `base` — с какой октавы начинается пирамида цвета (она строится с половины)."""
        out = np.zeros(cx.shape, dtype=np.complex64)
        for r in range(cx.shape[0]):
            o = min(max(0, int(oct_i[r]) - base), len(octs) - 1)
            img, sc = octs[o], 2 ** (o + base)
            ker, rad = _gauss(max(_SIGMA_MIN, float(sigma[r]) / sc))
            pad = np.pad(img, rad, mode="edge")
            px, py = cx[r] / sc, cy[r] / sc
            ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
            inside = (ipx >= 0) & (ipx < img.shape[1]) & (ipy >= 0) & (ipy < img.shape[0])
            if not inside.any():
                continue
            j = np.where(inside)[0]
            side = 2 * rad + 1
            patch = np.stack([pad[ipy[t]:ipy[t] + side, ipx[t]:ipx[t] + side].ravel() for t in j])
            out[r, j] = patch @ ker
        n = float(np.sqrt(np.mean(np.abs(out) ** 2)))    # безразмерно СВОИМ населением, как и форма
        return (out / n).astype(np.complex64) if n > 1e-9 else out

    @staticmethod
    def _decorrelate(z: np.ndarray) -> np.ndarray:
        """ДЕЛИТЕЛЬНАЯ НОРМИРОВКА — на амплитудах, до фазы: у единичной фазы делить нечего.
        Знаменатель — собственная энергия клетки ⊕ СОБСТВЕННЫЙ масштаб населения (rms по всем
        модам), поэтому свободного числа здесь нет и контраст из кода выпадает."""
        a = np.abs(z)
        pop = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
        den = pop + np.sqrt((a * a).sum(axis=2, keepdims=True))
        return (z / np.maximum(den, 1e-12)).astype(np.complex64)

    OCTAVES_TILE = (1.0, 2.0, 4.0)     # ⊙ у РАВНОМЕРНОГО чтения масштаб есть своя ось: у клетки
    #                                    плитки нет эксцентриситета, которым он задавался бы сам,
    #                                    а геометрия места живёт на нескольких масштабах разом.

    # ── кадр ⊕ взгляд ──────────────────────────────────────────────────────
    def frames(self, left, right=None, fov_deg: float = 90.0) -> "Frames":
        """КАДР РАСКЛАДЫВАЕТСЯ ПО РАЗУ, А ВЗГЛЯДЫ ХОДЯТ ПО НЕМУ ДАРОМ. Пирамида от взгляда не
        зависит — от него зависит только СЕТКА; значит скан из трёх фиксаций стои́т одного
        разложения, а не трёх. Тем же живёт `phase_visual.Look`."""
        g, opp = _channels(left)
        return Frames(_octaves(g), None if opp is None else _octaves(opp),
                      None if right is None else _octaves(_grey(right)), g.shape, float(fov_deg))

    def look(self, left, right=None, fov_deg: float = 90.0,
             gaze=(0.0, 0.0), verge: float = 0.0) -> Sight:
        """Кадр (⊕ правый) → моды. `gaze` — рад от оси источника, `verge` — угол сведения (рад).
        Всё, что глаз знает, выходит отсюда. `left` может быть уже разложенным кадром (`frames`) —
        тогда взгляд по нему бесплатен."""
        fr = left if isinstance(left, Frames) else self.frames(left, right, fov_deg)
        fov_deg = fr.fov
        cx, cy, sigma, oct_i, ecc, indep = self._grid(fr.shape, fov_deg, gaze)
        zl, seen = self._gather(fr.grey, cx, cy, sigma, oct_i)
        z = self._decorrelate(zl) * indep[:, None, None]
        hue = None if fr.opp is None else self._gather_dc(fr.opp, cx, cy, sigma, oct_i)
        beat = None
        if fr.right is not None:
            # Правый глаз смотрит в ту же точку МИРА: его сетка повёрнута на угол сведения, поэтому
            # ноль биения стои́т на горизонте фиксации, как у пары глаз, а не на бесконечности.
            rx, ry, rs, ro, _, ri = self._grid(fr.shape, fov_deg, (gaze[0] - verge, gaze[1]))
            zr = self._decorrelate(self._gather(fr.right, rx, ry, rs, ro)[0]) * ri[:, None, None]
            beat = (z * np.conj(zr)).astype(np.complex64)
        half = np.radians(float(fov_deg)) * 0.5
        act = np.array([np.clip(gaze[0] / half, -1, 1), np.clip(gaze[1] / half, -1, 1),
                        np.clip(verge / max(self.thf, 1e-6), -1, 1)], dtype=float)
        return Sight(z, hue, beat, seen, ecc, sigma, act)


def gaze_px(dx: float, dy: float, shape, fov_deg: float = 90.0) -> tuple:
    """СМЕЩЕНИЕ В ПИКСЕЛЯХ ОТ ЦЕНТРА КАДРА → УГОЛ ВЗГЛЯДА. Единственный честный перевод.

    ⚠⚠⚠⚠ ЗДЕСЬ БЫЛА МОЯ ОШИБКА, И ОНА СТОЯЛА ВО ВСЁМ ТРАКТЕ. Взгляд назывался долей ПОЛУКАДРА —
    `x/(W/2)` и `y/(H/2)`, — а угол из доли считался ОДНИМ масштабом, горизонтальным. У кадра
    1024×576 полуполе по вертикали 29.4°, а не 45°, поэтому вертикальный взгляд выходил ровно в
    W/H = 1.78 раза больше нужного: клетка фовеи садилась на 317 вместо 304 при сдвиге на 16 px.
    Именно это, а не признак, и рушило узнавание сдвинутой буквы.
    ⊙ У дырочной камеры один фокус на обе оси: `x = W/2 + f·tanθ`, `f = (W/2)/tan(полуполя)`.
    Значит и обратно — одним и тем же `f`, а не двумя нормировками."""
    h, w = float(shape[0]), float(shape[1])
    f = (w * 0.5) / np.tan(np.radians(float(fov_deg)) * 0.5)
    return (float(np.arctan(float(dx) / f)), float(np.arctan(float(dy) / f)))


def gaze_rad(gaze, fov_deg: float = 90.0) -> tuple:
    """Взгляд, названный долей ПОЛУШИРИНЫ кадра по ОБЕИМ осям, → угол. ⚠ Именно полуширины: у
    моторного канала своя безразмерность (своё полуполе на каждую ось), и путать их нельзя —
    см. `gaze_px`."""
    t = np.tan(np.radians(float(fov_deg)) * 0.5)
    return (float(np.arctan(float(gaze[0]) * t)), float(np.arctan(float(gaze[1]) * t)))


_DEFAULT: "Eye | None" = None


def default_eye() -> "Eye":
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
