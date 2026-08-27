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

⊙ ЧЕТЫРЕ АКТА ГЛАЗА суть степени свободы, а не ручки: `gaze` (куда смотрю — две оси), `verge`
(на какой дальности свожу) и `zoom` (насколько узко смотрю — аккомодация: «споткнулся при чтении —
вернись и посмотри вблизи»). Каждый уходит в моторный слот, потому что зрение обязано отличать
«карта поехала, потому что Я повернулся» от «мир изменился», и отличить это можно только СВОЕЙ
командой.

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

RINGS = 8            # колец эксцентриситета от фовеи до края поля
SPOKES = 8           # меридианов (45°)
ORIENTS = 8          # ориентаций габора (22.5°)
KEY_DIM = RINGS * SPOKES * ORIENTS          # 512 — ключ узнавания есть ВСЯ сетчатка (мерено)
BANDS = 3            # фовея · окрестность · периферия
SLOT_DIM = BANDS * ORIENTS                  # 24 — ширина зрительного слота, та же, что была
FOVEA_HALF_DEG = 2.2                        # полуугол фовеи (контракт: FOVEA_DEG = 4.41 полный)
_BAND_EDGES = (0, 3, 6, RINGS)              # границы колец по полосам слота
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


def slot_phases(z: np.ndarray) -> tuple:
    """(BANDS×ORIENTS,) фазы ⊕ усиление — фазорная сумма по кольцам полосы, по одной на ориентацию."""
    s = np.stack([z[a:b].reshape(-1, z.shape[2]).sum(axis=0) for a, b in
                  zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])], axis=0).ravel()
    mag = np.abs(s)
    return (np.angle(s) % TWO_PI), mag / (mag.max() + 1e-12)


class Sight:
    """ЧТО ГЛАЗ ОТДАЁТ ЗА ОДИН ВЗГЛЯД. Всё считается по разу и держится."""

    __slots__ = ("z", "beat", "seen", "ecc", "sigma_px", "act", "_key", "_slot", "_sal")

    def __init__(self, z, beat, seen, ecc, sigma_px, act):
        self.z = z                  # (RINGS, SPOKES, ORIENTS) complex — моды сетчатки
        self.beat = beat            # то же или None — биение двух глаз (арг = диспаритет)
        self.seen = seen            # (RINGS, SPOKES) bool — клетка попала в кадр источника
        self.ecc = ecc              # (RINGS,) рад — эксцентриситет кольца
        self.sigma_px = sigma_px    # (RINGS,) px — собственный масштаб клетки на этом источнике
        self.act = act              # (4,) ∈ [−1,1] — gaze_x · gaze_y · verge · zoom
        self._key = self._slot = self._sal = None

    @property
    def key(self) -> np.ndarray:
        """(KEY_DIM,) фазы — ключ узнавания вещи и места ОДНИМ кодом (см. `key_phases`)."""
        if self._key is None:
            self._key = key_phases(self.z)
        return self._key

    @property
    def env(self) -> np.ndarray:
        """(KEY_DIM,) модули мод — тот же ключ, прочитанный ВЕКТОРОМ: для потребителя, который
        сегодня проецирует признак сам (`vision_concepts`). Не вторая величина, а второе чтение."""
        return np.abs(self.z).ravel()

    @property
    def slot(self) -> tuple:
        """((24,) фазы, (24,) усиление) — зрительный кортикальный слот: полоса × ориентация."""
        if self._slot is None:
            self._slot = slot_phases(self.z)
        return self._slot

    @property
    def salience(self) -> np.ndarray:
        """(RINGS, SPOKES) — энергия клетки: ландшафт, по которому саккадное поле ищет свой минимум."""
        if self._sal is None:
            self._sal = np.abs(self.z).sum(axis=2)
        return self._sal


def _grey(frame) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32).mean(axis=2)
    return a.astype(np.float32)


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


def _kernels(sigma: float):
    """Комплексный габор клетки: гаусс × несущая, λ = 2σ, СРЕДНЕЕ СНЯТО — у клетки нет отклика на
    постоянный свет, и это есть центр-окружение, снятое линейно, а не вторым органом."""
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

    def _grid(self, shape, fov_deg: float, gaze, zoom: float):
        """Пиксельные центры клеток ⊕ собственный масштаб кольца. Кэш по (форма, оптика, поза)."""
        h, w = int(shape[0]), int(shape[1])
        key = (h, w, round(float(fov_deg), 4), round(float(gaze[0]), 5),
               round(float(gaze[1]), 5), round(float(zoom), 4))
        hit = self._geom.get(key)
        if hit is not None:
            return hit
        half = np.radians(float(fov_deg)) * 0.5
        f = (w * 0.5) / np.tan(half)
        ext = max(self.thf * 2.0, half * (1.0 - 0.95 * float(np.clip(zoom, 0.0, 1.0))))
        ecc, edge = self._angles(ext)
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
        sigma = np.maximum(_SIGMA_MIN, 0.5 * np.sqrt(np.maximum(rad, 1e-3) * np.maximum(tan, 1e-3)))
        oct_i = np.clip(np.floor(np.log2(sigma / _SIGMA_MIN)).astype(int), 0, _OCTAVES - 1)
        out = (cx, cy, sigma, oct_i, ecc)
        if len(self._geom) < 64:
            self._geom[key] = out
        return out

    # ── габор клетки: один проход, ни одного цикла по пикселям ─────────────
    def _gather(self, octs, cx, cy, sigma, oct_i):
        z = np.zeros((self.rings, self.spokes, ORIENTS), dtype=np.complex64)
        seen = np.zeros((self.rings, self.spokes), dtype=bool)
        for r in range(self.rings):
            o = min(int(oct_i[r]), len(octs) - 1)
            img = octs[o]
            ker, rad, k = _kernels(max(_SIGMA_MIN, float(sigma[r]) / (2 ** o)))
            # Край кадра продолжается СВОИМ последним отсчётом: ноль здесь означал бы чёрное,
            # то есть выдуманный контраст (закон 35 контракта).
            pad = np.pad(img, rad, mode="edge")
            px, py = cx[r] / (2 ** o), cy[r] / (2 ** o)
            ipx, ipy = np.round(px).astype(int), np.round(py).astype(int)
            inside = (ipx >= 0) & (ipx < img.shape[1]) & (ipy >= 0) & (ipy < img.shape[0])
            seen[r] = inside
            if not inside.any():
                continue
            j = np.where(inside)[0]
            side = 2 * rad + 1
            patch = np.stack([pad[ipy[t]:ipy[t] + side, ipx[t]:ipx[t] + side].ravel() for t in j])
            resp = patch.astype(np.complex64) @ ker.T                       # (клетки, ориентации)
            # Ядро стояло в ЦЕЛОМ отсчёте — фаза переносится в истинный центр клетки: плоская
            # волна даёт e^{i k·δ}, и это ровно тот же перенос, которым живёт диспаритет.
            dx, dy = px[j] - ipx[j], py[j] - ipy[j]
            resp *= np.exp(1j * k * (dx[:, None] * np.cos(self._theta)[None]
                                     + dy[:, None] * np.sin(self._theta)[None]))
            z[r, j] = resp
        return z, seen

    @staticmethod
    def _decorrelate(z: np.ndarray) -> np.ndarray:
        """ДЕЛИТЕЛЬНАЯ НОРМИРОВКА — на амплитудах, до фазы: у единичной фазы делить нечего.
        Знаменатель — собственная энергия клетки ⊕ СОБСТВЕННЫЙ масштаб населения (rms по всем
        модам), поэтому свободного числа здесь нет и контраст из кода выпадает."""
        a = np.abs(z)
        pop = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
        den = pop + np.sqrt((a * a).sum(axis=2, keepdims=True))
        return (z / np.maximum(den, 1e-12)).astype(np.complex64)

    # ── один взгляд ────────────────────────────────────────────────────────
    def look(self, left, right=None, fov_deg: float = 90.0,
             gaze=(0.0, 0.0), verge: float = 0.0, zoom: float = 0.0) -> Sight:
        """Кадр (⊕ правый) → моды. `gaze` — рад от оси источника, `verge` — угол сведения (рад),
        `zoom` ∈ [0,1] — насколько узко смотрю. Всё, что глаз знает, выходит отсюда."""
        g = _grey(left)
        cx, cy, sigma, oct_i, ecc = self._grid(g.shape, fov_deg, gaze, zoom)
        zl, seen = self._gather(_octaves(g), cx, cy, sigma, oct_i)
        z = self._decorrelate(zl)
        beat = None
        if right is not None:
            gr = _grey(right)
            # Правый глаз смотрит в ту же точку МИРА: его сетка повёрнута на угол сведения, поэтому
            # ноль биения стои́т на горизонте фиксации, как у пары глаз, а не на бесконечности.
            rx, ry, rs, ro, _ = self._grid(gr.shape, fov_deg, (gaze[0] - verge, gaze[1]), zoom)
            zr = self._decorrelate(self._gather(_octaves(gr), rx, ry, rs, ro)[0])
            beat = (z * np.conj(zr)).astype(np.complex64)
        half = np.radians(float(fov_deg)) * 0.5
        act = np.array([np.clip(gaze[0] / half, -1, 1), np.clip(gaze[1] / half, -1, 1),
                        np.clip(verge / max(self.thf, 1e-6), -1, 1),
                        2.0 * float(np.clip(zoom, 0.0, 1.0)) - 1.0], dtype=float)
        return Sight(z, beat, seen, ecc, sigma, act)


_DEFAULT: "Eye | None" = None


def default_eye() -> "Eye":
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Eye()
    return _DEFAULT
