"""Внутренний глаз: стоячее поле мод в системе головы — память о мире, которой у глаза нет (`Sight` считается
заново каждый кадр). Раз на кадр прямым взглядом ход мира (поворот ⊕ радиальный ход клетки) читается из биения
во времени остатком против предсказания; перенесённое им поле есть предсказание; толкает остаток, а не вход
(где предсказание право, клетка не шевелится); наверх идёт необъяснённое. Поле — путь ДВИЖЕНИЯ (магно): грубые клетки,
моды и их ход; поверхностей (яркость ⊕ цвет) оно не держит — это дело тонкого пути глаза (`Sight.surface`). Всякое чтение
поля есть ландшафт по своей степени свободы тела против предсказания, осевший к вершине: поворот мира и ход тела. Фиксация
поле только читает и метит своё направление осмотренным (`inspect`) — метка едет с миром и тает там, где мир снова удивил.
Имени поле не знает. Законы — `docs/eye.md` §5.
"""
from __future__ import annotations

import numpy as np

from adapters.eye import ORIENTS, TWO_PI, _BAND_EDGES, _SIGMA_MIN, cell_dirs, default_eye
from core.primitives import settle_vertex

#: лестница чтения поворота — от крупных клеток к мелким, полосами самой сетчатки
_LADDER = ((_BAND_EDGES[2], _BAND_EDGES[3]), (_BAND_EDGES[1], _BAND_EDGES[2]), (_BAND_EDGES[0], _BAND_EDGES[1]))
#: узлов популяции ходов на полуось охвата (густо у нуля, где тело стоит и трогается); меньше — оседание изредка
#: поднимается не на тот горб
_LAND_N = 4
#: допуск оседания вершины, разносов глаз — мельче, чем важно пути тела
_LAND_TOL = 1e-3
#: торможение возврата тает и ВРЕМЕНЕМ, с мира: у человека IOR появляется через ~300 мс после ухода внимания и сходит
#: за ~3 с (Posner & Cohen 1984; Klein 2000, обзор; Samuel & Kat 2003, ход во времени) — метка, тающая лишь остатком
#: мира, на ровной дороге не таяла вовсе, и глазу было некуда вернуться, пока файл вещи жив (роадмап 47)
IOR_TAU_S = 1.0
#: БЛИЖНИЙ ПОЯС, где глаз читает линии дороги (`_lines`): вперёд, высот глаза, — ближняя точка водителя (Land & Horwood 1995:
#:   ближняя дорога держит положение); его середина — та даль, на которой центровка просит курс (`Wheel._senses`)
NEAR_BAND = (2.0, 5.0)



class InnerEye:
    """Стоячее поле мод в системе головы. Клетки те же, что у сетчатки при прямом взгляде, — второй разметки
    нет; фиксация читает поле своей сеткой через ту же карту сбора."""

    __slots__ = ("eye", "V", "n", "_ecc", "_alpha", "_width", "_theta", "_map", "_sig",
                 "_fovea", "acts", "_mu0", "_E0", "_g0", "_rot", "_roll", "_d0", "_area", "_P0", "_f32", "_k32")

    def __init__(self, eye=None):
        self.eye = eye if eye is not None else default_eye()
        r, sp = self.eye.rings, self.eye.spokes
        self.V = np.zeros((r, sp, ORIENTS), dtype=np.complex64)   # что поле держит = предсказание
        self.n = 0                                                # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye._alpha, dtype=float)
        self._width = np.diff(np.asarray(self.eye._ang[1], dtype=float))
        _edge = np.asarray(self.eye._ang[1], dtype=float)
        self._area = 2.0 * np.pi * (np.cos(_edge[:-1]) - np.cos(_edge[1:])) / float(sp)   # телесный угол клетки
        self._theta = np.asarray(self.eye._theta, dtype=float)
        # геометрия поля в float32 — раз при рождении; сбор считает в ней
        self._f32 = (self._ecc.astype(np.float32), np.cos(self._alpha).astype(np.float32),
                     np.sin(self._alpha).astype(np.float32), self._width.astype(np.float32),
                     np.cos(self._theta).astype(np.float32), np.sin(self._theta).astype(np.float32))
        self._k32 = None                                          # несущая колец в float32 — с первого взгляда
        self._fovea = float(self.eye._ang[1][_BAND_EDGES[1]])    # фовеальная полоса, рад — ширина метки
        self._map: dict = {}
        self._sig = None                                          # σ клетки, рад — с первого взгляда
        self.acts: list = []                                      # осмотренные направления: [x, y, след]
        self._mu0 = None                                          # необъяснённое последнего шага мира
        self._E0 = None                                           # остаток последнего шага мира
        self._g0 = (0.0, 0.0)                                     # ось головы = куда смотрел этот взгляд
        self._rot = (0.0, 0.0)                                    # поворот прошлого шага — приор следующего
        self._roll = 0.0                                          # крен головы за прошлый шаг, рад (наклон шеи): им вращалось содержимое
        self._d0 = None                                           # радиальный ход этого шага на клетках-целях
        self._P0 = None                                           # что поле ждало на этом шаге (перенос прошлого)

    # ── несущая клетки — у глаза, а не из ширины кольца ───────────
    def _take_sig(self, sight) -> None:
        """Взять σ каждого кольца на этом источнике, рад: несущая клетки — `π/σ` её габора (`Eye._kernels`), и σ
        задаёт глаз на источнике (в фовее её зажимает пиксель, `_SIGMA_MIN`), а не ширина кольца. Смена σ
        сбрасывает карту переноса."""
        sig = np.arctan(np.asarray(sight.sigma_px, dtype=float) / max(float(sight.focal_px), 1e-9))
        if self._sig is None or sig.shape != self._sig.shape or not np.allclose(sig, self._sig):
            self._sig = sig
            self._k32 = self._k().astype(np.float32)
            self._map = {}                                        # карта переноса несёт несущую — пересчёт

    def _k(self) -> np.ndarray:
        """(RINGS,) — несущая кольца, рад⁻¹: `π/σ`, как у ядра клетки (не `π / ширина кольца`: несущая у клетки
        одна — та, что в её ядре)."""
        return np.pi / np.maximum(self._sig, 1e-9)

    # ── карта сбора — одна для хода мира и для чтения фиксацией ─────────────────────────
    def _shift_map(self, d, delta=None, rows=None, roll: float = 0.0):
        """Откуда каждая клетка берёт содержимое при сдвиге содержимого на `d`, рад, ⊕ радиальном сдвиге `delta`
        (RINGS, SPOKES), своём у клетки (ход вперёд; без него карта кэшируется до следующего шага), ⊕ повороте содержимого
        вокруг оси головы на `roll` (крен головы: наклон к правому плечу вращает содержимое против часовой — клетка берёт
        с того места, что на её спице минус крен); `rows` — только эта полоса колец → (кольца, спицы, комплексный вес), см.
        `_gather_at`. Ориентации клеток крен не переставляет: при наклоне головы в градусы полоса ориентации (±11°) его
        держит.

        Собирание, а не рассеивание: клетка, смотрящая теперь в θ, спрашивает ту, что держала θ − d (рассеивание
        оставляет дыры там, где цель плотнее источника, — в фовее). Одна карта на два вопроса: мир уехал на `d` и
        взгляд ушёл на `−d`. Ход вперёд собирается той же картой: сетчатка лог-полярна, и на плоскости земли
        источник на спице ближе к оси грубее ровно во столько, во сколько мир к клетке увеличился."""
        key = None
        if delta is None:
            key = (round(float(d[0]), 6), round(float(d[1]), 6), rows, round(float(roll), 6))
            got = self._map.get(key)
            if got is not None:
                return got
        # лестница поворота читает одну полосу колец — собирается только она (соседи — из всего поля)
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        ex, al = self._ecc[lo:hi], self._alpha - float(roll)
        ca, sa = np.cos(al)[None, :], np.sin(al)[None, :]
        sx, sy = ex[:, None] * ca - float(d[0]), ex[:, None] * sa - float(d[1])
        if delta is not None:
            sx, sy = sx - delta * ca, sy - delta * sa
        out = self._gather_at(sx, sy, self._width[lo:hi, None])
        if key is not None:
            self._map[key] = out                                 # карта живёт кадр: `step` её сбрасывает
        return out

    def _gather_at(self, sx, sy, width):
        """Источник точки (`sx`, `sy`), рад, для клетки-цели ширины `width`: четыре соседние клетки вокруг точки (два
        кольца × две спицы) → (кольца (…, 4), спицы (…, 4), комплексный вес (…, 4, ORIENTS)); потребитель складывает по
        оси соседей. Вес — поворот несущей соседа к той же точке × билинейная доля × согласие масштабов × внутри поля:
        так едут и несущая, и огибающая (одна ближайшая клетка несла бы только несущую). Один закон для карты хода
        мира (`_shift_map`) и кандидатов хода тела (`advance`)."""
        # float32 и запись на месте: временные массивы complex128 стоили дороже самих вычислений
        ex, cos_al, sin_al, width32, cos_th, sin_th = self._f32
        sx = np.asarray(sx, dtype=np.float32)
        sy = np.asarray(sy, dtype=np.float32)
        ecc_s = np.hypot(sx, sy)
        ang_s = np.arctan2(sy, sx) % np.float32(TWO_PI)
        n_r, n_s = ex.size, cos_al.size
        r_lo = np.searchsorted(ex, ecc_s, side="right") - 1
        np.clip(r_lo, 0, n_r - 1, out=r_lo)
        r_hi = np.minimum(r_lo + 1, n_r - 1)
        e_lo, e_hi = ex[r_lo], ex[r_hi]
        span = e_hi - e_lo
        t_r = np.clip((ecc_s - e_lo) / np.maximum(span, np.float32(1e-12)), 0.0, 1.0) * (span > 0)
        f = ang_s * np.float32(n_s / TWO_PI)                           # спицы равномерны от нуля
        fl = np.floor(f)
        s_lo = fl.astype(np.int64) % n_s
        s_hi = (s_lo + 1) % n_s
        t_a = f - fl
        shp = ecc_s.shape + (4,)
        rings = np.empty(shp, dtype=np.int64)
        spokes = np.empty(shp, dtype=np.int64)
        bw = np.empty(shp, dtype=np.float32)
        rings[..., 0] = r_lo; rings[..., 1] = r_lo; rings[..., 2] = r_hi; rings[..., 3] = r_hi
        spokes[..., 0] = s_lo; spokes[..., 1] = s_hi; spokes[..., 2] = s_lo; spokes[..., 3] = s_hi
        u_r, u_a = 1.0 - t_r, 1.0 - t_a
        bw[..., 0] = u_r * u_a; bw[..., 1] = u_r * t_a; bw[..., 2] = t_r * u_a; bw[..., 3] = t_r * t_a
        inside = (ecc_s <= ex[-1])[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * cos_al[spokes]                    # промах точки мимо центра каждого соседа
        dy = sy[..., None] - e_nb * sin_al[spokes]
        # поправка фазы несущей источника (закон измерен): `k·(−ε_x·cosθ + ε_y·sinθ)`, k = π/σ источника; знак по x
        # обратен наивному (сбор «откуда берёт» переворачивает разности), по y прямой (ядро считает y вниз, поле — вверх)
        k = self._k32[rings][..., None]
        phase = k * (dy[..., None] * sin_th - dx[..., None] * cos_th)
        ramp = np.empty(phase.shape, dtype=np.complex64)
        np.cos(phase, out=ramp.real)
        np.sin(phase, out=ramp.imag)
        # вес по согласию масштабов — отношение ширин колец источника и цели: грубое в тонкое целиком раздувает остаток
        wid = np.asarray(width, dtype=np.float32)[..., None]
        w_nb = width32[rings]
        w = np.minimum(w_nb, wid) / np.maximum(w_nb, wid)
        w *= bw
        w *= inside
        ramp *= w[..., None]                                          # один комплексный вес: поворот × доля × согласие × внутри
        return rings, spokes, ramp

    def _transport(self, F: np.ndarray, d, delta=None, rows=None, roll: float = 0.0) -> np.ndarray:
        """`F`, собранное после сдвига содержимого на `d` ⊕ `delta` ⊕ крена `roll`, — утверждение о том, что увидит сетчатка;
        `rows` — только эта полоса колец (лестница поворота), соседи из всего `F`."""
        if self.n == 0 or self._sig is None:
            return np.zeros_like(self.V if rows is None else self.V[rows[0]:rows[1]])   # пустому полю переносить нечего
        ring, spoke, rw = self._shift_map(d, delta, rows, roll)
        return (F[ring, spoke] * rw).sum(axis=-2)

    # ── ход мира, прочитанный из самого поля ────────────────────────────────────────────
    def flow(self, z, against=None, rows=None) -> tuple:
        """Поворот из биения во времени: `z` против `against` (голое поле, если не дано) по кольцам `rows` (все,
        если не даны) → ((δx, δy), уверенность). Сдвиг поворачивает фазу клетки на `k·(δx·cosθ − δy·sinθ)`,
        k = π/σ; восемь ориентаций дают обе неизвестные взвешенным МНК замкнутой формой (вес — модуль биения).
        Пустому полю — нуль."""
        if self.n == 0:
            return (0.0, 0.0), 0.0
        k = self._k()[:, None, None]
        if rows is None:
            b = np.asarray(z) * np.conj(self.V if against is None else against)
        else:
            lo, hi = rows
            zz = np.asarray(z)[lo:hi]
            ag = self.V[lo:hi] if against is None else (against if against.shape[0] == zz.shape[0] else against[lo:hi])
            b, k = zz * np.conj(ag), k[lo:hi]                    # перенос может быть уже одной полосой
        amp = np.abs(b)
        if not np.isfinite(amp).any() or amp.max() <= 1e-12:
            return (0.0, 0.0), 0.0
        ph = np.angle(b)
        a1 = np.broadcast_to(k * np.cos(self._theta), b.shape)
        a2 = np.broadcast_to(-k * np.sin(self._theta), b.shape)
        s11 = float((amp * a1 * a1).sum()); s12 = float((amp * a1 * a2).sum())
        s22 = float((amp * a2 * a2).sum())
        t1 = float((amp * a1 * ph).sum()); t2 = float((amp * a2 * ph).sum())
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-12:
            return (0.0, 0.0), 0.0
        dx = (t1 * s22 - t2 * s12) / det
        dy = (t2 * s11 - t1 * s12) / det
        # зажим шириной внешнего кольца — однозначность фазы: дальше ответ заворачивается
        lim = float(self._width[-1])
        return (float(np.clip(dx, -lim, lim)), float(np.clip(dy, -lim, lim))), float(amp.mean())

    def _radial(self, z, against) -> np.ndarray:
        """Ход вперёд на клетку (RINGS, SPOKES): остаток биения `z` против предсказания `against` вдоль её спицы —
        сдвиг δ по спице α поворачивает фазу на `k·δ·cos(α + θ)`, одна неизвестная на восемь ориентаций, тот же
        взвешенный МНК. Радиальный край радиального сдвига не несёт (апертура), и он ему не нужен."""
        b = np.asarray(z) * np.conj(against)
        amp, ph = np.abs(b), np.angle(b)
        k = self._k()[:, None, None]
        a = k * np.cos(self._alpha[None, :, None] + self._theta[None, None, :])
        num, den = (amp * a * ph).sum(2), (amp * a * a).sum(2)
        ok = den > 1e-12
        return np.where(ok, num / np.where(ok, den, 1.0), 0.0)

    def _window(self, z, start, roll: float = 0.0) -> tuple:
        """Поворот из окна вокруг приора — вершиной интерференции крупных колец. Приор (каналы тела или прошлый
        поворот) ставит центр окна: он вектор, а не точное число, и лестница от точки дочитала бы лишь часть промаха.
        Ширина окна — σ крупнейшей видимой клетки, шаг кандидатов — половина σ мельчайшей в той же ступени (оттуда
        лестница дочитывает без завёртки). Кольцо складывает биение своих клеток (радиальный ход по спицам гасит себя
        сам) и голосует фазой несущей в своей однозначности ±σ; вершина суммы — начало лестницы."""
        lo, hi = _LADDER[0]
        b = np.asarray(z)[lo:hi] * np.conj(self._transport(self.V, start, rows=(lo, hi), roll=roll))
        live = np.abs(b).sum(axis=(1, 2)) > 1e-12
        if not live.any():
            return start
        sig, k = self._sig[lo:hi], self._k()[lo:hi]
        step = 0.5 * float(sig[live].min())
        g = step * np.arange(-int(np.ceil(float(sig[live].max()) / step)), int(np.ceil(float(sig[live].max()) / step)) + 1)
        dx, dy = np.meshgrid(g, g, indexing="ij")
        # e^{−ik(dx·cosθ − dy·sinθ)} = e^{−ik·dx·cosθ}·e^{+ik·dy·sinθ}: экспоненты по осям порознь, сумма по ориентациям
        #   одним einsum — 2·G экспонент вместо G² на кольцо-ориентацию
        ex = b.sum(axis=1)[None] * np.exp(-1j * k[None, :, None] * g[:, None, None] * np.cos(self._theta)[None, None, :])
        ey = np.exp(1j * k[None, :, None] * g[:, None, None] * np.sin(self._theta)[None, None, :])
        e = np.real(np.einsum("iro,jro->ijr", ex, ey))                               # (кандидаты², кольца)
        vote = (np.hypot(dx, dy)[..., None] < sig[None, None, :]) & live[None, None, :]
        i, j = np.unravel_index(int(np.argmax((e * vote).sum(axis=2))), dx.shape)
        return (float(start[0] + g[i]), float(start[1] + g[j]))

    def motion(self, z, turn=None, roll: float = 0.0) -> tuple:
        """Ход мира за кадр, прочитанный остатком → (поворот (2,), радиальный ход на клетку (RINGS, SPOKES),
        уверенность). Приор поворота — поворот прошлого кадра или объявленный телом `turn`: поворот находится в
        окне приора (`_window`) и дочитывается лестницей полос от крупных клеток к мелким, каждая ступень против
        накопленного предсказания. Крен головы (`roll`) не читается — его объявляет тело (проприоцепция шеи), и перенос
        вращает содержимое на него при всяком кандидате. Радиальный ход — на клетку против предсказания поворота, без
        памяти."""
        if self.n == 0 or self._sig is None:
            return (0.0, 0.0), np.zeros(self.V.shape[:2]), 0.0
        rot = self._window(z, (-float(turn[0]), -float(turn[1])) if turn is not None else self._rot, roll)
        conf = 0.0
        for j, rows in enumerate(_LADDER):
            r, c = self.flow(z, self._transport(self.V, rot, rows=rows, roll=roll), rows)
            rot = (rot[0] + r[0], rot[1] + r[1])
            conf = c if j == 0 else conf
        # радиальный ход — одним чтением: дочитывание глубже σ ищет содержимое, а не ход, и объясняло бы
        #   переносом смену вещи
        return rot, self._radial(z, self._transport(self.V, rot, roll=roll)), conf

    # ── парные клетки — одно чтение пары на ход и дальность впереди ─────────
    def _pair(self, sight) -> "tuple | None":
        """Парные клетки взгляда: (маска (RINGS, SPOKES), дальность `f/|d|` в разносах глаз, эксцентриситет, спица) —
        или None, если пары нет. Диспаритет меньше полупикселя источника пара от нуля не отличает — такие клетки молчат."""
        if not sight.paired:
            return None
        d = np.abs(np.asarray(sight.disparity, dtype=float))
        ok = np.asarray(sight.seen, dtype=bool) & np.isfinite(d) & (d >= 0.5)   # полпикселя источника — предел пары
        if not ok.any():
            return None
        return (ok, float(sight.focal_px) / d[ok], np.broadcast_to(self._ecc[:, None], ok.shape)[ok],
                np.broadcast_to(self._alpha[None, :], ok.shape)[ok])

    def free_ahead(self, sight, h, bend: float = 0.0, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> tuple:
        """Свободная дальность впереди, разносов глаз: ближайшая парная клетка полосы тела, стоящая над дорогой, — и ДВЕ
        РУКИ от того же чтения: стоящее справа в полосе тянет левую руку, стоящее слева — правую, УГЛОМ ОБХОДА — на сколько
        повернуть курс, чтобы ось тела прошла клетку на полуширине полосы: `atan2(h − |y|, x)` (x — вперёд, y — вбок, разносов;
        рад). Угол — единица курса, которым руки и меряют акт; он спадает с дальностью как направление (1/x), а вплотную не
        больше прямого: ⊗ кривизна обходящей дуги `2·(h − |y|)/x²` (до 09-24) — дальнее стоящее просило курса меньше нужного
        (объезд поздно), ближнее взрывалось (живьём 09-24 −3.3 1/м на один тик: пара вплотную мигает). Пара антагонистов одной
        степени свободы: разность рук — отворот (муха: разбегание с одной стороны → поворот прочь), обе разом — стена впереди,
        дело педали. `bend` — кривизна дуги, которой тело намерено идти (1/разнос, вправо — плюс; копия намерения руля):
        полоса гнётся по ней, глаз смотрит В поворот, и вбок мерится от дуги —
        `y − bend·x²/2` (⊗ прямая полоса в повороте: стоящее на внутренней стороне входило в неё за секунду до удара).
        БОКА — то же чтение ВНЕ полосы: сильнейший угловой поток стоящего слева и справа от неё на единицу хода,
        `|y|/(x² + y²)` (1/разнос): так течёт по сетчатке стоящее сбоку у идущего тела (пчела в коридоре держит равными потоки
        боков — Srinivasan 1991), и ход в их соотношении сокращается; земля не стоит — её в боках нет. Мерено 09-23 на кольце
        учителя: баланс боков (левый минус правый к сумме) идёт с поворотом дороги, r +0.33, знак на правых изгибах 67%.
        ЛИНИИ ДОРОГИ — то же чтение по ВСЕЙ земле (пара не нужна: земля плоская по высоте глаза): энергия клетки вдоль
        прямой линии потока идущего тела в её точке земли (`cos 2·(линия моды − линия потока)`; линии, параллельные ходу, —
        разметка, кромка, край — идут по линиям потока, Lee & Lishman 1977; угол их сведения держит водителя на дороге — Beall &
        Loomis 1996) в ближней полосе (2…5 высот глаза вперёд, 0.2…3 вбок), с весом близости линии в квадрате, по сторонам.
        Мерено 09-23 на учителе со сносом ±1 м (`carla_offset_0922`): баланс линий отвечает сносу, r −0.45, медианы +0.69 · +0.34
        · −0.03 на −1 · 0 · +1 м (слева у полосы больше линий — равновесие правее её оси, ближе к кромке); ⊗ баланс боков по
        СТОЯЩЕМУ (дома за тротуаром): живьём с пустым левым боком тело уходило с дороги.
        → (дальность, тяга левой, тяга правой, поток левого бока, поток правого бока, линии слева, линии справа).
        Луч клетки (ось головы ⊕ её направление) на дальности `R = f/|d|` лежит в полосе, если вбок не дальше `h` и
        не выше `h` над глазом (`h` — высота глаза источника, разносов). Клетка под горизонтом на угол ψ стоит над
        дорогой на `h − R·sin ψ` и считается стоящей, когда это больше того, что глаз может спутать с дорогой: ширины
        клетки на этой дальности (`R·w`) ⊕ однозначности пары в дальности (`R²·σ_px·sin ψ / f`) — одного полупикселя
        мало, повторная текстура дороги в периферии читается ближе. Над горизонтом всё парное в полосе стоит.
        Дальность `inf` — в полосе ничего не стоит; `nan` — пары нет или полоса не задана (руки тогда молчат)."""
        if h is None or not h > 0.0 or self._sig is None:
            return float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ax, ay = cell_dirs(self._ecc, self._alpha, sight.gaze)         # направления клеток от оси головы
        ct, st = np.cos(float(tilt)), np.sin(float(tilt))              # голова наклонена к плечу — назад в систему тела
        ax, ay = ax * ct + ay * st, ay * ct - ax * st
        lines = self._lines(sight, ax + float(neck), float(nod) - ay, h)
        pr = self._pair(sight)
        if pr is None:
            return (float("nan"), 0.0, 0.0, 0.0, 0.0) + lines
        ok, R, _th, _al = pr
        phi = ax[ok] + float(neck)                                     # угол луча вправо — от оси ТЕЛА (голова стоит на шее)
        psi = float(nod) - ay[ok]                                      # …вниз (у сетки +y — вверх: `_grid.to_px`; кивок — вниз)
        x_all = R * np.cos(phi) * np.cos(psi)                          # вперёд
        y_all = R * np.sin(phi) - 0.5 * float(bend) * x_all * x_all    # вбок от дуги намерения, вправо — плюс
        wd = np.broadcast_to(self._width[:, None], ok.shape)[ok]
        spx = np.broadcast_to(np.maximum(np.asarray(sight.sigma_px, dtype=float), _SIGMA_MIN)[:, None], ok.shape)[ok]
        s = np.maximum(np.sin(psi), 0.0)
        up = h - R * s                                                  # над дорогой, разносов
        blur = R * wd + R * R * spx * s / max(float(sight.focal_px), 1e-9)
        stands = (up > blur) & (R * np.sin(psi) >= -h) & (x_all > 0.0)  # стоит, впереди, не выше глаза на его высоту
        lane = stands & (np.abs(y_all) <= h)
        side = stands & ~lane
        flow = np.abs(y_all[side]) / (x_all[side] ** 2 + y_all[side] ** 2)
        left = y_all[side] < 0.0
        flanks = (float(flow[left].max()) if left.any() else 0.0, float(flow[~left].max()) if (~left).any() else 0.0)
        if not lane.any():
            return (float("inf"), 0.0, 0.0) + flanks + lines
        y = y_all[lane]
        x = np.maximum(x_all[lane], 1e-9)
        pull = np.arctan2(h - np.abs(y), x)
        right = y >= 0.0
        return (float(R[lane].min()), float(pull[right].max()) if right.any() else 0.0,
                float(pull[~right].max()) if (~right).any() else 0.0) + flanks + lines

    def _lines(self, sight, phi, psi, h) -> tuple:
        """Линии дороги слева и справа (`free_ahead`): клетки земли ближней полосы — их точка на плоской земле по высоте глаза
        `h` (разносов), энергия мод вдоль прямой линии потока в этой точке (в кадре x вправо, y вниз: `(вбок, h)`), вес — близость
        линии в квадрате `1/вбок²`. → (левые, правые), 1/разнос²."""
        ground = psi > 0.0
        rg = np.where(ground, h / np.maximum(np.sin(psi), 1e-6), np.inf)
        fwd = rg * np.cos(psi) * np.cos(phi)
        side = rg * np.cos(psi) * np.sin(phi)
        near = (ground & (fwd >= NEAR_BAND[0] * h) & (fwd <= NEAR_BAND[1] * h) & (np.abs(side) >= 0.2 * h)
                & (np.abs(side) <= 3.0 * h))
        if not near.any():
            return 0.0, 0.0
        e = np.abs(np.asarray(sight.z)[near]).astype(float) ** 2      # (клетки, ориентации)
        y = side[near]
        n = np.hypot(y, h)
        dx, dy = y / n, h / n                                          # линия потока прямого хода в точке земли
        th = self._theta
        c2 = 2.0 * ((-np.sin(th))[None, :] * dx[:, None] + np.cos(th)[None, :] * dy[:, None]) ** 2 - 1.0
        w = np.maximum((e * c2).sum(axis=1), 0.0) / (y * y)
        return float(w[y < 0.0].sum()), float(w[y > 0.0].sum())

    # ── ход тела вперёд — как у пчелы: радиальный ход ⊕ дальность, заработанная парой ─────────
    def advance(self, sight, rot, reach=None, roll: float = 0.0) -> float:
        """Ход тела вперёд за этот кадр, разносов его глаз, — вершиной ландшафта. Кандидат хода `a` везёт поле тем же
        законом сбора, что ход мира: до шага содержимое парной клетки было на её спице ближе к оси —
        `atan2(R·sinθ, R·cosθ + a)` при дальности пары `R = f/|d|`; голос клетки — согласие её вида с предсказанием
        поля при этом кандидате (косинус мод при её энергии: судит фаза, не громкость). Ландшафт спрашивает популяция
        ходов по охвату `reach` (сколько тело может пройти за шаг), густо у нуля, и тело оседает к вершине от её пика;
        приора и калитки нет. Метров здесь нет — путь из разносов делает тело. `nan` — парных клеток меньше кольца или
        охват не дан. Отвергнутые формы — `planning/rejected.md`."""
        pr = self._pair(sight)
        if pr is None or self._sig is None or reach is None or not reach > 0.0:
            return float("nan")
        ok, R, th, al = pr                                                        # дальность — разносов глаз
        if ok.sum() < self.V.shape[1]:
            return float("nan")
        zc = np.asarray(sight.z, dtype=np.complex64)[ok]                          # (клетки, ориентации)
        wd = np.broadcast_to(self._width[:, None], ok.shape)[ok]
        ys, xs = R * np.sin(th), R * np.cos(th)
        al = al - float(roll)                                                     # крен головы вращает содержимое

        def land(a):
            # ландшафт скошен сбором: пик стоит на +0.30 разноса за шаг ОДНОРОДНО по скоростям и поворотам (мерено 09-16,
            #   3174 кадра: +0.34 · +0.24 · +0.31 по полосам скорости, 1.06…1.16 по поворотам) — уровень пути 1.10, который
            #   судья не судит (абсолют несёт масштаб оценщика). ⊗ Сравнение в обе стороны (⊕ вид, перенесённый назад к
            #   полю) снимало уровень до 1.03, но вносило зависимость от скорости: +0.24 разноса на 3…5 м/с против +0.04
            #   на 7…9 — судья ③ хуже, `vision_memory` 5/6 → 3/6. Отношение важнее абсолюта.
            src = np.arctan2(ys[None, :], xs[None, :] + a[:, None])               # где было содержимое до шага
            ring, spoke, rw = self._gather_at(src * np.cos(al) - float(rot[0]), src * np.sin(al) - float(rot[1]), wd)
            P = (self.V[ring, spoke] * rw).sum(axis=-2)                             # (канд., клетки, ор.)
            agree = np.real((zc[None] * np.conj(P)).sum(axis=2))
            return (agree / np.maximum(np.sqrt((np.abs(P) ** 2).sum(axis=2)), 1e-12)).sum(axis=1)

        q = float(reach) * np.linspace(0.0, 1.0, _LAND_N + 1) ** 2               # популяция: густо у нуля, реже к охвату
        grid = np.concatenate((-q[:0:-1], q))
        return settle_vertex(land, grid, land(grid), _LAND_TOL)                    # от пика популяции — оседанием

    # ── остаток при взгляде — одна арифметика на шаг мира и на чтение фиксацией ─────────
    def _residual(self, sight, P):
        z = np.asarray(sight.z, dtype=np.complex64)
        seen = np.asarray(sight.seen, dtype=bool)
        E = (z - P).astype(np.complex64)                       # остаток — то, чего предсказание не объяснило
        # доля остатка — относительно самого измерения `|z − P| / |z|`: относительно суммы обоих новизна занижена
        # по построению (два несвязанных поля дают ≈ 0.7), а когерентность у восьми ориентаций даёт ≈ 1/√8 и
        # случайным векторам. Своё предсказание даёт 0, чужое ≥ 1 зажимается в единицу, пустое — ровно 1.
        zz = np.abs(z).sum(axis=2)
        mu = np.clip(np.abs(E).sum(axis=2) / np.maximum(zz, 1e-12), 0.0, 1.0)
        mu = np.where(zz > 1e-9, mu, 1.0)
        A = np.where(seen[:, :, None], P + mu[:, :, None] * E, P).astype(np.complex64)
        # неожиданность безразмерна энергией вида (иначе зависела бы от контраста кадра); 1.0 — «предсказание
        # бесполезно». Доля мира — по телесному углу клетки, не по счёту: треть клеток лежит в фовее, которую
        # всякий поворот шире её заменяет целиком, и счёт по клеткам мерил бы поворот, а не мир.
        a = self._area[:, None] * seen
        tot = float(a.sum())
        return {"E": E, "A": A, "mu": mu,
                "explained": float(1.0 - (mu * a).sum() / tot) if tot > 0.0 else 0.0,
                "surprise": (float((np.abs(E).sum(axis=2) * a).sum()
                                   / max(float((np.abs(z).sum(axis=2) * a).sum()), 1e-12))
                             if tot > 0.0 else 0.0)}

    def step(self, sight, turn=None, reach=None, lane=None, dt: float = 0.0, bend: float = 0.0,
             neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0, roll: float = 0.0) -> dict:
        """Шаг мира, раз на кадр прямым взглядом: прочесть ход мира остатком → перенести → сравнить → толкнуть
        остатком → отдать наверх необъяснённое. Метки осмотра едут с миром и тают, где мир снова удивил, и тают
        временем (`IOR_TAU_S`); прочитанный поворот — приор следующего чтения.

        `turn` — собственный поворот головы за кадр, рад, если тело его объявило (входит приором; без него приор —
        ход прошлого кадра). `reach` — сколько тело может пройти за кадр, разносов глаз (охват `advance`). `lane` —
        высота глаза источника, разносов (полоса `free_ahead`), `bend` — кривизна намерения руля, 1/разнос (полоса
        гнётся по ней), `neck` — где голова стоит на теле, рад (полоса тела спрашивается от оси ТЕЛА), `tilt` — насколько
        голова наклонена к плечу, рад, `nod` — насколько кивнута (подбородок вниз — плюс), рад, `roll` — насколько она наклонилась за этот шаг (содержимое вращается на него: приор
        крена — проприоцепция шеи, не чтение). `dt` — секунд мира с прошлого шага (0 — у источника
        без часов метки временем не тают). → {`shift` — прочитанный поворот; `act_residual` —
        сколько лестница дочитала сверх объявленного `turn` (None без него); `explained` — доля объяснённого;
        `surprise` — величина необъяснённого; `advance` — ход тела за кадр, разносов; `free` — свободная дальность
        впереди, разносов; `pull` — тяги левой и правой руки, углом обхода, рад (`free_ahead`); `flanks` — сильнейший угловой поток
        стоящего слева и справа от полосы на единицу хода, 1/разнос (`free_ahead`); `lines` — линии дороги слева и справа
        (`_lines`); `around` — обычная (медианная)
        дальность того, что видит пара, разносов (`nan` без пары): знаменатель потока сцены}."""
        self._map = {}                                              # кэш карты переноса — на кадр: между кадрами ключи не повторяются
        z = np.asarray(sight.z, dtype=np.complex64)
        self._take_sig(sight)
        self._g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        # собственный поворот — сдвиг содержимого с обратным знаком (голова правее — мир на сетчатке левее);
        #   `motion` читает сдвиг содержимого
        rot, delta, _conf = self.motion(z, turn, roll)
        moved = self.advance(sight, rot, reach, roll) if self.n else float("nan")
        free, pull_l, pull_r, side_l, side_r, line_l, line_r = self.free_ahead(sight, lane, bend, neck, tilt, nod)
        pr = self._pair(sight)
        around = float(np.median(pr[1])) if pr is not None else float("nan")   # обычная дальность видимого парой, разносов
        act_res = (float(np.hypot(rot[0] + float(turn[0]), rot[1] + float(turn[1])))
                   if turn is not None and self.n else None)
        P = self._transport(self.V, rot, delta, roll=roll)
        r = self._residual(sight, P)
        self._P0 = P
        self.V = r["A"]
        self.n += 1
        self._rot, self._d0, self._roll = rot, delta, float(roll)
        # метки осмотра едут с содержимым своим местным ходом, тают там, где мир снова удивил, и тают временем —
        #   торможение возврата у зверя держится секунды, не пока мир не удивит
        if self.acts:
            a = np.asarray(self.acts, dtype=float)
            a[:, :2] += self.shift_at(a[:, :2])
            rr, ss = self._cells(a[:, :2])
            a[:, 2] *= (1.0 - np.asarray(r["mu"], dtype=float)[rr, ss]) * float(np.exp(-max(0.0, float(dt)) / IOR_TAU_S))
            for m, row in zip(self.acts, a.tolist()):            # метка — тот же предмет: едет и тает на месте
                m[:] = row
            self.acts = [m for m in self.acts if m[2] > 1e-2]     # учёт, не физика: истаявшее не хранится
        self._mu0 = r["mu"]
        self._E0 = r["E"]
        return {"shift": rot, "act_residual": act_res,
                "explained": r["explained"], "surprise": r["surprise"], "advance": moved,
                "free": free, "pull": (pull_l, pull_r), "flanks": (side_l, side_r), "lines": (line_l, line_r),
                "around": around}

    # ── осмотренное: торможение возврата как память об акте ─────────────────────────────
    def inspect(self, gaze) -> None:
        """Фиксация метит своё направление осмотренным — в координатах акта (система головы), шириной фовеи, а не
        полем на клетках: в периферии клетки шире метки."""
        self.acts.append([float(gaze[0]), float(gaze[1]), 1.0])

    def _cells(self, dirs) -> tuple:
        """Клетки головы, держащие направления `dirs` (k × 2, рад) → (кольца, спицы)."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        ex, ey = a[:, 0] - self._g0[0], a[:, 1] - self._g0[1]
        ring = np.abs(np.hypot(ex, ey)[:, None] - self._ecc[None, :]).argmin(axis=1)
        spoke = np.abs((((np.arctan2(ey, ex) % TWO_PI)[:, None] - self._alpha[None, :] + np.pi) % TWO_PI)
                       - np.pi).argmin(axis=1)
        return ring, spoke

    def shift_at(self, dirs) -> np.ndarray:
        """Ход мира последнего шага в направлениях `dirs` (k × 2, рад, система головы) → (k × 2): поворот ⊕
        радиальный ход клетки, что держит направление. Им едут метки осмотра и файлы вещей (`adapters/thing_field`)."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        out = np.zeros_like(a)
        out[:, 0] += self._rot[0]
        out[:, 1] += self._rot[1]
        if self._roll != 0.0:                                          # крен головы вращает содержимое вокруг её оси
            cr, sr = np.cos(self._roll), np.sin(self._roll)
            out[:, 0] += a[:, 0] * (cr - 1.0) - a[:, 1] * sr
            out[:, 1] += a[:, 0] * sr + a[:, 1] * (cr - 1.0)
        if self._d0 is not None and a.shape[0]:
            ring, spoke = self._cells(a)
            d = self._d0[ring, spoke]
            out[:, 0] += d * np.cos(self._alpha[spoke])
            out[:, 1] += d * np.sin(self._alpha[spoke])
        return out

    def unexplained_at(self, dirs) -> np.ndarray:
        """Доля необъяснённого последнего шага мира в направлениях `dirs` (k × 2, рад) — у клетки, что держит
        направление (так тают метки осмотра и файлы вещей). До первого шага — единица."""
        a = np.asarray(dirs, dtype=float).reshape(-1, 2)
        if self._mu0 is None or a.shape[0] == 0:
            return np.ones(a.shape[0])
        ring, spoke = self._cells(a)
        return np.asarray(self._mu0, dtype=float)[ring, spoke]

    def inspected(self, sight, spare=None) -> np.ndarray:
        """(RINGS, SPOKES) — доля направления каждой клетки этого взгляда, уже накрытая осмотром: след акта на всём,
        что легло в его фовеальную полосу (`_BAND_EDGES` — разметка самой сетчатки), и ничего вне её; сумма по актам,
        зажатая единицей. `spare` — направление идущей фиксации (система головы, рад): метки в фовеальной полосе
        вокруг него не в счёт — торможение тормозит возврат, а не взгляд, который ещё стоит (иначе в потоке фиксация
        сбрасывала бы себя с вещи на следующем кадре)."""
        if not self.acts:
            return np.zeros(self.V.shape[:2], dtype=np.float32)
        a = np.asarray(self.acts, dtype=float)
        if spare is not None:
            a = a[np.hypot(a[:, 0] - float(spare[0]), a[:, 1] - float(spare[1])) > self._fovea]
            if a.shape[0] == 0:
                return np.zeros(self.V.shape[:2], dtype=np.float32)
        cx, cy = cell_dirs(self._ecc, self._alpha, sight.gaze)
        d = np.hypot(cx[..., None] - a[None, None, :, 0], cy[..., None] - a[None, None, :, 1])
        f = (a[None, None, :, 2] * (d <= self._fovea)).sum(axis=2)
        return np.minimum(f, 1.0).astype(np.float32)

    def landscape(self, sight, spare=None, want=None) -> np.ndarray:
        """Ландшафт саккады при этом взгляде — что манит фовею: остаток (чего поле здесь не объяснило) ⊕ энергия
        клетки как есть (что фовея досмотрит: тонкого остатка грубая клетка знать не может) ⊕ остаток против ПАМЯТИ
        (`want` — ожидаемая раскладка периферии, средний вид места впереди: где нынешняя раскладка расходится с
        ожидаемой, там мир меняется в место, и туда тянет; ожидание входит предсказанием в тех же единицах энергии,
        а не множителем на ландшафт), без осмотренного; безразмерно энергией вида. Остаток берётся у шага мира:
        ландшафт читают тем же прямым взглядом, каким поле шагнуло, и одного остатка мало — впитанный шагом взгляд
        объяснён весь, и взгляду некуда было бы уйти."""
        z = np.asarray(sight.z)
        seen = np.asarray(sight.seen, dtype=bool)
        E = self._E0
        sal = np.where(seen, np.abs(E).sum(axis=2) + np.abs(z).sum(axis=2), 0.0)
        if want is not None:
            # раскладка места — периферия прямого взгляда (внешняя треть колец, `PlaceFloor._scene_layout`): модули мод
            #   единичным вектором; ожидание отдаёт такой же; остаток против него — в энергии этих клеток
            lo = _BAND_EDGES[2]
            a = np.abs(z[lo:]).ravel()
            g = a.size
            w = np.asarray(want, dtype=float).ravel()[:g]
            na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
            if na > 1e-9 and nw > 1e-9 and w.size == g:
                mem = (na * np.abs(a / na - w / nw)).reshape(z.shape[0] - lo, z.shape[1], z.shape[2]).sum(axis=2)
                sal[lo:] += np.where(seen[lo:], mem, 0.0)
        e = float(np.abs(z).sum(axis=2)[seen].mean()) if seen.any() else 0.0
        if e <= 1e-12:
            return np.zeros_like(sal)
        return (sal / e) * (1.0 - self.inspected(sight, spare))
