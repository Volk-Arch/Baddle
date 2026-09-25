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

import math

import cv2
import numpy as np

from adapters.eye import ORIENTS, TWO_PI, _BAND_EDGES, _SIGMA_MIN, _torch, cell_dirs, default_eye
from core.primitives import settle_vertex
from core.suppression_posterior import HALF_SATURATED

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
#: БЛИЖНИЙ ПОЯС, где тело читает линии дороги (`Ground.read`): вперёд, высот глаза, — ближняя точка водителя (Land & Horwood 1995:
#:   ближняя дорога держит положение); его середина — та даль, на которой центровка просит курс (`Wheel._senses`)
NEAR_BAND = (2.0, 5.0)


class _Layer:
    """Слой земли поля: сумма и число взглядов на клетку сетки (вперёд · вбок, высот глаза) — среднее того, что там видели."""

    def __init__(self, fwd, side):
        (self.x0, x1, self.dx), (ym, self.dy) = fwd, side
        self.y0 = -ym
        self.nx, self.ny = int(round((x1 - self.x0) / self.dx)), int(round(2.0 * ym / self.dy))
        self.sum = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.n = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.x = (self.x0 + (np.arange(self.nx) + 0.5) * self.dx)[:, None]      # центры клеток: вперёд (столбец) …
        self.y = (self.y0 + (np.arange(self.ny) + 0.5) * self.dy)[None, :]      # … и вбок (строка), вправо — плюс

    def carry(self, path: float, turn: float) -> None:
        """Тело прошло `path` высот глаза и повернуло на `turn` рад (вправо — плюс): клетка берёт то, что лежало там, где её
        место было до шага, — `(path, 0) + поворот(turn)·(x, y)`; пришедшее из-за края сетки — невиданное."""
        if path == 0.0 and turn == 0.0:
            return
        c, s = math.cos(turn), math.sin(turn)
        xc, yc = self.x0 + 0.5 * self.dx, self.y0 + 0.5 * self.dy               # центр первой клетки
        m = np.array([[c, self.dx / self.dy * s, (xc * s + yc * c - self.y0) / self.dy - 0.5],
                      [-self.dy / self.dx * s, c, (path + xc * c - yc * s - self.x0) / self.dx - 0.5]], dtype=np.float64)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        self.sum = cv2.warpAffine(self.sum, m, (self.ny, self.nx), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.n = cv2.warpAffine(self.n, m, (self.ny, self.nx), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def see(self, x, y, value, total: bool) -> None:
        """Взгляд этого кадра: точки (вперёд, вбок, высот глаза) и что в них увидено → каждой видевшей клетке один взгляд —
        сумма её точек кадра (`total`: сколько увидели все клетки сетчатки, что на неё смотрят, — где сетчатка гуще, там
        видно больше) или их среднее (доля: стоит ли)."""
        v = np.floor((np.asarray(x) - self.x0) / self.dx).astype(np.int64)
        u = np.floor((np.asarray(y) - self.y0) / self.dy).astype(np.int64)
        ok = (v >= 0) & (v < self.nx) & (u >= 0) & (u < self.ny)
        if not ok.any():
            return
        at = v[ok] * self.ny + u[ok]
        got = np.bincount(at, weights=np.asarray(value, dtype=float)[ok], minlength=self.nx * self.ny).reshape(self.nx, self.ny)
        k = np.bincount(at, minlength=self.nx * self.ny).reshape(self.nx, self.ny)
        seen = k > 0
        self.sum[seen] += got[seen] if total else got[seen] / k[seen]
        self.n[seen] += 1.0

    def relax(self, keep) -> None:
        """Невиданное отпускается: взгляды клетки стекают долей `keep` за шаг (число или на клетку)."""
        self.sum *= np.asarray(keep, dtype=np.float32)
        self.n *= np.asarray(keep, dtype=np.float32)

    def mean(self) -> np.ndarray:
        return np.where(self.n > 0.0, self.sum / np.maximum(self.n, 1e-9), 0.0)


class Ground:
    """ЗЕМЛЯ ПОЛЯ — что лежит и стоит впереди, в системе ТЕЛА, в высотах глаза (вперёд · вбок): держимое, а не чтение кадра
    (Игорь 09-25: «брать с сырого кадра неправильно — мы сводим в стоячее поле, и только оно доступно»). Тело прошло и
    повернуло — неподвижный мир уехал назад и повернулся: земля переносится своим ходом (`carry`: путь ⊕ поворот каналов), а
    увиденное ложится в свои клетки — линии дороги с тонкого пути (форма, `InnerEye.seen_lines`), стоящее и дорога с пары
    (дальность, `InnerEye.seen_stands`), и сколько сетчатки пары смотрело в клетку (`seen` — вес её дальности в потоке сцены).
    Клетка держит СРЕДНЕЕ того, что о ней видели, и взгляды стекают по времени (`relax`) —
    релаксация поля: «поле отпускает, когда давление ушло, — по времени» (`docs/wave-operations.ru.md` §9). Линии — за МИГ:
    ближний пояс виден каждый кадр, вспышка одного взгляда тонет в соседних, переменившееся видно через миг. Стоящее — за
    время, за которое тело своим ходом дошло бы до него (время до касания, Lee 1976): далёкое держится, пока до него далеко, и
    подтверждается по мере подхода, ближнее отпускается быстро (но его и видно каждый кадр); быстрее мига — никогда. Тело
    читает только её (`read`). СВОЯ ДЛИНА ТЕЛА — НЕ МИР: в своей полосе ближе своего переда (`front`, закон источника `nose`)
    лежит само тело — свой капот пара видит стоящим, — и туда земля не берёт ничего; перенесённое ходом за перёд отпускается: тело
    прошло сквозь него без удара — его там не было.
    ⊗ Чувства из сырого кадра (до 09-25): дальность до стоящего скакала в 2…3.7 раза за тик, тяги рук вспыхивали на тик-два,
    линии блуждали в 0.2…3 раза — и у учителя; ноги меняли газ на тормоз в 18…32% тиков, руки строчили 108 актов в минуту.
    ⊗ Земля без своей длины (prereg12, 09-25 живьём): ложное стоящее у капота и стоящее, идущее вместе с телом, земля
    переносила ходом внутрь тела — у учителя на 10% тиков «свободно» 0.28…0.65 м при переде 1.1 м, норма набегания вышла
    4.7·10⁹ 1/с, норма тяги — у угла 1.4 рад, и ноги своего тела перестали видеть то, что впереди (18 ударов о машины за 120 с)."""

    #: сетка слоя: (вперёд от, до, шаг), (вбок до, шаг) — высот глаза; линиям — ближний пояс с запасом, стоящему — даль пары
    LINES = ((0.0, 6.0, 0.1), (3.5, 0.1))
    STANDS = ((0.0, 40.0, 0.25), (8.0, 0.25))

    def __init__(self):
        self.lines = _Layer(*Ground.LINES)
        self.stands = _Layer(*Ground.STANDS)
        self.seen = _Layer(*Ground.STANDS)                        # сколько клеток сетчатки пары смотрело сюда за взгляд
        self.front = 0.0                                          # где перёд тела, высот глаза вперёд от глаза: ближе — само тело

    def carry(self, path: float, turn: float, step: float, moment: float, pace: "float | None", front: float) -> None:
        """Шаг тела: прошло `path` высот глаза и повернуло на `turn` рад (вправо — плюс) за `step` секунд; взгляды стекают — у
        линий за миг `moment` (с), у стоящего — за время, за которое тело своим ходом `pace` (высот глаза в секунду; не прожит
        — миг) дошло бы до клетки, но не быстрее мига. `front` — где у тела перёд, высот глаза (0 — источник его не объявил):
        стоящее, перенесённое в своей полосе ближе переда, отпускается — тело прошло сквозь него без удара."""
        self.lines.relax(math.exp(-step / moment))
        st = self.stands
        reach = np.hypot(st.x, st.y) / float(pace) if pace else 0.0
        keep = np.exp(-step / np.maximum(moment, reach))
        for layer in (self.stands, self.seen):
            layer.relax(keep)
        for layer in (self.lines, self.stands, self.seen):
            layer.carry(path, turn)
        self.front = float(front)
        body = (st.x < self.front) & (np.abs(st.y) <= 1.0)
        for layer in (self.stands, self.seen):
            layer.sum[body] = 0.0
            layer.n[body] = 0.0

    def see_stands(self, x, y, stands) -> None:
        """Взгляд пары этого кадра — в стоящее земли (среднее: стоит ли) и в то, сколько сетчатки туда смотрело (сумма клеток);
        ближе переда в своей полосе — само тело, не мир."""
        x, y = np.asarray(x), np.asarray(y)
        world = ~((x < self.front) & (np.abs(y) <= 1.0))
        self.stands.see(x[world], y[world], np.asarray(stands, dtype=float)[world], total=False)
        self.seen.see(x[world], y[world], np.ones(int(world.sum())), total=True)

    def read(self, bend: float = 0.0) -> tuple:
        """Чувства тела из земли → (линии слева, линии справа — энергия вдоль хода в ближнем поясе, 2…5 высот глаза вперёд и
        0.2…3 вбок, с весом близости в квадрате, 1/высота²; свободная дальность до стоящего в полосе, высот глаза — `inf`
        чисто, `nan` пара ещё не видела; тяга левой и правой руки — углом обхода, рад: стоящее справа в полосе тянет левую руку,
        стоящее слева — правую, `atan2(1 − |y|, x)`: на сколько повернуть курс, чтобы ось тела прошла его на полуширине полосы;
        поток левого и правого бока — сильнейший угловой поток стоящего вне полосы на единицу хода, `|y|/(x² + y²)`, 1/высота:
        так течёт по сетчатке стоящее сбоку у идущего тела, Srinivasan 1991; близость того, что видит пара, — средняя обратная
        дальность земли, взвешенная тем, сколько сетчатки туда смотрело (`seen`), 1/высота: ход на неё — поток сцены, каким
        его видит сетчатка, — `nan`, пока пара не видела ничего). Полоса — ±1 высота глаза вбок от дуги намерения `bend`
        (1/высота глаза, копия намерения руля): `y − bend·x²/2`. Стоит там, где это видели не реже половины взглядов и хотя бы
        на пол-взгляда за последний миг."""
        la = self.lines
        band = ((la.n > 0.0) & (la.x >= NEAR_BAND[0]) & (la.x <= NEAR_BAND[1]) & (np.abs(la.y) >= 0.2)
                & (np.abs(la.y) <= 3.0))
        w = la.mean() / (la.y * la.y)
        line_l, line_r = float(w[band & (la.y < 0.0)].sum()), float(w[band & (la.y > 0.0)].sum())
        st = self.stands
        if not (st.n > 0.0).any():
            return line_l, line_r, float("nan"), 0.0, 0.0, 0.0, 0.0, float("nan")
        x = np.broadcast_to(st.x, st.n.shape)
        y = st.y - 0.5 * float(bend) * st.x * st.x                               # вбок от дуги намерения
        pts = self.seen.sum
        near = float((pts / np.hypot(x, st.y)).sum() / pts.sum()) if pts.sum() > 0.0 else float("nan")
        stands = (st.sum >= HALF_SATURATED) & (st.mean() >= HALF_SATURATED)
        lane, side = stands & (np.abs(y) <= 1.0), stands & (np.abs(y) > 1.0)
        flow = np.where(side, np.abs(y) / (x * x + y * y), 0.0)
        flanks = (float(flow[y < 0.0].max(initial=0.0)), float(flow[y > 0.0].max(initial=0.0)))
        if not lane.any():
            return (line_l, line_r, float("inf"), 0.0, 0.0) + flanks + (near,)
        pull = np.where(lane, np.arctan2(1.0 - np.abs(y), x), 0.0)
        free = float(np.hypot(x, st.y)[lane].min())
        return ((line_l, line_r, free, float(pull[y >= 0.0].max(initial=0.0)), float(pull[y < 0.0].max(initial=0.0)))
                + flanks + (near,))



class InnerEye:
    """Стоячее поле мод в системе головы. Клетки те же, что у сетчатки при прямом взгляде, — второй разметки
    нет; фиксация читает поле своей сеткой через ту же карту сбора."""

    __slots__ = ("eye", "_Vd", "_Vh", "n", "_ecc", "_alpha", "_width", "_theta", "_map", "_sig",
                 "_fovea", "acts", "_mu0", "_E0", "_g0", "_rot", "_roll", "_d0", "_area", "_P0", "_f32", "_k32", "_kd", "_geo",
                 "ground")

    def __init__(self, eye=None):
        torch, dev = _torch()
        self.eye = eye if eye is not None else default_eye()
        r, sp = self.eye.rings, self.eye.spokes
        # ПОЛЕ ЖИВЁТ НА УСТРОЙСТВЕ (Игорь 09-25: «загрузить поле на видеокарту и обновлять его, а не считать постоянно»):
        #   держимое — там между кадрами; хосту — его зеркала для читателей (`V`, `_mu0`, `_E0`, `_d0`)
        self._Vd = torch.zeros((r, sp, ORIENTS), dtype=torch.complex64, device=dev)   # что поле держит = предсказание
        self._Vh = None                                           # зеркало держимого на хосте — по требованию читателя
        self.n = 0                                                # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye._alpha, dtype=float)
        self._width = np.diff(np.asarray(self.eye._ang[1], dtype=float))
        _edge = np.asarray(self.eye._ang[1], dtype=float)
        self._area = 2.0 * np.pi * (np.cos(_edge[:-1]) - np.cos(_edge[1:])) / float(sp)   # телесный угол клетки
        self._theta = np.asarray(self.eye._theta, dtype=float)
        # геометрия поля в float32 — раз при рождении, на устройстве; сбор считает в ней
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
        self._f32 = (f32(self._ecc), f32(np.cos(self._alpha)), f32(np.sin(self._alpha)), f32(self._width),
                     f32(np.cos(self._theta)), f32(np.sin(self._theta)))
        self._geo = {"alpha": f32(self._alpha), "theta": f32(self._theta), "area": f32(self._area)}
        self._k32 = None                                          # несущая колец в float32 — с первого взгляда
        self._kd = None                                           # она же — чтению хода (float32, на устройстве)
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
        self.ground = Ground()                                    # земля поля: что лежит и стоит впереди, в системе тела

    @property
    def V(self) -> np.ndarray:
        """Держимое поля на хосте — зеркало того, что живёт на устройстве (читателям и приборам)."""
        if self._Vh is None:
            self._Vh = self._Vd.cpu().numpy()
        return self._Vh

    @V.setter
    def V(self, value) -> None:
        torch, dev = _torch()
        self._Vd = (value.to(dev) if isinstance(value, torch.Tensor)
                    else torch.as_tensor(np.asarray(value, dtype=np.complex64), device=dev))
        self._Vh = None

    # ── несущая клетки — у глаза, а не из ширины кольца ───────────
    def _take_sig(self, sight) -> None:
        """Взять σ каждого кольца на этом источнике, рад: несущая клетки — `π/σ` её габора (`Eye._kernels`), и σ
        задаёт глаз на источнике (в фовее её зажимает пиксель, `_SIGMA_MIN`), а не ширина кольца. Смена σ
        сбрасывает карту переноса."""
        sig = np.arctan(np.asarray(sight.sigma_px, dtype=float) / max(float(sight.focal_px), 1e-9))
        if self._sig is None or sig.shape != self._sig.shape or not np.allclose(sig, self._sig):
            torch, dev = _torch()
            self._sig = sig
            self._k32 = torch.as_tensor(self._k().astype(np.float32), device=dev)
            self._kd = self._k32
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
        torch, dev = _torch()
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        # точка источника — в двойной точности (сбор сам переводит её во float32): держимое копит ошибку точки шаг за шагом
        ex = torch.as_tensor(self._ecc[lo:hi], dtype=torch.float64, device=dev)
        al = torch.as_tensor(self._alpha, dtype=torch.float64, device=dev) - float(roll)
        ca, sa = torch.cos(al)[None, :], torch.sin(al)[None, :]
        sx, sy = ex[:, None] * ca - float(d[0]), ex[:, None] * sa - float(d[1])
        if delta is not None:
            sx, sy = sx - delta * ca, sy - delta * sa
        out = self._gather_at(sx, sy, self._f32[3][lo:hi, None])
        if key is not None:
            self._map[key] = out                                 # карта живёт кадр: `step` её сбрасывает
        return out

    def _gather_at(self, sx, sy, width):
        """Источник точки (`sx`, `sy`), рад, для клетки-цели ширины `width`: четыре соседние клетки вокруг точки (два
        кольца × две спицы) → (кольца (…, 4), спицы (…, 4), комплексный вес (…, 4, ORIENTS)); потребитель складывает по
        оси соседей. Вес — поворот несущей соседа к той же точке × билинейная доля × согласие масштабов × внутри поля:
        так едут и несущая, и огибающая (одна ближайшая клетка несла бы только несущую). Один закон для карты хода
        мира (`_shift_map`) и кандидатов хода тела (`advance`)."""
        # на устройстве, float32: все точки сбора разом; прибор, спросивший хостом, получает хост
        torch, dev = _torch()
        host = isinstance(sx, np.ndarray)
        ex, cos_al, sin_al, width32, cos_th, sin_th = self._f32
        sx = torch.as_tensor(sx, dtype=torch.float32, device=dev)
        sy = torch.as_tensor(sy, dtype=torch.float32, device=dev)
        ecc_s = torch.hypot(sx, sy)
        ang_s = torch.remainder(torch.atan2(sy, sx), TWO_PI)
        n_r, n_s = int(ex.numel()), int(cos_al.numel())
        r_lo = torch.clamp(torch.searchsorted(ex, ecc_s.contiguous(), right=True) - 1, 0, n_r - 1)
        r_hi = torch.clamp(r_lo + 1, max=n_r - 1)
        e_lo, e_hi = ex[r_lo], ex[r_hi]
        span = e_hi - e_lo
        t_r = torch.clamp((ecc_s - e_lo) / torch.clamp(span, min=1e-12), 0.0, 1.0) * (span > 0)
        f = ang_s * (n_s / TWO_PI)                                    # спицы равномерны от нуля
        fl = torch.floor(f)
        s_lo = torch.remainder(fl.long(), n_s)
        s_hi = torch.remainder(s_lo + 1, n_s)
        t_a = f - fl
        u_r, u_a = 1.0 - t_r, 1.0 - t_a
        rings = torch.stack([r_lo, r_lo, r_hi, r_hi], dim=-1)
        spokes = torch.stack([s_lo, s_hi, s_lo, s_hi], dim=-1)
        bw = torch.stack([u_r * u_a, u_r * t_a, t_r * u_a, t_r * t_a], dim=-1)
        inside = (ecc_s <= ex[-1])[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * cos_al[spokes]                    # промах точки мимо центра каждого соседа
        dy = sy[..., None] - e_nb * sin_al[spokes]
        # поправка фазы несущей источника (закон измерен): `k·(−ε_x·cosθ + ε_y·sinθ)`, k = π/σ источника; знак по x
        # обратен наивному (сбор «откуда берёт» переворачивает разности), по y прямой (ядро считает y вниз, поле — вверх)
        k = self._k32[rings][..., None]
        phase = k * (dy[..., None] * sin_th - dx[..., None] * cos_th)
        # вес по согласию масштабов — отношение ширин колец источника и цели: грубое в тонкое целиком раздувает остаток
        wid = torch.as_tensor(width, dtype=torch.float32, device=dev)[..., None]
        w_nb = width32[rings]
        w = torch.minimum(w_nb, wid) / torch.maximum(w_nb, wid) * bw * inside
        ramp = torch.polar(w[..., None].expand_as(phase).contiguous(), phase)   # поворот × доля × согласие × внутри
        if host:
            return rings.cpu().numpy(), spokes.cpu().numpy(), ramp.cpu().numpy()
        return rings, spokes, ramp

    def _transport(self, F: np.ndarray, d, delta=None, rows=None, roll: float = 0.0) -> np.ndarray:
        """`F`, собранное после сдвига содержимого на `d` ⊕ `delta` ⊕ крена `roll`, — утверждение о том, что увидит сетчатка;
        `rows` — только эта полоса колец (лестница поворота), соседи из всего `F`."""
        torch, dev = _torch()
        host = isinstance(F, np.ndarray)                          # прибор спрашивает хостом — хостом и ответ
        Fd = torch.as_tensor(F, device=dev) if host else F
        if delta is not None and isinstance(delta, np.ndarray):
            delta = torch.as_tensor(delta.astype(np.float32), device=dev)
        if self.n == 0 or self._sig is None:
            out = torch.zeros_like(Fd if rows is None else Fd[rows[0]:rows[1]])      # пустому полю переносить нечего
        else:
            ring, spoke, rw = self._shift_map(d, delta, rows, roll)
            out = (Fd[ring, spoke] * rw).sum(dim=-2)
        return out.cpu().numpy() if host else out

    # ── ход мира, прочитанный из самого поля ────────────────────────────────────────────
    def flow(self, z, against=None, rows=None) -> tuple:
        """Поворот из биения во времени: `z` против `against` (голое поле, если не дано) по кольцам `rows` (все,
        если не даны) → ((δx, δy), уверенность). Сдвиг поворачивает фазу клетки на `k·(δx·cosθ − δy·sinθ)`,
        k = π/σ; восемь ориентаций дают обе неизвестные взвешенным МНК замкнутой формой (вес — модуль биения).
        Пустому полю — нуль."""
        if self.n == 0:
            return (0.0, 0.0), 0.0
        torch, dev = _torch()
        z = torch.as_tensor(z, device=dev)
        k = self._kd.double()[:, None, None]                    # суммы МНК — в двойной точности, как было
        if rows is None:
            b = z * torch.conj(self._Vd if against is None else against)
        else:
            lo, hi = rows
            zz = z[lo:hi]
            ag = self._Vd[lo:hi] if against is None else (against if against.shape[0] == zz.shape[0] else against[lo:hi])
            b, k = zz * torch.conj(ag), k[lo:hi]                 # перенос может быть уже одной полосой
        amp = b.abs().double()
        ph = torch.angle(b).double()
        th = self._geo["theta"].double()
        a1 = k * torch.cos(th)
        a2 = -k * torch.sin(th)
        sums = torch.stack([(amp * a1 * a1).sum(), (amp * a1 * a2).sum(), (amp * a2 * a2).sum(), (amp * a1 * ph).sum(),
                            (amp * a2 * ph).sum(), amp.max(), amp.mean(), torch.isfinite(amp).any().float()])
        s11, s12, s22, t1, t2, amax, amean, fin = (float(v) for v in sums.double().cpu().numpy())   # одна передача
        if not fin > 0.0 or amax <= 1e-12:
            return (0.0, 0.0), 0.0
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-12:
            return (0.0, 0.0), 0.0
        dx = (t1 * s22 - t2 * s12) / det
        dy = (t2 * s11 - t1 * s12) / det
        # зажим шириной внешнего кольца — однозначность фазы: дальше ответ заворачивается
        lim = float(self._width[-1])
        return (float(np.clip(dx, -lim, lim)), float(np.clip(dy, -lim, lim))), amean

    def _radial(self, z, against) -> np.ndarray:
        """Ход вперёд на клетку (RINGS, SPOKES): остаток биения `z` против предсказания `against` вдоль её спицы —
        сдвиг δ по спице α поворачивает фазу на `k·δ·cos(α + θ)`, одна неизвестная на восемь ориентаций, тот же
        взвешенный МНК. Радиальный край радиального сдвига не несёт (апертура), и он ему не нужен."""
        torch, dev = _torch()
        b = torch.as_tensor(z, device=dev) * torch.conj(against)
        amp, ph = b.abs().double(), torch.angle(b).double()
        k = self._kd.double()[:, None, None]
        a = k * torch.cos(self._geo["alpha"].double()[None, :, None] + self._geo["theta"].double()[None, None, :])
        num, den = (amp * a * ph).sum(2), (amp * a * a).sum(2)
        ok = den > 1e-12
        return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))

    def _window(self, z, start, roll: float = 0.0) -> tuple:
        """Поворот из окна вокруг приора — вершиной интерференции крупных колец. Приор (каналы тела или прошлый
        поворот) ставит центр окна: он вектор, а не точное число, и лестница от точки дочитала бы лишь часть промаха.
        Ширина окна — σ крупнейшей видимой клетки, шаг кандидатов — половина σ мельчайшей в той же ступени (оттуда
        лестница дочитывает без завёртки). Кольцо складывает биение своих клеток (радиальный ход по спицам гасит себя
        сам) и голосует фазой несущей в своей однозначности ±σ; вершина суммы — начало лестницы."""
        torch, dev = _torch()
        lo, hi = _LADDER[0]
        b = torch.as_tensor(z, device=dev)[lo:hi] * torch.conj(self._transport(self._Vd, start, rows=(lo, hi), roll=roll))
        live = (b.abs().sum(dim=(1, 2)) > 1e-12).cpu().numpy()
        if not live.any():
            return start
        sig, k = self._sig[lo:hi], self._k()[lo:hi]
        step = 0.5 * float(sig[live].min())
        g = step * np.arange(-int(np.ceil(float(sig[live].max()) / step)), int(np.ceil(float(sig[live].max()) / step)) + 1)
        dx, dy = np.meshgrid(g, g, indexing="ij")
        # e^{−ik(dx·cosθ − dy·sinθ)} = e^{−ik·dx·cosθ}·e^{+ik·dy·sinθ}: экспоненты по осям порознь, сумма по ориентациям
        #   одним einsum — 2·G экспонент вместо G² на кольцо-ориентацию
        kg = torch.as_tensor(k[None, :, None] * g[:, None, None], dtype=torch.float64, device=dev)   # (G, кольца, 1)
        th = self._geo["theta"].double()
        ex = b.to(torch.complex128).sum(dim=1)[None] * torch.polar(torch.ones_like(kg * th), -kg * torch.cos(th))
        ey = torch.polar(torch.ones_like(kg * th), kg * torch.sin(th))
        e = torch.real(torch.einsum("iro,jro->ijr", ex, ey))                         # (кандидаты², кольца)
        vote = torch.as_tensor((np.hypot(dx, dy)[..., None] < sig[None, None, :]) & live[None, None, :], device=dev)
        i, j = np.unravel_index(int(torch.argmax((e * vote).sum(dim=2))), dx.shape)
        return (float(start[0] + g[i]), float(start[1] + g[j]))

    def motion(self, z, turn=None, roll: float = 0.0) -> tuple:
        """Ход мира за кадр, прочитанный остатком → (поворот (2,), радиальный ход на клетку (RINGS, SPOKES),
        уверенность). Приор поворота — поворот прошлого кадра или объявленный телом `turn`: поворот находится в
        окне приора (`_window`) и дочитывается лестницей полос от крупных клеток к мелким, каждая ступень против
        накопленного предсказания. Крен головы (`roll`) не читается — его объявляет тело (проприоцепция шеи), и перенос
        вращает содержимое на него при всяком кандидате. Радиальный ход — на клетку против предсказания поворота, без
        памяти."""
        torch, dev = _torch()
        if self.n == 0 or self._sig is None:
            return (0.0, 0.0), torch.zeros(tuple(self._Vd.shape[:2]), device=dev), 0.0
        rot = self._window(z, (-float(turn[0]), -float(turn[1])) if turn is not None else self._rot, roll)
        conf = 0.0
        for j, rows in enumerate(_LADDER):
            r, c = self.flow(z, self._transport(self._Vd, rot, rows=rows, roll=roll), rows)
            rot = (rot[0] + r[0], rot[1] + r[1])
            conf = c if j == 0 else conf
        # радиальный ход — одним чтением: дочитывание глубже σ ищет содержимое, а не ход, и объясняло бы
        #   переносом смену вещи
        delta = self._radial(z, self._transport(self._Vd, rot, roll=roll))
        return rot, (delta.cpu().numpy() if isinstance(z, np.ndarray) else delta), conf   # прибору — хостом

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

    def seen_stands(self, sight, h, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> "tuple | None":
        """Что пара этого взгляда видит на земле впереди — ЗЕМЛЕ поля (`Ground.see_stands`): точки впереди тела, вперёд · вбок,
        высот глаза, и стоит ли над дорогой то, что там. Луч клетки (ось головы ⊕ её направление) на дальности `R = f/|d|`
        (разносов); клетка под горизонтом на угол ψ стоит над дорогой на `h − R·sin ψ` и считается стоящей, когда это больше
        того, что глаз может спутать с дорогой: ширины клетки на этой дальности (`R·w`) ⊕ однозначности пары в дальности
        (`R²·σ_px·sin ψ / f`) — одного полупикселя мало, повторная текстура дороги в периферии читается ближе; над горизонтом
        всё парное стоит (не выше глаза на его высоту); прочее под горизонтом — дорога. `h` — высота глаза источника, разносов;
        `neck` · `tilt` · `nod` — где голова стоит на теле, рад: земля спрашивается от оси ТЕЛА. None — пары нет."""
        if h is None or not h > 0.0 or self._sig is None:
            return None
        pr = self._pair(sight)
        if pr is None:
            return None
        ax, ay = cell_dirs(self._ecc, self._alpha, sight.gaze)         # направления клеток от оси головы
        ct, st = np.cos(float(tilt)), np.sin(float(tilt))              # голова наклонена к плечу — назад в систему тела
        ax, ay = ax * ct + ay * st, ay * ct - ax * st
        ok, R, _th, _al = pr
        phi = ax[ok] + float(neck)                                     # угол луча вправо — от оси ТЕЛА (голова стоит на шее)
        psi = float(nod) - ay[ok]                                      # …вниз (у сетки +y — вверх: `_grid.to_px`; кивок — вниз)
        x = R * np.cos(phi) * np.cos(psi)                              # вперёд
        y = R * np.sin(phi)                                            # вбок, вправо — плюс
        wd = np.broadcast_to(self._width[:, None], ok.shape)[ok]
        spx = np.broadcast_to(np.maximum(np.asarray(sight.sigma_px, dtype=float), _SIGMA_MIN)[:, None], ok.shape)[ok]
        s = np.maximum(np.sin(psi), 0.0)
        blur = R * wd + R * R * spx * s / max(float(sight.focal_px), 1e-9)
        stands = (h - R * s > blur) & (R * np.sin(psi) >= -h)          # над дорогой выше, чем глаз путает, и не выше глаза на h
        keep = (x > 0.0) & (stands | (psi > 0.0))                      # впереди: стоящее — или дорога под горизонтом
        return x[keep] / h, y[keep] / h, stands[keep]

    def seen_lines(self, sight, h, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> "tuple | None":
        """ЛИНИИ ДОРОГИ, как их видит этот взгляд, — ЗЕМЛЕ поля (`Ground.see_lines`): клетки земли (пара не нужна: земля плоская
        по высоте глаза `h`, разносов) — их точка вперёд · вбок, высот глаза, и энергия мод вдоль прямой линии потока идущего тела
        в этой точке (`cos 2·(линия моды − линия потока)`; линии, параллельные ходу, — разметка, кромка, край — идут по линиям
        потока, Lee & Lishman 1977; угол их сведения держит водителя на дороге — Beall & Loomis 1996). Разметка — тонкая ФОРМА,
        её читает тонкий путь глаза (`Vision.look_fine`, E₂ = 2.5°): мерено 09-25 на учителе со сносом ±1 м
        (`carla_offset_0922`) на одних кадрах — баланс линий против сноса на прямых r −0.77 у тонкой сетчатки против −0.53 у
        грубой, скачок от тика к тику втрое меньше. ⊗ Линии грубым путём (до 09-25): в ближней полосе у 550 клеток единицы
        клеток, вес близости в квадрате отдаёт показание ближайшей — оно блуждало в 0.2…3 раза за треть секунды и у учителя, и
        у своей ноги. `neck` · `tilt` · `nod` — где голова стоит на теле, рад. None — полоса не задана."""
        if h is None or not h > 0.0:
            return None
        ax, ay = cell_dirs(np.asarray(sight.ecc), np.asarray(sight.alpha), sight.gaze)   # клетки этого взгляда от оси головы
        ct, st = np.cos(float(tilt)), np.sin(float(tilt))              # голова наклонена к плечу — назад в систему тела
        ax, ay = ax * ct + ay * st, ay * ct - ax * st
        phi, psi = ax + float(neck), float(nod) - ay
        ground = psi > 0.0
        rg = np.where(ground, 1.0 / np.maximum(np.sin(psi), 1e-6), np.inf)   # до земли, высот глаза
        fwd = rg * np.cos(psi) * np.cos(phi)
        side = rg * np.cos(psi) * np.sin(phi)
        near = ground & (fwd > 0.0) & (fwd <= Ground.LINES[0][1]) & (np.abs(side) <= Ground.LINES[1][0])
        if not near.any():
            return np.zeros(0), np.zeros(0), np.zeros(0)
        e = np.abs(np.asarray(sight.z)[near]).astype(float) ** 2      # (клетки, ориентации)
        y = side[near]
        n = np.hypot(y, 1.0)
        dx, dy = y / n, 1.0 / n                                        # линия потока прямого хода в точке земли
        th = self._theta
        c2 = 2.0 * ((-np.sin(th))[None, :] * dx[:, None] + np.cos(th)[None, :] * dy[:, None]) ** 2 - 1.0
        return fwd[near], y, np.maximum((e * c2).sum(axis=1), 0.0)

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
        if ok.sum() < self._Vd.shape[1]:
            return float("nan")
        torch, dev = _torch()
        dv = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)   # точки — в двойной, сбор сам во float32
        zc = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64)[ok], device=dev)   # (клетки, ориентации)
        wd = dv(np.broadcast_to(self._width[:, None], ok.shape)[ok])
        ys, xs = dv(R * np.sin(th)), dv(R * np.cos(th))
        ca, sa = torch.cos(dv(al - float(roll))), torch.sin(dv(al - float(roll)))    # крен головы вращает содержимое

        def land(a):
            # ландшафт скошен сбором: пик стоит на +0.30 разноса за шаг ОДНОРОДНО по скоростям и поворотам (мерено 09-16,
            #   3174 кадра: +0.34 · +0.24 · +0.31 по полосам скорости, 1.06…1.16 по поворотам) — уровень пути 1.10, который
            #   судья не судит (абсолют несёт масштаб оценщика). ⊗ Сравнение в обе стороны (⊕ вид, перенесённый назад к
            #   полю) снимало уровень до 1.03, но вносило зависимость от скорости: +0.24 разноса на 3…5 м/с против +0.04
            #   на 7…9 — судья ③ хуже, `vision_memory` 5/6 → 3/6. Отношение важнее абсолюта.
            aa = dv(np.atleast_1d(a))
            src = torch.atan2(ys[None, :], xs[None, :] + aa[:, None])             # где было содержимое до шага
            ring, spoke, rw = self._gather_at(src * ca - float(rot[0]), src * sa - float(rot[1]), wd)
            P = (self._Vd[ring, spoke] * rw).sum(dim=-2)                            # (канд., клетки, ор.)
            agree = torch.real((zc[None] * torch.conj(P)).sum(dim=2))
            return (agree / torch.clamp(torch.sqrt((P.abs() ** 2).sum(dim=2)), min=1e-12)).sum(dim=1).double().cpu().numpy()

        q = float(reach) * np.linspace(0.0, 1.0, _LAND_N + 1) ** 2               # популяция: густо у нуля, реже к охвату
        grid = np.concatenate((-q[:0:-1], q))
        return settle_vertex(land, grid, land(grid), _LAND_TOL)                    # от пика популяции — оседанием

    # ── остаток при взгляде — одна арифметика на шаг мира и на чтение фиксацией ─────────
    def _residual(self, sight, P):
        torch, dev = _torch()
        if isinstance(P, np.ndarray):                          # прибор спрашивает хостом — хостом и ответ
            r = self._residual(sight, torch.as_tensor(P.astype(np.complex64), device=dev))
            return {**r, **{k: r[k].cpu().numpy() for k in ("E", "A", "mu")}}
        z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
        seen = torch.as_tensor(np.asarray(sight.seen, dtype=bool), device=dev)
        E = z - P                                              # остаток — то, чего предсказание не объяснило
        # доля остатка — относительно самого измерения `|z − P| / |z|`: относительно суммы обоих новизна занижена
        # по построению (два несвязанных поля дают ≈ 0.7), а когерентность у восьми ориентаций даёт ≈ 1/√8 и
        # случайным векторам. Своё предсказание даёт 0, чужое ≥ 1 зажимается в единицу, пустое — ровно 1.
        zz = z.abs().sum(dim=2)
        mu = torch.clamp(E.abs().sum(dim=2) / torch.clamp(zz, min=1e-12), 0.0, 1.0)
        mu = torch.where(zz > 1e-9, mu, torch.ones_like(mu))
        A = torch.where(seen[:, :, None], P + mu[:, :, None] * E, P)
        # неожиданность безразмерна энергией вида (иначе зависела бы от контраста кадра); 1.0 — «предсказание
        # бесполезно». Доля мира — по телесному углу клетки, не по счёту: треть клеток лежит в фовее, которую
        # всякий поворот шире её заменяет целиком, и счёт по клеткам мерил бы поворот, а не мир.
        a = self._geo["area"].double()[:, None] * seen
        sums = torch.stack([a.sum(), (mu.double() * a).sum(), (E.abs().sum(dim=2).double() * a).sum(), (zz.double() * a).sum()])
        tot, mua, ea, za = (float(v) for v in sums.double().cpu().numpy())
        return {"E": E, "A": A, "mu": mu,
                "explained": float(1.0 - mua / tot) if tot > 0.0 else 0.0,
                "surprise": (ea / max(za, 1e-12)) if tot > 0.0 else 0.0}

    def step(self, sight, turn=None, reach=None, dt: float = 0.0, roll: float = 0.0) -> dict:
        """Шаг мира, раз на кадр прямым взглядом: прочесть ход мира остатком → перенести → сравнить → толкнуть
        остатком → отдать наверх необъяснённое. Метки осмотра едут с миром и тают, где мир снова удивил, и тают
        временем (`IOR_TAU_S`); прочитанный поворот — приор следующего чтения.

        `turn` — собственный поворот головы за кадр, рад, если тело его объявило (входит приором; без него приор —
        ход прошлого кадра). `reach` — сколько тело может пройти за кадр, разносов глаз (охват `advance`). `roll` —
        насколько голова наклонилась за этот шаг (содержимое вращается на него: приор крена — проприоцепция шеи, не
        чтение). `dt` — секунд мира с прошлого шага (0 — у источника без часов метки временем не тают). → {`shift` —
        прочитанный поворот; `act_residual` — сколько лестница дочитала сверх объявленного `turn` (None без него);
        `explained` — доля объяснённого; `surprise` — величина необъяснённого; `advance` — ход тела за кадр, разносов}. Что
        лежит и стоит впереди и как близко то, что видит пара, — у ЗЕМЛИ поля (`ground`): её переносит и кормит зрение
        (`Vision.world_step`)."""
        self._map = {}                                              # кэш карты переноса — на кадр: между кадрами ключи не повторяются
        torch, dev = _torch()
        z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
        self._take_sig(sight)
        self._g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        # собственный поворот — сдвиг содержимого с обратным знаком (голова правее — мир на сетчатке левее);
        #   `motion` читает сдвиг содержимого
        rot, delta, _conf = self.motion(z, turn, roll)
        moved = self.advance(sight, rot, reach, roll) if self.n else float("nan")
        act_res = (float(np.hypot(rot[0] + float(turn[0]), rot[1] + float(turn[1])))
                   if turn is not None and self.n else None)
        P = self._transport(self._Vd, rot, delta, roll=roll)
        r = self._residual(sight, P)
        self._P0 = P
        self._Vd, self._Vh = r["A"], None
        self.n += 1
        # зеркала читателям — одной передачей: необъяснённое, остаток, радиальный ход
        back = torch.cat([r["mu"].reshape(-1), torch.view_as_real(r["E"]).reshape(-1), delta.reshape(-1).float()]).cpu().numpy()
        m, e = r["mu"].numel(), 2 * r["E"].numel()
        r["mu"] = back[:m].reshape(tuple(r["mu"].shape))
        r["E"] = back[m:m + e].reshape(tuple(r["E"].shape) + (2,)).view(np.complex64)[..., 0]
        self._rot, self._d0, self._roll = rot, back[m + e:].reshape(tuple(delta.shape)), float(roll)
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
                "explained": r["explained"], "surprise": r["surprise"], "advance": moved}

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
            return np.zeros(tuple(self._Vd.shape[:2]), dtype=np.float32)
        a = np.asarray(self.acts, dtype=float)
        if spare is not None:
            a = a[np.hypot(a[:, 0] - float(spare[0]), a[:, 1] - float(spare[1])) > self._fovea]
            if a.shape[0] == 0:
                return np.zeros(tuple(self._Vd.shape[:2]), dtype=np.float32)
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
