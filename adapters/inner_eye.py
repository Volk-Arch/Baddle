"""Внутренний глаз: стоячее поле — память о мире, которой у глаза нет (`Sight` считается заново каждый кадр). Поле стоит
там, где стоит сетчатка, — на ВЗГЛЯДЕ МИГА (один взгляд на миг, как у человека: MT/MST ретинотопны): свой поворот головы и
глаза (каналы ⊕ шея ⊕ копия команды глазу) и свой ход вперёд (отолиты ⊕ прожитый ход) входят приором, ход тела течёт от
фокуса расширения — оттуда, куда тело идёт, а не от центра взгляда; на саккаде магно молчит, и поле переносится на скачок
глаза (предсказательное переназначение). Карта одна, классов клеток два (`adapters.eye`): крупные (магно) — путь ДВИЖЕНИЯ,
мелкие (парво) — путь ФОРМЫ. Раз на кадр ход мира (поворот ⊕ ход клетки от фокуса) читается крупными клетками из биения во
времени остатком против предсказания; перенесённое им поле мод есть предсказание; толкает остаток, а не вход (где
предсказание право, клетка не шевелится); наверх идёт необъяснённое. Мелкие клетки ходом не держатся — фаза мелкой клетки
заворачивается на ходе мира за кадр, чей бы ход её ни предсказывал; их держит то, у чего ход известен: ЗЕМЛЯ поля в системе
тела (линии дороги, стоящее по паре; её везёт ход тела) и ВИД за миг на КАРТЕ ГОЛОВЫ — и остаются они там, где их читали (на
устройстве), наружу едут лишь чтения. Что взгляд говорит о направлениях головы (раскладка места, ожидание места, вид порознь
сторон), берётся картой головы: клетка головы спрашивает клетку взгляда, что покрывает её направление (`head_view`). Всякое
чтение поля есть ландшафт по своей степени свободы тела против предсказания, осевший к вершине: поворот мира и ход тела.
Крупные клетки тоже живут там, где их читают (на устройстве, рядом с картой): шаг мира — одна запись на кадр, наружу едут
лишь чтения. Взгляд метит своё направление осмотренным (`inspect`) — метка едет с миром и тает там, где мир снова удивил.
Имени поле не знает. Законы — `docs/eye.md` §5.
"""
from __future__ import annotations

import math

from types import SimpleNamespace

import cv2
import numpy as np

from adapters.eye import TWO_PI, _BAND_EDGES, _SIGMA_MIN, Form, _torch, cell_dirs, default_eye
from core.suppression_posterior import HALF_SATURATED

#: лестница чтения поворота — от крупных клеток к мелким, полосами самой сетчатки
_LADDER = ((_BAND_EDGES[2], _BAND_EDGES[3]), (_BAND_EDGES[1], _BAND_EDGES[2]), (_BAND_EDGES[0], _BAND_EDGES[1]))
#: узлов популяции ходов тела на полуось охвата (густо у нуля, где тело стоит и трогается): популяция голосует разом, и
#: вершина её ландшафта — парабола через пик и соседей; мерено 09-25 на `carla_live20` против оседания вершины с допуском в
#: тысячную разноса — при 24 та же вершина (p90 0.004 разноса, при ошибке хода против позы ~0.18), при 12 — p90 0.014
_LAND_N = 24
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

    def see_stands(self, x, y, stands, near) -> None:
        """Взгляд пары этого кадра — в стоящее земли (среднее: стоит ли) и в то, сколько сетчатки туда смотрело (сумма клеток).
        Что в своей полосе может лежать ближе переда в пределах однозначности пары (`near` — ближняя граница точки вперёд,
        высот глаза), может быть и самим телом: край своего капота пара читает то ближе, то дальше переда, — это не мир.
        ⊗ Только ближе переда (prereg13 живьём): край капота, прочитанный на 0.2…0.3 м дальше бампера, стоял в полосе на 10%
        тиков учителя — норма набегания 32.9 1/с; ⊗ ошибка дальности, спрямлённая `R²·σ/f` (09-25, не принято): на дали она
        больше самой дальности, и всё далёкое в полосе считалось бы телом — на записи со сносом свободная дальность известна 14%
        тиков вместо 64% (без переда)."""
        x, y = np.asarray(x), np.asarray(y)
        world = ~((np.asarray(near) < self.front) & (np.abs(y) <= 1.0))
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
        на пол-взгляда за последний миг. ⊗ Больше одного взгляда (09-25): дальнее стоящее грубая пара видит не каждый кадр — на
        записи со сносом свободная дальность известна 43% тиков вместо 53%, а одиночный ложный взгляд у бампера ход тела и так
        уносит внутрь тела за кадр."""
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
    """Стоячее поле в системе головы: моды крупных клеток прямого взгляда (второй разметки нет; фиксация читает поле своей
    сеткой через ту же карту сбора) ⊕ земля в системе тела ⊕ вид за миг — то, что держит мелкие клетки. Поле живёт там, где
    его читают (на устройстве, рядом с картой): шаг мира — одна запись на кадр (`_recorded`), и наружу едут лишь чтения —
    поворот, ход тела, объяснённое, радиальный ход, необъяснённое и остаток клеток; ими живут метки осмотра, файлы вещей и
    ландшафт взгляда."""

    __slots__ = ("eye", "V", "n", "_ecc", "_alpha", "_width", "_theta", "_sig", "_c", "_rec",
                 "_fovea", "acts", "_mu0", "_e0", "_g0", "_rot", "_roll", "_d0", "_u", "_adv", "_area", "_P0", "ground",
                 "_lines", "_view")

    def __init__(self, eye=None):
        self.eye = eye if eye is not None else default_eye()
        sp = self.eye.spokes
        self.V = None                                             # что поле держит = предсказание — на устройстве, с первого взгляда
        self.n = 0                                                # прожито кадров
        self._ecc = np.asarray(self.eye.ecc_of(), dtype=float)
        self._alpha = np.asarray(self.eye._alpha, dtype=float)
        self._width = np.diff(np.asarray(self.eye._ang[1], dtype=float))
        _edge = np.asarray(self.eye._ang[1], dtype=float)
        self._area = 2.0 * np.pi * (np.cos(_edge[:-1]) - np.cos(_edge[1:])) / float(sp)   # телесный угол клетки
        self._theta = np.asarray(self.eye._theta, dtype=float)
        self._fovea = float(self.eye.thf)                        # фовея, рад — ширина метки осмотра
        self._sig = None                                          # σ клетки, рад — с первого взгляда
        self._c = None                                            # геометрия поля на устройстве — на σ источника
        self._rec = {}                                            # записанные шаги поля — на окно поворота (σ и фокус источника)
        self.acts: list = []                                      # осмотренные направления: [x, y, след]
        self._mu0 = None                                          # необъяснённое последнего шага мира, на клетку
        self._e0 = None                                           # остаток последнего шага мира, энергией клетки
        self._g0 = (0.0, 0.0)                                     # куда смотрел взгляд этого шага (рад, система головы)
        self._rot = (0.0, 0.0)                                    # поворот мира прошлого шага в системе головы — приор следующего
        self._roll = 0.0                                          # крен головы за прошлый шаг, рад (наклон шеи): им вращалось содержимое
        self._d0 = None                                           # ход вперёд этого шага на клетках-целях (от фокуса расширения)
        self._u = None                                            # направление хода от фокуса у клеток этого взгляда (x, y)
        self._adv = float("nan")                                  # ход тела, прочитанный прошлым шагом, разносов — приор без тела
        self._P0 = None                                           # что поле ждало на этом шаге (перенос прошлого) — на устройстве
        self.ground = Ground()                                    # земля поля: что лежит и стоит впереди, в системе тела
        self._lines = None                                        # запись линий ближней земли — на форму взгляда
        self._view = None                                         # запись вида за миг — на форму взгляда: сумма взглядов и их вес там же

    # ── несущая клетки — у глаза, а не из ширины кольца ───────────
    def _take_sig(self, sight) -> None:
        """Взять σ каждого кольца на этом источнике, рад — раз на источник (его фокус): несущая клетки — `π/σ` её габора
        (`Eye._kernels`), и σ задаёт глаз на источнике (в фовее её зажимает пиксель, `_SIGMA_MIN`), а не ширина кольца. В
        углах σ клетки от взгляда не зависит — клетка сетчатки та же, куда бы глаз ни смотрел (у взгляда в сторону пиксельный
        след кольца растянут перспективой ровно во столько, во сколько там больше пикселей на радиан): берётся у первого
        взгляда источника (⊗ заново на каждом взгляде: σ колец дрожал с поворотом глаза, и поле пересобиралось каждый миг).
        Смена источника пересобирает геометрию поля на устройстве, его записи и записи земли и вида."""
        f = float(sight.focal_px)
        if self._sig is not None and self._sig.size == len(sight.sigma_px) and self._c is not None and self._c.focal == f:
            return
        self._sig = np.arctan(np.asarray(sight.sigma_px, dtype=float) / max(f, 1e-9))
        self._c, self._rec, self._lines, self._view = None, {}, None, None
        self._dev().focal = f

    def _k(self) -> np.ndarray:
        """(RINGS,) — несущая кольца, рад⁻¹: `π/σ`, как у ядра клетки (не `π / ширина кольца`: несущая у клетки
        одна — та, что в её ядре)."""
        return np.pi / np.maximum(self._sig, 1e-9)

    def _dev(self) -> SimpleNamespace:
        """Геометрия поля там, где поле живёт, — раз на σ источника: эксцентриситеты, азимуты спиц, ширины колец, ориентации,
        несущие и телесные углы клеток; float32 — сбору (как считал сбор всегда), float64 — чтениям."""
        if self._c is not None:
            return self._c
        torch, dev = _torch()

        def t(a, dt):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
        f32, f64 = torch.float32, torch.float64
        k = self._k()
        q = np.linspace(0.0, 1.0, _LAND_N + 1) ** 2               # популяция ходов на охват: густо у нуля, реже к охвату
        self._c = SimpleNamespace(
            ecc32=t(self._ecc, f32), ecc64=t(self._ecc, f64), alpha64=t(self._alpha, f64),
            cos_al32=t(np.cos(self._alpha), f32), sin_al32=t(np.sin(self._alpha), f32),
            cos_al64=t(np.cos(self._alpha)[None, :], f64), sin_al64=t(np.sin(self._alpha)[None, :], f64),
            px64=t(self._ecc[:, None] * np.cos(self._alpha)[None, :], f64),
            py64=t(self._ecc[:, None] * np.sin(self._alpha)[None, :], f64),
            width32=t(self._width, f32), width64=t(self._width, f64), theta64=t(self._theta, f64),
            cos_th32=t(np.cos(self._theta), f32), sin_th32=t(np.sin(self._theta), f32),
            cos_th64=t(np.cos(self._theta), f64), sin_th64=t(np.sin(self._theta), f64),
            k32=t(k, f32), k64=t(k, f64), area64=t(self._area, f64),
            pop=t(np.concatenate((-q[:0:-1], q)), f64), win={}, focal=None)
        return self._c

    def _geo_t(self, foe, pivot, roll) -> SimpleNamespace:
        """ГЕОМЕТРИЯ ШАГА на устройстве — где клетки взгляда стоят против хода тела. Сетчатка стоит там, куда смотрит глаз, а
        тело идёт туда, куда идёт: ход вперёд течёт от ФОКУСА РАСШИРЕНИЯ (`foe` — куда идёт тело, в системе взгляда; Gibson 1950)
        вдоль луча от него через клетку, а не по спице взгляда; крен головы вращает содержимое вокруг оси ГОЛОВЫ (`pivot` — она
        в системе взгляда). У взгляда по оси головы без шеи обе точки — центр сетчатки, и это прежние спицы. Плоскость углов —
        тот же закон, каким поле везёт поворот. → (положения клеток после крена px · py, направление хода от фокуса там ux · uy
        и угол от фокуса psi; направление хода у клеток до крена u0x · u0y — им читается ход клетки; фокус fx · fy; во сколько
        раз луч клетки длиннее глубины по оси камеры, `ray`: пара меряет глубину `f·B/d` по оси, а ход уносит точку по лучу)."""
        torch, _dev = _torch()
        c = self._dev()
        cr, sr = torch.cos(roll), torch.sin(roll)
        qx, qy = c.px64 - pivot[0], c.py64 - pivot[1]
        px, py = pivot[0] + qx * cr + qy * sr, pivot[1] - qx * sr + qy * cr      # содержимое повёрнуто на −крен вокруг оси головы

        def away(x, y):
            vx, vy = x - foe[0], y - foe[1]
            psi = torch.hypot(vx, vy)
            at = psi > 1e-12                          # клетка в самом фокусе не течёт — ей направление её спицы
            one = torch.where(at, psi, torch.ones_like(psi))
            return (torch.where(at, vx / one, c.cos_al64.expand_as(vx)), torch.where(at, vy / one, c.sin_al64.expand_as(vy)),
                    psi)
        ux, uy, psi = away(px, py)
        u0x, u0y, _psi0 = away(c.px64, c.py64)
        # направление клетки в системе головы — её место на сетчатке ⊕ взгляд (ось головы в системе взгляда — `pivot`)
        ray = torch.sqrt(1.0 + torch.tan(c.px64 - pivot[0]) ** 2 + torch.tan(c.py64 - pivot[1]) ** 2)
        return SimpleNamespace(px=px, py=py, ux=ux, uy=uy, psi=psi, u0x=u0x, u0y=u0y, fx=foe[0], fy=foe[1], ray=ray)

    def _own_flow(self, disp, seen, geo, ahead, focal: float):
        """СВОЙ ХОД ВПЕРЁД — В ПРИОР (MST: зрительный поток складывается с вестибулярным сигналом хода и копией команды —
        Gu, Angelaki & DeAngelis 2008): тело знает свой ход за шаг (`ahead`, разносов глаз; отолиты ⊕ прожитый ход), и парная
        клетка ждёт, что её содержимое уйдёт от фокуса расширения на `ψ − atan2(R·sinψ, R·cosψ + a)` при дальности пары `R`.
        Лестница поворота читает только остаток: у взгляда в сторону (фокус далеко от центра сетчатки) поток хода вперёд
        однороден по всей сетчатке, и без этого лестница читала его поворотом (09-27, запись кольца, взгляд на 39° в сторону:
        поворот +0.22° за шаг лишних при истинных 0.72°). Клетка без пары ждёт ноль. → (RINGS, SPOKES), рад."""
        torch, _dev = _torch()
        d = torch.abs(disp)
        ok = seen & torch.isfinite(d) & (d >= 0.5)                                # полпикселя источника — предел пары
        R = focal / torch.where(ok, d, torch.ones_like(d)) * geo.ray                # по лучу, разносов глаз
        src = torch.atan2(R * torch.sin(geo.psi), R * torch.cos(geo.psi) + ahead)
        return torch.where(ok, geo.psi - src, torch.zeros_like(src))

    # ── карта сбора — одна для хода мира, хода тела и чтения фиксацией ─────────────────────────
    def _shift_map(self, d, geo, delta=None, rows=None):
        """Откуда каждая клетка берёт содержимое при сдвиге содержимого на `d`, рад, ⊕ ходе вперёд `delta` (RINGS, SPOKES) —
        своём у клетки, вдоль луча от фокуса расширения, ⊕ крене головы вокруг её оси (`geo` — геометрия шага, `_geo_t`);
        `rows` — только эта полоса колец → (кольца, спицы, комплексный вес), см. `_gather_at`. Ориентации клеток крен не
        переставляет: при наклоне головы в градусы полоса ориентации (±11°) его держит.

        Собирание, а не рассеивание: клетка, смотрящая теперь в θ, спрашивает ту, что держала θ − d (рассеивание
        оставляет дыры там, где цель плотнее источника, — в фовее). Одна карта на два вопроса: мир уехал на `d` и
        взгляд ушёл на `−d`. Ход вперёд собирается той же картой: сетчатка лог-полярна, и на плоскости земли
        источник на луче ближе к фокусу грубее ровно во столько, во сколько мир к клетке увеличился."""
        c = self._dev()
        lo, hi = (0, self._ecc.size) if rows is None else (int(rows[0]), int(rows[1]))
        sx, sy = geo.px[lo:hi] - d[0], geo.py[lo:hi] - d[1]
        if delta is not None:
            sx, sy = sx - delta[lo:hi] * geo.ux[lo:hi], sy - delta[lo:hi] * geo.uy[lo:hi]
        return self._gather_at(sx, sy, c.width64[lo:hi, None])

    def _gather_at(self, sx, sy, width):
        """Источник точки (`sx`, `sy`), рад, для клетки-цели ширины `width`: четыре соседние клетки вокруг точки (два
        кольца × две спицы) → (кольца (…, 4), спицы (…, 4), комплексный вес (…, 4, ORIENTS)); потребитель складывает по
        оси соседей. Вес — поворот несущей соседа к той же точке × билинейная доля × согласие масштабов × внутри поля:
        так едут и несущая, и огибающая (одна ближайшая клетка несла бы только несущую). Один закон для карты хода
        мира (`_shift_map`) и кандидатов хода тела (`_advance_land`); сбор считает во float32."""
        torch, _dev = _torch()
        c = self._dev()
        ex = c.ecc32
        sx, sy = sx.to(torch.float32), sy.to(torch.float32)
        ecc_s = torch.hypot(sx, sy)
        ang_s = torch.remainder(torch.atan2(sy, sx), float(TWO_PI))
        n_r, n_s = ex.numel(), c.cos_al32.numel()
        r_lo = torch.clamp(torch.searchsorted(ex, ecc_s.contiguous(), right=True) - 1, 0, n_r - 1)
        r_hi = torch.clamp(r_lo + 1, max=n_r - 1)
        e_lo, e_hi = ex[r_lo], ex[r_hi]
        span = e_hi - e_lo
        t_r = torch.clamp((ecc_s - e_lo) / torch.clamp(span, min=1e-12), 0.0, 1.0) * (span > 0)
        f = ang_s * float(n_s / TWO_PI)                                 # спицы равномерны от нуля
        fl = torch.floor(f)
        s_lo = torch.remainder(fl.long(), n_s)
        s_hi = torch.remainder(s_lo + 1, n_s)
        t_a = f - fl
        rings = torch.stack((r_lo, r_lo, r_hi, r_hi), dim=-1)
        spokes = torch.stack((s_lo, s_hi, s_lo, s_hi), dim=-1)
        u_r, u_a = 1.0 - t_r, 1.0 - t_a
        bw = torch.stack((u_r * u_a, u_r * t_a, t_r * u_a, t_r * t_a), dim=-1)
        inside = (ecc_s <= ex[-1])[..., None] & (bw > 1e-6)
        e_nb = ex[rings]
        dx = sx[..., None] - e_nb * c.cos_al32[spokes]                # промах точки мимо центра каждого соседа
        dy = sy[..., None] - e_nb * c.sin_al32[spokes]
        # поправка фазы несущей источника (закон измерен): `k·(−ε_x·cosθ + ε_y·sinθ)`, k = π/σ источника; знак по x
        # обратен наивному (сбор «откуда берёт» переворачивает разности), по y прямой (ядро считает y вниз, поле — вверх)
        phase = c.k32[rings][..., None] * (dy[..., None] * c.sin_th32 - dx[..., None] * c.cos_th32)
        # вес по согласию масштабов — отношение ширин колец источника и цели: грубое в тонкое целиком раздувает остаток
        w_nb = c.width32[rings]
        wid = width.to(torch.float32)[..., None]
        w = torch.minimum(w_nb, wid) / torch.maximum(w_nb, wid) * bw * inside
        return rings, spokes, torch.complex(torch.cos(phase), torch.sin(phase)) * w[..., None]

    def _transport(self, F, d, geo, delta=None, rows=None):
        """`F`, собранное после сдвига содержимого на `d` ⊕ хода `delta` ⊕ крена (`geo`), — утверждение о том, что увидит
        сетчатка; `rows` — только эта полоса колец (лестница поворота), соседи из всего `F`."""
        ring, spoke, rw = self._shift_map(d, geo, delta, rows)
        return (F[ring, spoke] * rw).sum(dim=-2)

    # ── ход мира, прочитанный из самого поля ────────────────────────────────────────────
    def flow(self, z, against, k):
        """Поворот из биения во времени: `z` против `against` полосы колец с несущими `k` → ((δx, δy), уверенность). Сдвиг
        поворачивает фазу клетки на `k·(δx·cosθ − δy·sinθ)`, k = π/σ; восемь ориентаций дают обе неизвестные взвешенным
        МНК замкнутой формой (вес — модуль биения). Нечего читать — нуль."""
        torch, _dev = _torch()
        c = self._dev()
        b = z * torch.conj(against)
        amp, ph = torch.abs(b).double(), torch.angle(b).double()
        a1 = (k[:, None, None] * c.cos_th64).expand_as(amp)
        a2 = (-k[:, None, None] * c.sin_th64).expand_as(amp)
        s11, s12, s22 = (amp * a1 * a1).sum(), (amp * a1 * a2).sum(), (amp * a2 * a2).sum()
        t1, t2 = (amp * a1 * ph).sum(), (amp * a2 * ph).sum()
        det = s11 * s22 - s12 * s12
        ok = (amp.max() > 1e-12) & (det.abs() >= 1e-12)
        det = torch.where(ok, det, torch.ones_like(det))
        # зажим шириной внешнего кольца — однозначность фазы: дальше ответ заворачивается
        lim = float(self._width[-1])
        dxy = torch.stack((torch.clamp((t1 * s22 - t2 * s12) / det, -lim, lim),
                           torch.clamp((t2 * s11 - t1 * s12) / det, -lim, lim)))
        return torch.where(ok, dxy, torch.zeros_like(dxy)), amp.mean()

    def _radial(self, z, against, geo):
        """Ход вперёд на клетку (RINGS, SPOKES): остаток биения `z` против предсказания `against` вдоль луча от фокуса
        расширения через клетку (`geo.u0x · u0y`) — сдвиг δ в направлении β поворачивает фазу на `k·δ·cos(β + θ)`, одна
        неизвестная на восемь ориентаций, тот же взвешенный МНК. Край, идущий вдоль луча хода, хода не несёт (апертура), и он
        ему не нужен."""
        torch, _dev = _torch()
        c = self._dev()
        b = z * torch.conj(against)
        amp, ph = torch.abs(b).double(), torch.angle(b).double()
        a = c.k64[:, None, None] * (geo.u0x[..., None] * c.cos_th64 - geo.u0y[..., None] * c.sin_th64)
        num, den = (amp * a * ph).sum(2), (amp * a * a).sum(2)
        ok = den > 1e-12
        return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))

    def _window_grid(self, live) -> SimpleNamespace:
        """Кандидаты окна поворота (`_window`) — от σ крупнейшей и мельчайшей живой клетки полосы (живые — кольца, которые
        источник видит: у источника без широкой камеры внешнее кольцо слепо); раз на σ и живость."""
        torch, dev = _torch()
        c = self._dev()
        key = tuple(bool(v) for v in live)
        if key in c.win:
            return c.win[key]
        lo, hi = _LADDER[0]
        sig = self._sig[lo:hi]
        lv = np.asarray(key, dtype=bool) if any(key) else np.ones(hi - lo, dtype=bool)
        step = 0.5 * float(sig[lv].min())
        n = int(np.ceil(float(sig[lv].max()) / step))
        g = step * np.arange(-n, n + 1)
        dx, dy = np.meshgrid(g, g, indexing="ij")
        w = SimpleNamespace(g=torch.as_tensor(g, device=dev), n=g.size,
                            vote=torch.as_tensor(np.hypot(dx, dy)[..., None] < sig[None, None, :], device=dev))
        c.win[key] = w
        return w

    def _window(self, z, start, geo, w, own):
        """Поворот из окна вокруг приора — вершиной интерференции крупных колец. Приор (каналы тела или прошлый
        поворот) ставит центр окна: он вектор, а не точное число, и лестница от точки дочитала бы лишь часть промаха.
        Ширина окна — σ крупнейшей живой клетки, шаг кандидатов — половина σ мельчайшей в той же ступени (оттуда
        лестница дочитывает без завёртки). Кольцо складывает биение своих клеток (радиальный ход по спицам гасит себя
        сам) и голосует фазой несущей в своей однозначности ±σ; вершина суммы — начало лестницы; голосовать некому —
        окно остаётся у приора."""
        torch, _dev = _torch()
        c = self._dev()
        lo, hi = _LADDER[0]
        b = z[lo:hi] * torch.conj(self._transport(self.V, start, geo, delta=own, rows=(lo, hi)))
        live = torch.abs(b).sum(dim=(1, 2)) > 1e-12
        # e^{−ik(dx·cosθ − dy·sinθ)} = e^{−ik·dx·cosθ}·e^{+ik·dy·sinθ}: экспоненты по осям порознь, сумма по ориентациям
        #   одним einsum — 2·G экспонент вместо G² на кольцо-ориентацию
        arg = c.k64[lo:hi][None, :, None] * w.g[:, None, None]
        px, py = -arg * c.cos_th64, arg * c.sin_th64
        ex = b.sum(dim=1).to(torch.complex128)[None] * torch.polar(torch.ones_like(px), px)
        ey = torch.polar(torch.ones_like(py), py)
        e = torch.einsum("iro,jro->ijr", ex, ey).real                              # (кандидаты², кольца)
        # индекс — тензором из одного числа, не скаляром: скалярный индекс устройство отдаёт хосту, и запись рвётся
        i = torch.argmax((e * (w.vote & live[None, None, :])).sum(dim=2).reshape(-1)).reshape(1)
        return torch.where(live.any(), start + torch.cat((w.g[i // w.n], w.g[i % w.n])), start)

    def _motion(self, z, start, geo, w, own):
        """Ход мира за кадр, прочитанный остатком → (поворот (2,), ход вперёд на клетку (RINGS, SPOKES)). Поворот находится в
        окне приора (`_window`) и дочитывается лестницей полос от крупных клеток к мелким, каждая ступень против накопленного
        предсказания. Крен головы не читается — его объявляет тело (проприоцепция шеи), и перенос вращает содержимое на него
        при всяком кандидате (`geo`); свой ход вперёд (`own`, `_own_flow`) везётся при всяком кандидате поворота. Ход клетки
        вдоль луча от фокуса дочитывается сверх своего хода, против предсказания поворота, без памяти: дочитывание глубже σ
        ищет содержимое, а не ход, и объясняло бы переносом смену вещи."""
        c = self._dev()
        rot = self._window(z, start, geo, w, own)
        for rows in _LADDER:
            lo, hi = rows
            r, _conf = self.flow(z[lo:hi], self._transport(self.V, rot, geo, delta=own, rows=rows), c.k64[lo:hi])
            rot = rot + r
        return rot, own + self._radial(z, self._transport(self.V, rot, geo, delta=own), geo)

    # ── ход тела вперёд — как у пчелы: радиальный ход ⊕ дальность, заработанная парой ─────────
    def _advance_land(self, z, disp, seen, rot, geo, focal: float):
        """Ландшафт хода тела вперёд за этот кадр → (голос парных клеток за кандидатов хода `a` (разносов глаз), сколько
        клеток парны). Кандидат везёт поле тем же законом сбора, что ход мира: до шага содержимое парной клетки было на луче
        от фокуса расширения ближе к нему — `atan2(R·sinψ, R·cosψ + a)` при дальности пары `R = f/|d|` и угле клетки от
        фокуса ψ (`geo`: куда идёт тело, в системе взгляда); голос клетки — согласие её вида с
        предсказанием поля при этом кандидате (косинус мод при её энергии: судит фаза, не громкость). Диспаритет меньше
        полупикселя источника пара от нуля не отличает — такие клетки молчат."""
        torch, _dev = _torch()
        c = self._dev()
        d = torch.abs(disp)
        ok = seen & torch.isfinite(d) & (d >= 0.5)                                # полпикселя источника — предел пары
        # дальность по лучу, разносов глаз: пара меряет глубину по оси камеры (`f·B/d`), луч клетки длиннее её в `ray` раз
        #   (⊗ глубина вместо луча до 09-27: у клетки на 40° от оси поток хода завышен в 1.3 раза)
        R = focal / torch.where(ok, d, torch.ones_like(d)) * geo.ray
        ys, xs = R * torch.sin(geo.psi), R * torch.cos(geo.psi)                 # поперёк хода и вдоль него — от фокуса
        wd = c.width64[:, None].expand_as(R)
        okf = ok.to(torch.float64)

        def land(a):
            # ландшафт скошен сбором: пик стоит на +0.30 разноса за шаг ОДНОРОДНО по скоростям и поворотам (мерено 09-16,
            #   3174 кадра: +0.34 · +0.24 · +0.31 по полосам скорости, 1.06…1.16 по поворотам) — уровень пути 1.10, который
            #   судья не судит (абсолют несёт масштаб оценщика). ⊗ Сравнение в обе стороны (⊕ вид, перенесённый назад к
            #   полю) снимало уровень до 1.03, но вносило зависимость от скорости: +0.24 разноса на 3…5 м/с против +0.04
            #   на 7…9 — судья ③ хуже, `vision_memory` 5/6 → 3/6. Отношение важнее абсолюта.
            src = torch.atan2(ys[None], xs[None] + a[:, None, None])             # угол от фокуса, где было содержимое до шага
            ring, spoke, rw = self._gather_at(geo.fx + src * geo.ux - rot[0], geo.fy + src * geo.uy - rot[1], wd)
            P = (self.V[ring, spoke] * rw).sum(dim=-2)                            # (канд., кольца, спицы, ор.)
            agree = (z[None] * torch.conj(P)).sum(dim=-1).real
            nrm = torch.clamp(torch.sqrt((P.real * P.real + P.imag * P.imag).sum(dim=-1)), min=1e-12)
            return ((agree / nrm).double() * okf).sum(dim=(1, 2))

        return land, ok.sum()

    def _advance(self, z, disp, seen, rot, reach, geo, focal: float):
        """Ход тела вперёд за этот кадр, разносов его глаз, — вершиной ландшафта (`_advance_land`): его спрашивает популяция
        ходов по охвату `reach` (сколько тело может пройти за шаг), густо у нуля, — вся разом; ход — вершина параболы через
        пик популяции и его соседей (сетка неравномерна — парабола по трём точкам); пик на краю или без горба — сам пик.
        Приора и калитки нет. Метров здесь нет — путь из разносов делает тело. `nan` — парных клеток меньше кольца или охват
        не дан. Отвергнутые формы — `planning/rejected.md`."""
        torch, _dev = _torch()
        land, paired = self._advance_land(z, disp, seen, rot, geo, focal)
        x = reach * self._dev().pop
        y = land(x)
        n = x.numel()
        j = torch.argmax(y).reshape(1)                           # индекс — тензором из одного числа (`_window`)
        jm, jp = torch.clamp(j - 1, min=0), torch.clamp(j + 1, max=n - 1)
        x0, x1, x2, y0, y1, y2 = x[jm], x[j], x[jp], y[jm], y[j], y[jp]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        den = torch.where(den == 0.0, torch.ones_like(den), den)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        hump = (a < 0.0) & (j > 0) & (j < n - 1)
        top = torch.where(hump, torch.minimum(torch.maximum(-b / (2.0 * torch.where(hump, a, -torch.ones_like(a))), x0), x2),
                          x1).reshape(())
        return torch.where((paired >= self._alpha.size) & (reach > 0.0), top, torch.full_like(top, float("nan")))

    # ── остаток при взгляде ─────────
    def _residual(self, z, seen, P):
        """Остаток шага мира → (необъяснённое на клетку μ, остаток на клетку энергией, впитанное поле, доля объяснённого,
        неожиданность)."""
        torch, _dev = _torch()
        c = self._dev()
        E = z - P                                              # остаток — то, чего предсказание не объяснило
        # доля остатка — относительно самого измерения `|z − P| / |z|`: относительно суммы обоих новизна занижена
        # по построению (два несвязанных поля дают ≈ 0.7), а когерентность у восьми ориентаций даёт ≈ 1/√8 и
        # случайным векторам. Своё предсказание даёт 0, чужое ≥ 1 зажимается в единицу, пустое — ровно 1.
        zz, ee = torch.abs(z).sum(dim=2), torch.abs(E).sum(dim=2)
        mu = torch.where(zz > 1e-9, torch.clamp(ee / torch.clamp(zz, min=1e-12), 0.0, 1.0), torch.ones_like(zz))
        A = torch.where(seen[..., None], P + mu[..., None] * E, P)
        # неожиданность безразмерна энергией вида (иначе зависела бы от контраста кадра); 1.0 — «предсказание
        # бесполезно». Доля мира — по телесному углу клетки, не по счёту: треть клеток лежит в фовее, которую
        # всякий поворот шире её заменяет целиком, и счёт по клеткам мерил бы поворот, а не мир.
        a = c.area64[:, None] * seen
        tot = a.sum()
        some = tot > 0.0
        explained = torch.where(some, 1.0 - (mu.double() * a).sum() / torch.where(some, tot, torch.ones_like(tot)),
                                torch.zeros_like(tot))
        surprise = torch.where(some, (ee.double() * a).sum() / torch.clamp((zz.double() * a).sum(), min=1e-12),
                               torch.zeros_like(tot))
        return mu, ee, A, explained, surprise

    @staticmethod
    def _readings(rot, explained, surprise, moved, delta, mu, ee):
        """Чтения шага одной строкой — то, что едет наружу: поворот · объяснённое · неожиданность · ход тела · радиальный ход
        · необъяснённое · остаток клеток."""
        torch, _dev = _torch()
        return torch.cat((rot, torch.stack((explained, surprise, moved)), delta.reshape(-1), mu.double().reshape(-1),
                          ee.double().reshape(-1)))

    def _step_t(self, io) -> tuple:
        """Шаг поля на устройстве — одна запись на кадр (`_recorded`): геометрия шага (фокус расширения, ось головы, крен),
        ход мира окном и лестницей, ход клетки от фокуса, ход тела, перенос, остаток, впитывание → (что поле ждало, строка
        чтений). `io.args`: приор поворота (2) · крен · охват · фокус расширения (2) · ось головы (2) — в системе взгляда ·
        свой ход вперёд за шаг, разносов."""
        prior, roll, reach = io.args[:2], io.args[2], io.args[3]
        geo = self._geo_t(io.args[4:6], io.args[6:8], roll)
        own = self._own_flow(io.disp, io.seen, geo, io.args[8], io.focal)
        rot, delta = self._motion(io.z, prior, geo, io.win, own)
        moved = self._advance(io.z, io.disp, io.seen, rot, reach, geo, io.focal)
        P = self._transport(self.V, rot, geo, delta=delta)
        mu, ee, A, explained, surprise = self._residual(io.z, io.seen, P)
        self.V.copy_(A)
        return P, self._readings(rot, explained, surprise, moved, delta, mu, ee)

    def _recorded(self, sight, z, seen, disp) -> SimpleNamespace:
        """Шаг поля записан (граф устройства) — на σ источника, живость окна и фокус: входы кадра кладутся в буферы
        записи, запись повторяется, назад едет одна строка чтений. Без видеокарты — тот же шаг прямо."""
        torch, dev = _torch()
        lo, hi = _LADDER[0]
        w = self._window_grid(np.asarray(sight.seen, dtype=bool)[lo:hi].any(axis=1))
        focal = float(sight.focal_px)
        io = self._rec.get(id(w))                                 # запись на окно: взгляд в сторону видит иные кольца
        if io is not None:
            return io
        cuda = dev.type == "cuda"
        io = SimpleNamespace(z=z.clone(), seen=seen.clone(), disp=disp.clone(), win=w, focal=focal,
                             args=torch.zeros(9, dtype=torch.float64, device=dev),
                             host=torch.zeros(9, dtype=torch.float64, pin_memory=cuda), P=None, out=None, graph=None)
        self._rec[id(w)] = io
        if cuda:
            held = self.V.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._step_t(io)                                  # разогрев вне записи
            torch.cuda.current_stream().wait_stream(side)
            self.V.copy_(held)                                    # разогрев поля не двигает
            io.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(io.graph, capture_error_mode="thread_local"):
                io.P, io.out = self._step_t(io)
        return io

    @staticmethod
    def _sight_t(sight) -> tuple:
        """Прямой взгляд там, где его читали (`Sight.dev`: моды, видит ли клетка, диспаритет); у взгляда, собранного не
        глазом, — одна передача туда. Без пары диспаритет — `nan`."""
        torch, dev = _torch()
        if sight.dev is not None:
            z, seen, disp = sight.dev
        else:
            z = torch.as_tensor(np.asarray(sight.z, dtype=np.complex64), device=dev)
            seen = torch.as_tensor(np.asarray(sight.seen, dtype=bool), device=dev)
            disp = None if not sight.paired else torch.as_tensor(np.asarray(sight.disparity, dtype=float), device=dev)
        if disp is None:
            disp = torch.full(tuple(seen.shape), float("nan"), dtype=torch.float64, device=dev)
        return z.to(torch.complex64), seen, disp.to(torch.float64)

    def step(self, sight, turn=None, reach=None, dt: float = 0.0, roll: float = 0.0, eye=(0.0, 0.0), saccade: bool = False,
             forward=(0.0, 0.0), ahead=None) -> dict:
        """Шаг мира, раз на кадр ВЗГЛЯДОМ МИГА (сетчатка там, куда смотрит глаз): прочесть ход мира остатком → перенести →
        сравнить → толкнуть остатком → отдать наверх необъяснённое. Поле шагает там, где живёт (`_recorded`); назад едут
        чтения. Метки осмотра едут с миром и тают, где мир снова удивил, и тают временем (`IOR_TAU_S`).

        `turn` — поворот ГОЛОВЫ за кадр, рад (каналы тела ⊕ шея ⊕ кивок; без него — поворот прошлого шага); `eye` — поворот
        ГЛАЗА в голове за кадр, рад (копия команды: встречный поворот, слежение, поправки посадки) — вместе они приор хода мира
        на сетчатке. `saccade` — глаз прыгнул (акт взгляда дальше фовеи): МАГНО МОЛЧИТ — поле берёт взгляд заново, хода мира
        этот шаг не читает и неожиданности не знает (Burr, Morrone & Ross 1994: при саккаде подавлен именно магно-путь;
        перенос на скачок подменил бы фовею грубой периферией). `forward` — куда идёт тело в системе головы, рад (−шея ⊕ кивок):
        фокус расширения хода; ось головы — там, куда крен вращает содержимое; `ahead` — свой ход вперёд за шаг, разносов глаз
        (отолиты ⊕ прожитый ход тела; без него — ход, прочитанный прошлым шагом): его поток везётся приором. `reach` — сколько
        тело может пройти за кадр, разносов глаз; `roll` — насколько голова наклонилась за шаг; `dt` — секунд мира с прошлого шага. → {`shift` — поворот
        мира в системе ГОЛОВЫ (свой поворот глаза вычтен); `act_residual` — сколько лестница дочитала сверх объявленного
        `turn`; `explained` — доля объяснённого (`nan` — магно молчало); `surprise`; `advance` — ход тела за кадр, разносов;
        `suppressed` — магно молчало}. Что лежит и стоит впереди — у ЗЕМЛИ поля (`ground`)."""
        torch, dev = _torch()
        self._take_sig(sight)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        self._g0 = g
        z, seen, disp = self._sight_t(sight)
        head = (float(turn[0]), float(turn[1])) if turn is not None else (-self._rot[0], -self._rot[1])
        ex, ey = float(eye[0]), float(eye[1])
        prior = (-(head[0] + ex), -(head[1] + ey))            # свой поворот — сдвиг содержимого с обратным знаком
        foe = (float(forward[0]) - g[0], float(forward[1]) - g[1])
        # направление хода от фокуса у клеток этого взгляда — им едут метки и файлы (`shift_at`)
        px, py = cell_dirs(self._ecc, self._alpha)
        vx, vy = px - foe[0], py - foe[1]
        n = np.hypot(vx, vy)
        at = n > 1e-12
        one = np.where(at, n, 1.0)
        self._u = (np.where(at, vx / one, np.cos(self._alpha)[None, :]), np.where(at, vy / one, np.sin(self._alpha)[None, :]))
        shape = (self._ecc.size, self._alpha.size)
        cells = shape[0] * shape[1]
        own = float(ahead) if ahead is not None and ahead == ahead else (self._adv if self._adv == self._adv else 0.0)
        if self.n == 0 or saccade:
            # САККАДА: ПРЕДСКАЗАТЕЛЬНОЕ ПЕРЕНАЗНАЧЕНИЕ (Duhamel, Colby & Goldberg 1992) — копия команды переносит поле на скачок
            #   глаза ⊕ свой ход, и оно ждёт то, что глаз увидит; магно при этом молчит (хода не читает, неожиданности не знает).
            #   Где перенесённое клетку не держит (грубое в тонкое — вес согласия масштабов, из-за края поля), взгляд впитывается
            #   как новое, и остаток там — ландшафту. ⊗ Поле заново на каждой саккаде (09-27, до переназначения): остатком было
            #   всё, что видно, и взгляд тянуло куда попало — на 40° от пути (p50)
            if self.V is None or tuple(self.V.shape) != tuple(z.shape):
                self.V, self._rec = torch.zeros_like(z), {}
            if self.n == 0:
                P = torch.zeros_like(z)
                own_t = torch.zeros(shape, dtype=torch.float64, device=dev)
            else:
                t = torch.as_tensor(np.array([prior[0], prior[1], float(roll), foe[0], foe[1], -g[0], -g[1], own]),
                                    dtype=torch.float64, device=dev)
                geo = self._geo_t(t[3:5], t[5:7], t[2])
                own_t = self._own_flow(disp, seen, geo, t[7], float(sight.focal_px))
                P = self._transport(self.V, t[:2], geo, delta=own_t)
            _mu, ee, A, _ex, _sp = self._residual(z, seen, P)
            self.V.copy_(A)
            self._P0 = P
            self.n += 1
            self._rot, self._roll = (prior[0] + ex, prior[1] + ey), float(roll)
            self._d0, mu = own_t.cpu().numpy(), np.zeros(shape)    # ничего не судилось: метки и файлы не тают остатком
            self._e0 = ee.double().cpu().numpy()
            self._fade(mu, dt)
            self._mu0 = mu
            return {"shift": self._rot, "act_residual": None, "explained": float("nan"), "surprise": 0.0,
                    "advance": float("nan"), "suppressed": True}
        io = self._recorded(sight, z, seen, disp)
        io.z.copy_(z)
        io.seen.copy_(seen)
        io.disp.copy_(disp)
        io.host.numpy()[:] = (prior[0], prior[1], float(roll), float(reach) if reach is not None and reach > 0.0 else -1.0,
                              foe[0], foe[1], -g[0], -g[1], own)
        io.args.copy_(io.host, non_blocking=True)
        if io.graph is not None:
            io.graph.replay()
        else:
            io.P, io.out = self._step_t(io)
        P, out = io.P, io.out
        got = out.cpu().numpy()                                  # одна передача назад — чтения шага
        rot = (float(got[0]) + ex, float(got[1]) + ey)           # поворот мира в системе головы: свой поворот глаза вычтен
        act_res = float(np.hypot(rot[0] + head[0], rot[1] + head[1])) if turn is not None else None
        self._P0 = P
        self.n += 1
        self._rot, self._d0, self._roll = rot, got[5:5 + cells].reshape(shape), float(roll)
        mu = got[5 + cells:5 + 2 * cells].reshape(shape)
        self._fade(mu, dt)
        self._mu0 = mu
        self._e0 = got[5 + 2 * cells:].reshape(shape)
        self._adv = float(got[4])
        return {"shift": rot, "act_residual": act_res, "explained": float(got[2]), "surprise": float(got[3]),
                "advance": float(got[4]), "suppressed": False}

    def _fade(self, mu, dt: float) -> None:
        """Метки осмотра едут с содержимым своим местным ходом, тают там, где мир снова удивил (`mu` — необъяснённое на клетку
        взгляда), и тают временем — торможение возврата у зверя держится секунды, не пока мир не удивит."""
        if not self.acts:
            return
        a = np.asarray(self.acts, dtype=float)
        a[:, :2] += self.shift_at(a[:, :2])
        rr, ss = self._cells(a[:, :2])
        a[:, 2] *= (1.0 - mu[rr, ss]) * float(np.exp(-max(0.0, float(dt)) / IOR_TAU_S))
        for m, row in zip(self.acts, a.tolist()):            # метка — тот же предмет: едет и тает на месте
            m[:] = row
        self.acts = [m for m in self.acts if m[2] > 1e-2]     # учёт, не физика: истаявшее не хранится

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
        высот глаза, стоит ли над дорогой то, что там, и ближняя граница точки вперёд в пределах однозначности пары. Луч клетки
        (ось головы ⊕ её направление) на дальности `R = f/|d|`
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
        # однозначность пары — ±σ клетки в диспаритете, и ближе всего точка может лежать на `f/(|d| + σ)`: вперёд — `x/(1 + R·σ/f)`
        near = x / (1.0 + R * spx / max(float(sight.focal_px), 1e-9))
        return x[keep] / h, y[keep] / h, stands[keep], near[keep] / h

    def seen_lines(self, form, h, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> "tuple | None":
        """ЛИНИИ ДОРОГИ, как их видит путь формы этого кадра (`adapters.eye.Form`), — ЗЕМЛЕ поля (`Ground.lines`): клетки
        земли (пара не нужна: земля плоская по высоте глаза `h`, разносов) — их точка вперёд · вбок, высот глаза, и энергия мод
        вдоль прямой линии потока идущего тела в этой точке (`cos 2·(линия моды − линия потока)`; линии, параллельные ходу, —
        разметка, кромка, край — идут по линиям потока, Lee & Lishman 1977; угол их сведения держит водителя на дороге — Beall &
        Loomis 1996). Разметка — тонкая ФОРМА, её читают мелкие клетки (E₂ = 2.5°): мерено 09-25 на учителе со сносом ±1 м
        (`carla_offset_0922`) на одних кадрах — баланс линий против сноса на прямых r −0.77 у мелких клеток против −0.53 у
        крупных, скачок от тика к тику втрое меньше. Клетки, что смотрят на ближнюю землю, и линии потока в их точках — геометрия
        головы на теле: она считается там же, где лежат моды (на устройстве), каждый кадр — голова живьём движется каждый тик (⊗ до
        09-27 — на хосте, с памятью по позе головы: 2.9 мс на кадр у движущейся головы); наружу едут только клетки ближней земли —
        их точка и энергия. ⊗ Линии крупными клетками (до 09-25): в ближней полосе у 550 клеток единицы клеток, вес близости в
        квадрате отдаёт показание ближайшей — оно блуждало в 0.2…3 раза за треть секунды и у учителя, и у своей ноги. `neck` ·
        `tilt` · `nod` — где голова стоит на теле, рад. None — полоса не задана."""
        if h is None or not h > 0.0:
            return None
        torch, dev = _torch()
        io = self._lines
        key = tuple(form.z.shape)
        if io is None or io.key != key:
            cuda = dev.type == "cuda"
            io = self._lines = SimpleNamespace(
                key=key, form=Form(form.z.clone(), None, None, None, None, form.ecc, form.alpha, (0.0, 0.0), form.geo),
                args=torch.zeros(6, dtype=torch.float64, device=dev),
                host=torch.zeros(6, dtype=torch.float64, pin_memory=cuda), out=None, graph=None)
            self._capture(io, self._lines_t)
        io.form.z.copy_(form.z)
        io.host.numpy()[:] = (float(neck), float(np.cos(tilt)), float(np.sin(tilt)), float(nod), float(form.gaze[0]),
                              float(form.gaze[1]))
        io.args.copy_(io.host, non_blocking=True)
        if io.graph is not None:
            io.graph.replay()
        else:
            io.out = self._lines_t(io)
        pts, near = io.out
        got = pts[:, near].cpu().numpy()                             # одна передача — ближняя земля
        return got[0], got[1], got[2]

    def _lines_t(self, io) -> tuple:
        """Линии ближней земли по буферам записи (`io.form` — мелкие клетки взгляда; `io.args` — шея, cos и sin наклона, кивок,
        взгляд (2), рад) → (точка вперёд · вбок и энергия вдоль линии потока (3, кольца, спицы), смотрит ли клетка на ближнюю
        землю)."""
        torch, _dev = _torch()
        c = self._dev()
        neck, ct, st, nod = io.args[0], io.args[1], io.args[2], io.args[3]
        g = io.form.geo
        n = io.form.z.shape[0]
        ax, ay = io.args[4] + g.ecc[:n, None] * g.ca, io.args[5] + g.ecc[:n, None] * g.sa   # клетки от оси головы
        ax, ay = ax * ct + ay * st, ay * ct - ax * st                 # голова наклонена к плечу — назад в систему тела
        phi, psi = ax + neck, nod - ay
        ground = psi > 0.0
        s = torch.sin(psi)
        rg = torch.where(ground, 1.0 / torch.clamp(s, min=1e-6), torch.full_like(s, float("inf")))   # до земли, высот глаза
        fwd = rg * torch.cos(psi) * torch.cos(phi)
        side = rg * torch.cos(psi) * torch.sin(phi)
        near = ground & (fwd > 0.0) & (fwd <= Ground.LINES[0][1]) & (side.abs() <= Ground.LINES[1][0])
        n = torch.hypot(side, torch.ones_like(side))
        dx, dy = side / n, 1.0 / n                                    # линия потока прямого хода в точке земли
        c2 = 2.0 * ((-c.sin_th64) * dx[..., None] + c.cos_th64 * dy[..., None]) ** 2 - 1.0
        z = io.form.z
        e = torch.clamp(((z.real * z.real + z.imag * z.imag).double() * c2).sum(dim=2), min=0.0)
        return torch.stack([fwd, side, e]), near

    def hold_view(self, form, step: float, moment: float):
        """ВИД ЗА МИГ — что две стороны взгляда говорят порознь (`Form.apart`), удержанное полем: взгляды складываются и
        стекают долей `e^(−step/moment)` за шаг (`moment` — миг, с; закон земли для положения), и тело читает удержанное, а не
        кадр (Игорь 09-25: «брать с сырого кадра неправильно»; ⊗ вид кадра как есть: посул ногам мерцал 0.53 м/с² за тик при
        0.43 обычных, prereg12). Держится там, где его читали (на устройстве), и там же его читают ноги (`muscle.Assoc`: веса
        связи живут с контекстом) — единичный вектор удержанного вида на устройстве (⊗ до 09-27 — на хост каждый миг, 197 тыс.
        чисел, и в памяти пути ног — по такому на каждый шаг охвата). Шаг вида — одна запись устройства на форму взгляда (как и
        линии, `seen_lines`): десятки мелких действий над клетками стоили такту 2 мс вызовов."""
        torch, dev = _torch()
        io = self._view
        key = (tuple(form.z.shape), form.hue is None)
        if io is None or io.key != key:
            cuda = dev.type == "cuda"
            f = Form(form.z.clone(), form.lum.clone(), None if form.hue is None else form.hue.clone(),
                     None if form.hue_read is None else form.hue_read.clone(), form.seen.clone(), form.ecc, form.alpha,
                     (0.0, 0.0), form.geo)
            gm = form.geo
            n = form.z.shape[0]
            io = self._view = SimpleNamespace(
                key=key, form=f, hx=(gm.ecc[:n, None] * gm.ca).contiguous(), hy=(gm.ecc[:n, None] * gm.sa).contiguous(),
                edge=gm.edge[:n + 1].contiguous(), sum=None, weight=torch.zeros((), dtype=torch.float64, device=dev),
                args=torch.zeros(3, dtype=torch.float64, device=dev),
                host=torch.zeros(3, dtype=torch.float64, pin_memory=cuda), out=None, graph=None)
            io.sum = torch.zeros_like(self._head_form(io).apart())
            self._capture(io, self._view_t, (io.sum, io.weight))
        f = io.form
        f.z.copy_(form.z)
        f.lum.copy_(form.lum)
        f.seen.copy_(form.seen)
        if f.hue is not None:
            f.hue.copy_(form.hue)
            f.hue_read.copy_(form.hue_read)
        io.host.numpy()[:] = (float(np.exp(-float(step) / float(moment))), float(form.gaze[0]), float(form.gaze[1]))
        io.args.copy_(io.host, non_blocking=True)
        if io.graph is not None:
            io.graph.replay()
        else:
            io.out = self._view_t(io)
        return io.out.clone()                                         # ноги держат его дольше мига (путь охвата)

    @staticmethod
    def _head_form(io) -> Form:
        """Мелкие клетки взгляда на КАРТЕ ГОЛОВЫ (`io.args[1:3]` — взгляд, рад): клетка головы берёт клетку взгляда, что
        покрывает её направление (кольцо — по краям колец, спица — ближайшая); вне поля взгляда — не видит. Вид порознь сторон —
        о сторонах ТЕЛА, а не взгляда: зеркало держит ось головы, куда бы ни смотрел глаз."""
        torch, _dev = _torch()
        f = io.form
        R, S = f.z.shape[0], f.z.shape[1]
        dx, dy = io.hx - io.args[1], io.hy - io.args[2]
        r = torch.searchsorted(io.edge, torch.hypot(dx, dy).contiguous(), right=True) - 1
        ok = (r >= 0) & (r < R)
        sp = torch.remainder(torch.floor(torch.remainder(torch.atan2(dy, dx), float(TWO_PI)) * (S / float(TWO_PI)) + 0.5).long(),
                             S)
        idx = (torch.clamp(r, 0, R - 1) * S + sp).reshape(-1)

        def take(t):
            return t.reshape(R * S, *t.shape[2:])[idx].reshape(t.shape)
        nan = torch.full_like(f.lum, float("nan"))
        return Form(take(f.z), torch.where(ok, take(f.lum), nan), None if f.hue is None else take(f.hue),
                    None if f.hue_read is None else take(f.hue_read) & ok, take(f.seen) & ok, f.ecc, f.alpha, (0.0, 0.0), f.geo)

    @staticmethod
    def _view_t(io):
        """Шаг вида за миг по буферам записи: вид порознь сторон формы на карте головы вливается в удержанное, удержанное
        стекает долей `io.args[0]` → удержанный вид единичным вектором."""
        torch, _dev = _torch()
        keep = io.args[0]
        io.sum.mul_(keep.float()).add_(InnerEye._head_form(io).apart())
        io.weight.mul_(keep).add_(1.0)
        held = io.sum * (1.0 / io.weight).float()                    # деление на число — умножение на его обратное
        n = torch.linalg.vector_norm(held)
        return torch.where(n > 0.0, held / n, held)

    @staticmethod
    def _capture(io, body, held=()) -> None:
        """Записать `body(io)` графом устройства → `io.graph`, `io.out`: разогрев на боковом потоке (состояние записи `held` он не
        двигает), запись. Без видеокарты — ничего: зовущий делает то же прямо."""
        torch, dev = _torch()
        if dev.type != "cuda":
            return
        kept = [t.clone() for t in held]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            body(io)                                                  # разогрев вне записи
        torch.cuda.current_stream().wait_stream(side)
        for t, k in zip(held, kept):
            t.copy_(k)
        io.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(io.graph, capture_error_mode="thread_local"):
            io.out = body(io)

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
        """Ход мира последнего шага в направлениях `dirs` (k × 2, рад, система головы) → (k × 2): поворот мира в системе головы
        ⊕ крен ⊕ ход вперёд клетки взгляда, что держит направление. Им едут метки осмотра, файлы вещей (`adapters/thing_field`)
        и точка, за которой следит взгляд."""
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
            out[:, 0] += d * self._u[0][ring, spoke]                 # ход вперёд — вдоль луча от фокуса расширения
            out[:, 1] += d * self._u[1][ring, spoke]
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
        что легло в его фовею (фовея сетчатки), и ничего вне её; сумма по актам,
        зажатая единицей. `spare` — направление идущей фиксации (система головы, рад): метки в фовее
        вокруг него не в счёт — торможение тормозит возврат, а не взгляд, который ещё стоит (иначе в потоке фиксация
        сбрасывала бы себя с вещи на следующем кадре)."""
        if not self.acts:
            return np.zeros((self._ecc.size, self._alpha.size), dtype=np.float32)
        a = np.asarray(self.acts, dtype=float)
        if spare is not None:
            a = a[np.hypot(a[:, 0] - float(spare[0]), a[:, 1] - float(spare[1])) > self._fovea]
            if a.shape[0] == 0:
                return np.zeros((self._ecc.size, self._alpha.size), dtype=np.float32)
        cx, cy = cell_dirs(self._ecc, self._alpha, sight.gaze)
        d = np.hypot(cx[..., None] - a[None, None, :, 0], cy[..., None] - a[None, None, :, 1])
        f = (a[None, None, :, 2] * (d <= self._fovea)).sum(axis=2)
        return np.minimum(f, 1.0).astype(np.float32)

    def landscape(self, sight, spare=None, mem=None) -> np.ndarray:
        """Ландшафт саккады при этом взгляде — что манит фовею: остаток (чего поле здесь не объяснило) ⊕ энергия клетки как
        есть (что фовея досмотрит: тонкого остатка грубая клетка знать не может) ⊕ остаток против ПАМЯТИ (`mem` — на клетку
        взгляда, `want_cells`: где раскладка на карте головы расходится с ожидаемой, там мир меняется в место, и туда тянет;
        ожидание входит предсказанием в тех же единицах энергии, а не множителем на ландшафт), без осмотренного; безразмерно
        энергией вида. Остаток берётся у шага мира: ландшафт читают тем же взглядом, каким поле шагнуло (после саккады весь
        взгляд — новое, и манит энергия)."""
        z = np.asarray(sight.z)
        seen = np.asarray(sight.seen, dtype=bool)
        sal = np.where(seen, self._e0 + np.abs(z).sum(axis=2), 0.0)
        if mem is not None:
            sal = sal + np.where(seen, mem, 0.0)
        e = float(np.abs(z).sum(axis=2)[seen].mean()) if seen.any() else 0.0
        if e <= 1e-12:
            return np.zeros_like(sal)
        return (sal / e) * (1.0 - self.inspected(sight, spare))

    # ── карта головы: что взгляд говорит о направлениях головы ─────────────────────────
    def _look_cell(self, x, y) -> tuple:
        """Клетка сетки этого поля вокруг её центра, покрывающая направление (x, y), рад от центра: кольцо — по краям колец,
        спица — ближайшая → (плоский номер, внутри ли поля)."""
        e = np.hypot(x, y)
        a = np.remainder(np.arctan2(y, x), TWO_PI)
        r = np.searchsorted(np.asarray(self.eye._ang[1], dtype=float), e, side="right") - 1
        ok = (r >= 0) & (r < self._ecc.size)
        sp = np.remainder(np.floor(a / (TWO_PI / self._alpha.size) + 0.5).astype(np.int64), self._alpha.size)
        return np.clip(r, 0, self._ecc.size - 1) * self._alpha.size + sp, ok

    def head_view(self, sight) -> SimpleNamespace:
        """КАРТА ГОЛОВЫ — что этот взгляд говорит о направлениях ГОЛОВЫ: крупные клетки сетки головы (та же сетчатка с фовеей
        на оси головы) берут громкость мод, цвет и «видит ли» у клетки взгляда, что покрывает их направление. Сцену узнают за
        одну фиксацию по грубой периферии (Larson & Loschky 2009; PPA — в поясе периферии, где поля широки), и куда бы ни
        смотрел глаз, место одно: раскладка места и ожидание места живут на карте головы. У взгляда по оси головы карта и
        взгляд — одно. → (громкость (R, S, O), цвет (R, S) или None, видит ли (R, S), клетка головы у каждой клетки взгляда
        (R, S; −1 — вне поля) — обратный путь)."""
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        hx, hy = cell_dirs(self._ecc, self._alpha)                     # центры клеток головы
        idx, ok = self._look_cell(hx - g[0], hy - g[1])                # клетка взгляда, покрывающая направление
        z = np.abs(np.asarray(sight.z))
        amp = np.where(ok[..., None], z.reshape(-1, z.shape[2])[idx], 0.0)
        hue = None if sight.hue is None else np.where(ok, np.asarray(sight.hue).reshape(-1)[idx], 0.0)
        seen = ok & np.asarray(sight.seen, dtype=bool).reshape(-1)[idx]
        back, bok = self._look_cell(*cell_dirs(self._ecc, self._alpha, g))   # клетки взгляда в системе головы
        return SimpleNamespace(amp=amp, hue=hue, seen=seen, back=np.where(bok, back, -1))

    def want_cells(self, hv, want) -> "np.ndarray | None":
        """Ожидание места против нынешней раскладки — на карте головы (`hv`, внешняя треть её колец: громкость мод единичным
        вектором, как у раскладки места), назад на клетки взгляда, каждой — её клетки головы: где раскладка расходится с
        ожидаемой, там мир меняется в место (слагаемым ландшафта, `landscape`). None — ожидания нет."""
        if want is None:
            return None
        lo = _BAND_EDGES[2]
        a = hv.amp[lo:].ravel()
        w = np.asarray(want, dtype=float).ravel()[:a.size]
        na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
        if not (na > 1e-9 and nw > 1e-9 and w.size == a.size):
            return None
        mem = np.zeros(hv.amp.shape[:2])
        mem[lo:] = (na * np.abs(a / na - w / nw)).reshape(hv.amp[lo:].shape).sum(axis=2)
        return np.where(hv.back >= 0, mem.reshape(-1)[np.maximum(hv.back, 0)], 0.0)

