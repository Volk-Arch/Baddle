"""ТЕМЕННАЯ КОРА — БЛИЖНЕЕ ПРОСТРАНСТВО ТЕЛА: что лежит и стоит вокруг, в системе ТЕЛА, в высотах глаза (вперёд · вбок). У мозга
это другой орган, чем ретинотопное поле: MT/MST держат то, что в поле зрения, а пространство вокруг тела для действия держится
в системе тела — теменная кора (peripersonal space: VIP, F4 — Graziano & Gross; кошка помнит препятствие, через которое
перешагнула передними лапами, и проносит над ним задние, не видя его, — McVea & Pearson 2009; Drew & Marigold 2015). Игорь
09-28: «делай теменную кору». Кормится ОРГАНОМ, а не кадром: дальностью, которую держит стоячее поле (`InnerEye.R` — пара едет
с содержимым), и мелкими клетками мига на земле (линии дороги). Руки, ноги и взгляд читают её ОДНИМ чтением — ПОЛЕМ ДУГ (`field`):
где открыто и как быстро схлопывается (Игорь 09-28: «всё должно читаться со стоячего поля или теменной — это всё чтения поля,
скоростные рефлекторные»; поле безопасной езды — Gibson & Crooks 1938; одна карта тектума ведёт глаза, ориентирование и
избегание — Saitoh, Ménard & Grillner 2007; курс тянет открытое и отталкивает близкое — Fajen & Warren 2003).

Тело прошло и повернуло — неподвижный мир уехал назад и повернулся: пространство переносится своим ходом (`carry`: путь ⊕
поворот каналов), а увиденное ложится в свои клетки — линии дороги с тонкого пути (форма, `lines`), стоящее и дорога с дальности
поля (`stands`), и сколько сетчатки туда смотрело (`seen` — вес её дальности в потоке сцены). Клетка держит СРЕДНЕЕ того, что о
ней видели, и взгляды стекают по времени (`relax`) — релаксация поля: «поле отпускает, когда давление ушло, — по времени»
(`docs/wave-operations.ru.md` §9). Линии — за МИГ: ближний пояс виден каждый кадр, вспышка одного взгляда тонет в соседних,
переменившееся видно через миг. Стоящее — за время, за которое тело своим ходом дошло бы до него (время до касания, Lee 1976):
далёкое держится, пока до него далеко, и подтверждается по мере подхода, ближнее отпускается быстро (но его и видно каждый
кадр); быстрее мига — никогда. Так пространство держит и то, что ушло из поля зрения — вбок, в моно-периферию широкой камеры,
где пары нет, или в грубые клетки, когда взгляд ушёл: ретинотопное поле этого не держит (⊗ 09-28 — растворить ближнее
пространство в стоячем поле: бока пропали, p90 0.002 против 0.07; свободная дальность у тела, живущего запись, — 12% тиков
против 50%). СВОЯ ДЛИНА ТЕЛА — НЕ МИР: в своей полосе ближе своего переда (`front`, закон источника `nose`) лежит само тело —
свой капот пара видит стоящим, — и туда пространство не берёт ничего; перенесённое ходом за перёд отпускается: тело прошло
сквозь него без удара — его там не было.
⊗ Сырая пара мига вместо дальности поля (до 09-28): ложное стоящее у капота и мерцание — педаль по свободной дальности держала
бы ниже позы учителя в 4% шагов записи кольца.
⊗ Чувства из сырого кадра (до 09-25): дальность до стоящего скакала в 2…3.7 раза за тик, тяги рук вспыхивали на тик-два,
линии блуждали в 0.2…3 раза — и у учителя; ноги меняли газ на тормоз в 18…32% тиков, руки строчили 108 актов в минуту.
⊗ Без своей длины (prereg12, 09-25 живьём): ложное стоящее у капота и стоящее, идущее вместе с телом, переносилось ходом
внутрь тела — у учителя на 10% тиков «свободно» 0.28…0.65 м при переде 1.1 м, норма набегания вышла 4.7·10⁹ 1/с, и ноги
своего тела перестали видеть то, что впереди (18 ударов о машины за 120 с).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np

from core.suppression_posterior import HALF_SATURATED

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом (вперёд, высот глаза; ближняя точка водителя — Land & Horwood 1995): с
#:   неё поле дуг начинает путь (ближе — капот и то, чего глаз под телом не видит)
NEAR_POINT = 2.0
#: ПОЛЕ ДУГ — популяция путей, которые тело может пройти: кривизна дуги, 1/высота глаза (±0.12 — радиус 8 высот; угол кольца
#:   ~0.06; поворот на перекрёстке — намерение памяти, не рефлекс, `planning/rejected.md`); клетка карты — её нейрон. Густо у
#:   прямой, реже к краю (квадрат равномерной сетки — как популяция хода тела у стоячего поля): ровный шаг 0.005 уводил соседнюю
#:   с прямой дугу на 4 м вбок за 50 м — объезд дальнего стоящего и держание полосы вдали не различались (стенд 09-28); вес
#:   нейрона — ширина его клетки (`ARC_W`), иначе густота у прямой тянула бы популяцию счётом, а не мерой
_Q = np.linspace(-1.0, 1.0, 49)
ARCS = 0.12 * np.sign(_Q) * _Q * _Q
ARC_W = np.gradient(ARCS)
#: ТЕЛО на дуге — ±½ высоты глаза вбок (линия под ним — край своей земли); что стоит в ±1 высоте от его пути — у него на пути
#:   (полоса тела)
BODY_HALF, LANE_HALF = 0.5, 1.0


def across(half: float, cell: float) -> np.ndarray:
    """Поперёк коридора ±`half` — по центру каждой клетки слоя, что в нём лежит (шаг слоя `cell`): коридор — ровно те клетки,
    что внутри, как у полосы, которую переносом чистит своё тело и не берёт пара. ⊗ Девять точек на ±1 с краями на самой
    границе (09-28 живьём): правая крайняя падала в клетку уже за полосой, где жил край капота, — набегание у бампера
    раздуло норму ног, охват поля упал в полметра, поле молчало."""
    n = int(round(2.0 * half / cell))
    return (np.arange(n) + 0.5) * cell - half


def reach_of(pace: float, loom_limit) -> float:
    """ОХВАТ ПОЛЯ ДУГ, м: докуда тело дойдёт своим ходом `pace` (м/с) за прожитое время до касания (`Cerebellum.loom_limit`,
    1/с); не прожито или тело стоит — всё пространство (`inf`)."""
    return float(pace) / float(loom_limit) if loom_limit and pace > 0.0 else float("inf")


def ask_of(toward: float, insist: float, norm) -> "float | None":
    """СПРОС ПОЛЯ — куда открыто (`toward`), в мере прожитой настойчивости (`norm` — `Cerebellum.insist_limit`): поле,
    настаивающее как обычно настаивает, когда настаивает (изгиб, стоящее на пути), просит всю дугу, ровное — почти ничего
    (мерено 09-28 на записи кольца: без меры на прямых p50 0.013 1/м, в мере — 0.006, в изгибах величина 0.84…1.1 поворота
    учителя). Мера не прожита — спроса нет (None)."""
    return float(toward) * min(1.0, float(insist) / float(norm)) if norm else None


class _Layer:
    """Слой пространства: сумма и число взглядов на клетку сетки (вперёд · вбок, высот глаза) — среднее того, что там видели."""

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


class Parietal:
    """Ближнее пространство тела: слои линий, стоящего и того, сколько сетчатки туда смотрело; перёд тела; чтения органа в
    него — дальность стоячего поля и мелкие клетки мига."""

    #: сетка слоя: (вперёд от, до, шаг), (вбок до, шаг) — высот глаза; линиям — до дальней точки (дальняя земля 10…16 высот несёт
    #:   изгиб: центр линий против поворота тела через секунду r −0.60 на записи кольца, ближняя 2…5 — −0.36), стоящему — даль пары
    LINES = ((0.0, 16.0, 0.1), (3.5, 0.1))
    STANDS = ((0.0, 40.0, 0.25), (8.0, 0.25))

    def __init__(self):
        self.lines = _Layer(*Parietal.LINES)
        self.stands = _Layer(*Parietal.STANDS)
        self.seen = _Layer(*Parietal.STANDS)                      # сколько клеток сетчатки смотрело сюда за взгляд
        self.front = 0.0                                          # где перёд тела, высот глаза вперёд от глаза: ближе — само тело
        self._rec = None                                          # запись линий ближней земли — на форму взгляда
        self._arcs = None                                         # клетки слоёв под коридорами дуг поля — геометрия карты, раз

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
        """Взгляд этого кадра на дальность поля — в стоящее (среднее: стоит ли) и в то, сколько сетчатки туда смотрело (сумма
        клеток). Что в своей полосе может лежать ближе переда в пределах однозначности пары (`near` — ближняя граница точки
        вперёд, высот глаза), может быть и самим телом: край своего капота пара читает то ближе, то дальше переда, — это не мир.
        ⊗ Только ближе переда (prereg13 живьём): край капота, прочитанный на 0.2…0.3 м дальше бампера, стоял в полосе на 10%
        тиков учителя — норма набегания 32.9 1/с."""
        x, y = np.asarray(x), np.asarray(y)
        world = ~((np.asarray(near) < self.front) & (np.abs(y) <= 1.0))
        self.stands.see(x[world], y[world], np.asarray(stands, dtype=float)[world], total=False)
        self.seen.see(x[world], y[world], np.ones(int(world.sum())), total=True)

    def _arcs_geo(self) -> SimpleNamespace:
        """Клетки слоёв под коридорами дуг поля (`ARCS`) — геометрия карты, раз на пространство: путь вдоль дуги шагом клетки
        стоящего до конца его сетки; поперёк — полоса тела (±`LANE_HALF`) на сетке стоящего и само тело (±`BODY_HALF`) на
        сетке линий."""
        g = self._arcs
        if g is not None:
            return g
        st, la = self.stands, self.lines
        step = float(st.dx)
        s = np.arange(step, float(st.x0 + st.nx * st.dx) + 1e-9, step)
        k = ARCS[:, None]
        ks = k * s[None, :]
        flat = np.abs(k) < 1e-9
        x = np.where(flat, s[None, :], np.sin(ks) / np.where(flat, 1.0, k))
        y = np.where(flat, 0.5 * k * s[None, :] ** 2, (1.0 - np.cos(ks)) / np.where(flat, 1.0, k))
        nx, ny = -np.sin(ks)[..., None], np.cos(ks)[..., None]

        def cells(layer, half):
            off = across(half, layer.dy)
            px, py = x[..., None] + off * nx, y[..., None] + off * ny
            v = np.floor((px - layer.x0) / layer.dx).astype(np.int64)
            u = np.floor((py - layer.y0) / layer.dy).astype(np.int64)
            ok = (v >= 0) & (v < layer.nx) & (u >= 0) & (u < layer.ny)
            return np.where(ok, v, 0), np.where(ok, u, 0), ok
        g = self._arcs = SimpleNamespace(s=s, step=step, lane=cells(st, LANE_HALF), body=cells(la, BODY_HALF))
        return g

    def field(self, reach: float, arc: float) -> tuple:
        """ПОЛЕ ДУГ — ГДЕ ОТКРЫТО И КАК БЫСТРО СХЛОПЫВАЕТСЯ: одно чтение пространства для рук, ног и взгляда. Каждая дуга, которую
        тело может пройти (`ARCS`), платит за то, что её коридор встречает на пути от ближней точки (`NEAR_POINT`, не ближе
        переда) до охвата `reach` (высот глаза; время до касания своим ходом): долю ширины полосы тела под стоящим и половину
        доли ширины самого тела на линии (линия — мягкий край своей земли: дуга за ней открыта вполовину), и всякая встреча
        стоит тем больше, чем она ближе (1/путь — закон набегания, Lee 1976). Открытость дуги — `1/(1 + цена)`; куда открыто
        — популяционный вектор дуг, открытых СВЕРХ ОБЫЧНОГО (тот же закон, что у саккады, `saccade.gaze_process`: среднее
        популяции, не победитель — Lee, Rohrer & Sparks 1988); НАСТОЙЧИВОСТЬ — доля открытости сверх обычного во всей: ровное
        поле (всё открыто или всё закрыто) не настаивает ни на чём. Стоит там, где это видели не реже половины взглядов и хотя
        бы на пол-взгляда за последний миг; линия — клетка, где энергия вдоль хода не ниже половины сильнейшей в пространстве
        (99-й перцентиль видевших клеток: масштаб — у самого поля). Мерено 09-28 на записи кольца (открытая дуга против поворота
        учителя): знак в изгибах 92%, r +0.52, на прямых p50 0.006 1/м в мере прожитой настойчивости; судья карты мира
        (`road_arcs_probe`) — PASS обоих кругов против FAIL прежних рук. ⊗ «Невиданное — не свободно» (клетка, куда сетчатка
        смотрела меньше половины взгляда, закрывает дугу): всё закрыто в 4 м; ⊗ коридор линий в полосу тела (±1): всякая дуга
        касается линий с первого шага; ⊗ линии на оси тела без его ширины — знак 85%, r +0.32; ⊗ простор по популяции дуг
        СЫРОЙ ПАРОЙ без края своей земли (09-19…20, `planning/rejected.md`): вне прямой полосы пара слепа, плоский край не
        виден. `arc` — дуга, которой тело идёт сейчас (поворот каналов на путь), 1/высота: по ней — свободная дальность ногам.
        → (куда открыто — кривизна, 1/высота глаза; настойчивость 0…1; свободная дальность по своей дуге до стоящего в полосе,
        высот глаза — `inf` чисто, `nan` пара ещё не видела; край своей земли по своей дуге — через сколько высот глаза тело на
        ней ляжет на линию, `inf` — не ляжет в пространстве, `nan` — линий не видели; близость того, что видит пара — средняя обратная дальность,
        взвешенная тем, сколько сетчатки туда смотрело, 1/высота: ход на неё — поток сцены; `nan`, пока пара не видела ничего)."""
        g = self._arcs_geo()
        st, la = self.stands, self.lines
        stand = (st.sum >= HALF_SATURATED) & (st.mean() >= HALF_SATURATED)
        lm = la.mean()
        looked = la.n >= HALF_SATURATED                              # хотя бы пол-взгляда (перенос размазывает клетки)
        ref = float(np.percentile(lm[looked], 99)) if looked.any() else 0.0
        line = looked & (lm >= HALF_SATURATED * ref) if ref > 0.0 else np.zeros(looked.shape, dtype=bool)
        (sv, su, sok), (lv, lu, lok) = g.lane, g.body
        s = g.s
        walk = (s >= max(self.front, NEAR_POINT)) & (s <= float(reach))
        # СКОЛЬКО ДУГИ ОТКРЫТО: её полосу проходит то, что не стоит, — каждое стоящее отнимает свою долю ширины от всего, что
        #   дальше (стена поперёк — ноль, одиночная клетка — девятую часть, машина в трети полосы на свою длину — почти всё); за
        #   линией, которой тело коснулось, земля уже не своя — остаток открыт вполовину
        passing = np.cumprod(1.0 - (stand[sv, su] & sok).mean(axis=2) * walk[None, :], axis=1)
        beyond = np.maximum.accumulate((line[lv, lu] & lok).any(axis=2) & walk[None, :], axis=1)
        opened = (passing * np.where(beyond, HALF_SATURATED, 1.0) * walk[None, :]).sum(axis=1) * g.step
        over = np.clip(opened - float((opened * ARC_W).sum() / ARC_W.sum()), 0.0, None) * ARC_W
        tot, whole = float(over.sum()), float((opened * ARC_W).sum())
        toward = float((over * ARCS).sum() / tot) if tot > 0.0 else 0.0
        # охват не дотянулся до ближней точки (тело трогается или стоит — дойдёт раньше, чем глаз видит землю): поле молчит
        insist = tot / whole if whole > 0.0 else 0.0
        # НОГАМ — по дуге, которой тело идёт сейчас: как скоро её полоса встретит стоящее (свободная дальность) и как скоро
        #   тело на ней покинет свою землю (линия под ним — время до пересечения линии, Godthelp 1984)
        ks = float(arc) * s
        flat = abs(float(arc)) < 1e-9
        x = s if flat else np.sin(ks) / float(arc)
        y = 0.5 * float(arc) * s * s if flat else (1.0 - np.cos(ks)) / float(arc)

        def first(layer, mask, half, start):
            off = across(half, layer.dy)[None, :]
            px = x[:, None] - off * np.sin(ks)[:, None]
            py = y[:, None] + off * np.cos(ks)[:, None]
            v = np.floor((px - layer.x0) / layer.dx).astype(np.int64)
            u = np.floor((py - layer.y0) / layer.dy).astype(np.int64)
            ok = (v >= 0) & (v < layer.nx) & (u >= 0) & (u < layer.ny)
            hit = (mask[np.where(ok, v, 0), np.where(ok, u, 0)] & ok).any(axis=1) & (s >= start)
            return float(s[hit.argmax()]) if hit.any() else float("inf")
        # своя длина тела — не мир: путь ногам — от переда (⊗ от глаза, 09-28 живьём: стоящее у края полосы в 0.75 м от глаза —
        #   внутри своего переда 1.2 м — давало набегание 10¹⁰, норма набегания учителя отравилась им, охват поля упал в ноль,
        #   и поле молчало в 94% тиков)
        free = first(st, stand, LANE_HALF, self.front) if (st.n > 0.0).any() else float("nan")
        edge = first(la, line, BODY_HALF, NEAR_POINT) if looked.any() else float("nan")
        pts = self.seen.sum
        near = (float((pts / np.hypot(np.broadcast_to(st.x, pts.shape), st.y)).sum() / pts.sum()) if pts.sum() > 0.0
                else float("nan"))
        return toward, insist, free, edge, near

    def live(self, sight, held, body, took, step_s: float, lane: float, head, law, own, moment: float, reach: float) -> dict:
        """ШАГ ПРОСТРАНСТВА: тело сделало свой шаг (путь ⊕ поворот каналов `took`) — пространство едет его ходом; что держит поле
        этим взглядом (`held` — дальность по лучу на клетках взгляда, разносов, `InnerEye.R`) и что мелкие клетки мига видят на
        земле — в него; наружу — ПОЛЕ ДУГ (`field`: куда открыто, 1/м, и насколько поле на этом настаивает; свободная дальность
        и край своей земли по своей дуге, м; поток сцены). Взгляды клетки стекают по времени (`carry`): у линий — за МИГ (`moment`, 0.2 с), у
        стоящего — за время, за которое тело своим прожитым ходом `own` (м/с) дошло бы до него. `lane` — высота глаза, разносов;
        `head` — (шея, наклон, кивок), рад; `law` — закон источника (перёд тела `nose`, м); `reach` — охват поля, м: докуда тело
        дойдёт за своё прожитое время до касания (`inf` — не прожито). ⊗ Полоса, гнутая намерением рук, и чтения порознь —
        линии слева и справа (уставка центровки), тяги рук углом обхода, бока (до 09-28): между полем и звеньями стояли органы-
        алгоритмы (посул, уставка, акт); поле дуг несёт и изгиб, и полосу, и объезд одним чтением."""
        eye_h = float(lane) * float(body.baseline)                  # высота глаза, м
        # перёд тела — геометрия тела из закона источника (как высота глаза); не объявлен — тела впереди глаза нет
        front = float(law["nose"]) / eye_h if "nose" in law else 0.0
        moved = float(body.moved) / eye_h
        self.carry(moved, float(took[0]), step_s, moment, float(own) / eye_h if own else None, front)
        seen = Parietal.stands_of(held, sight.gaze, sight.sigma, lane, *head)
        if seen is not None:
            self.see_stands(*seen)
        lines = self.lines_of(sight.fine, lane, *head)
        if lines is not None:
            self.lines.see(lines[0], lines[1], lines[2], total=True)
        # дуга, которой тело идёт сейчас, — поворот каналов на путь шага (стоящее — прямо)
        arc = float(took[0]) / moved if moved > 0.0 else 0.0
        toward, insist, free, edge, near = self.field(float(reach) / eye_h, arc)
        out = {"open": toward / eye_h, "insist": insist,                                   # 1/высота глаза → 1/м
               "free": free * eye_h if free == free else float("nan"),                    # высот глаза → м
               "edge": edge * eye_h if edge == edge else float("nan")}
        if body.v == body.v and near == near:
            # ПОТОК СЦЕНЫ — того же рода, что набегание (ход / дальность), но по всему, что видит пара, не по полосе: в узком
            #   месте он велик при том же ходе — второе чувство ног (`Wheel._feet`); близость — пространства, взвешенная сетчаткой.
            #   ⊗ Медиана дальности пары кадра (до 09-25): порядковая статистика по сырому кадру, 18% за тик (p90, запись кольца)
            out["flow"] = max(0.0, float(body.v)) * near / eye_h
        return out

    # ── чтения органа — в пространство ─────────────────────────────────────────────────────────
    @staticmethod
    def stands_of(held, gaze, sigma, h, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> "tuple | None":
        """Что держит поле этим взглядом на земле вокруг: точки впереди тела, вперёд · вбок, высот глаза, стоит ли над дорогой то,
        что там, и ближняя граница точки вперёд в пределах однозначности пары. `held` — дальность, которую держит стоячее поле,
        по лучу клетки (разносов; `nan` — не знает; `InnerEye.R`); луч клетки — ось головы ⊕ её направление при взгляде `gaze`;
        клетка под горизонтом на угол ψ стоит над дорогой на `h − R·sin ψ` и считается стоящей, когда это больше того, что глаз
        может спутать с дорогой: ширины клетки на этой дальности (`R·w`) ⊕ однозначности пары в дальности (`R·Z·σ·sin ψ`, σ —
        огибающая клетки в тангенсе угла, `sigma`; `Z` — глубина по оси пары) — одного полупикселя мало, повторная текстура
        дороги в периферии читается ближе; над горизонтом всё стоит (не выше глаза на его высоту); прочее под горизонтом —
        дорога. `h` — высота глаза источника, разносов; `neck` · `tilt` · `nod` — где голова стоит на теле, рад: пространство
        спрашивается от оси ТЕЛА. None — поле дальности не знает."""
        from adapters.eye import cell_dirs, default_eye
        if h is None or not h > 0.0 or held is None:
            return None
        R = np.asarray(held, dtype=float)
        ok = np.isfinite(R)
        if not ok.any():
            return None
        eye = default_eye()
        hx, hy = cell_dirs(np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye._alpha, dtype=float), gaze)
        ray = np.sqrt(1.0 + np.tan(hx) ** 2 + np.tan(hy) ** 2)         # луч клетки длиннее глубины по оси пары
        ct, st = np.cos(float(tilt)), np.sin(float(tilt))              # голова наклонена к плечу — назад в систему тела
        ax, ay = hx * ct + hy * st, hy * ct - hx * st
        phi = ax[ok] + float(neck)                                     # угол луча вправо — от оси ТЕЛА (голова стоит на шее)
        psi = float(nod) - ay[ok]                                      # …вниз (у сетки +y — вверх: `_grid.to_px`; кивок — вниз)
        r = R[ok]
        Z = r / ray[ok]
        x = r * np.cos(psi) * np.cos(phi)                              # вперёд
        y = r * np.cos(psi) * np.sin(phi)                              # вбок, вправо — плюс
        wd = np.broadcast_to(np.diff(np.asarray(eye._ang[1], dtype=float))[:, None], ok.shape)[ok]
        sg = np.broadcast_to(np.asarray(sigma, dtype=float)[:, None], ok.shape)[ok]
        s = np.maximum(np.sin(psi), 0.0)
        blur = r * wd + r * Z * sg * s
        stands = (h - r * s > blur) & (r * np.sin(psi) >= -h)          # над дорогой выше, чем глаз путает, и не выше глаза на h
        keep = (x > 0.0) & (stands | (psi > 0.0))                      # впереди: стоящее — или дорога под горизонтом
        # однозначность пары — ±σ клетки в диспаритете, и ближе всего точка может лежать на `1/(|d| + σ)`: вперёд — `x/(1 + Z·σ)`
        near = x / (1.0 + Z * sg)
        return x[keep] / h, y[keep] / h, stands[keep], near[keep] / h

    def lines_of(self, form, h, neck: float = 0.0, tilt: float = 0.0, nod: float = 0.0) -> "tuple | None":
        """ЛИНИИ ДОРОГИ, как их видит путь формы этого кадра (`adapters.eye.Form`): клетки земли (пара не нужна: земля плоская по
        высоте глаза `h`, разносов) — их точка вперёд · вбок, высот глаза, и энергия мод вдоль прямой линии потока идущего тела в
        этой точке (`cos 2·(линия моды − линия потока)`; линии, параллельные ходу, — разметка, кромка, край — идут по линиям
        потока, Lee & Lishman 1977; угол их сведения держит водителя на дороге — Beall & Loomis 1996). Разметка — тонкая ФОРМА,
        её читают мелкие клетки (E₂ = 2.5°): мерено 09-25 на учителе со сносом ±1 м (`carla_offset_0922`) на одних кадрах —
        баланс линий против сноса на прямых r −0.77 у мелких клеток против −0.53 у крупных, скачок от тика к тику втрое меньше.
        Клетки, что смотрят на ближнюю землю, и линии потока в их точках — геометрия головы на теле: она считается там же, где
        лежат моды (на устройстве), каждый кадр — голова живьём движется каждый тик; наружу едут только клетки ближней земли —
        их точка и энергия. ⊗ Линии крупными клетками (до 09-25): в ближней полосе у 550 клеток единицы клеток, вес близости в
        квадрате отдаёт показание ближайшей — оно блуждало в 0.2…3 раза за треть секунды и у учителя, и у своей ноги. `neck` ·
        `tilt` · `nod` — где голова стоит на теле, рад. None — полоса не задана."""
        from adapters.device import capture, replay
        from adapters.eye import Form, _torch, default_eye
        if h is None or not h > 0.0:
            return None
        torch, dev = _torch()
        io = self._rec
        key = tuple(form.z.shape)
        if io is None or io.key != key:
            cuda = dev.type == "cuda"
            th = np.asarray(default_eye()._theta, dtype=float)
            io = self._rec = SimpleNamespace(
                key=key, form=Form(form.z.clone(), None, None, None, None, form.ecc, form.alpha, (0.0, 0.0), form.geo),
                cos_th=torch.as_tensor(np.ascontiguousarray(np.cos(th)), dtype=torch.float64, device=dev),
                sin_th=torch.as_tensor(np.ascontiguousarray(np.sin(th)), dtype=torch.float64, device=dev),
                args=torch.zeros(6, dtype=torch.float64, device=dev),
                host=torch.zeros(6, dtype=torch.float64, pin_memory=cuda), out=None, graph=None, body=Parietal._lines_t)
            capture(io, Parietal._lines_t)
        io.form.z.copy_(form.z)
        io.host.numpy()[:] = (float(neck), float(np.cos(tilt)), float(np.sin(tilt)), float(nod), float(form.gaze[0]),
                              float(form.gaze[1]))
        io.args.copy_(io.host, non_blocking=True)
        pts, near = replay(io)
        got = pts[:, near].cpu().numpy()                             # одна передача — ближняя земля
        return got[0], got[1], got[2]

    @staticmethod
    def _lines_t(io) -> tuple:
        """Линии ближней земли по буферам записи (`io.form` — мелкие клетки взгляда; `io.args` — шея, cos и sin наклона, кивок,
        взгляд (2), рад) → (точка вперёд · вбок и энергия вдоль линии потока (3, кольца, спицы), смотрит ли клетка на ближнюю
        землю)."""
        from adapters.eye import _torch
        torch, _dev = _torch()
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
        near = ground & (fwd > 0.0) & (fwd <= Parietal.LINES[0][1]) & (side.abs() <= Parietal.LINES[1][0])
        n = torch.hypot(side, torch.ones_like(side))
        dx, dy = side / n, 1.0 / n                                    # линия потока прямого хода в точке земли
        c2 = 2.0 * ((-io.sin_th) * dx[..., None] + io.cos_th * dy[..., None]) ** 2 - 1.0
        z = io.form.z
        e = torch.clamp(((z.real * z.real + z.imag * z.imag).double() * c2).sum(dim=2), min=0.0)
        return torch.stack([fwd, side, e]), near
