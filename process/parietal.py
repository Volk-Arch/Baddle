"""ТЕМЕННАЯ КОРА — БЛИЖНЕЕ ПРОСТРАНСТВО ТЕЛА: что лежит и стоит вокруг, в системе ТЕЛА, в высотах глаза (вперёд · вбок). У мозга
это другой орган, чем ретинотопное поле: MT/MST держат то, что в поле зрения, а пространство вокруг тела для действия держится
в системе тела — теменная кора (peripersonal space: VIP, F4 — Graziano & Gross; кошка помнит препятствие, через которое
перешагнула передними лапами, и проносит над ним задние, не видя его, — McVea & Pearson 2009; Drew & Marigold 2015). Игорь
09-28: «делай теменную кору». Кормится ОРГАНОМ, а не кадром: дальностью, которую держит стоячее поле (`InnerEye.R` — пара едет
с содержимым), и мелкими клетками мига на ближней земле (линии дороги). Руки и ноги читают только её (`read`).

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

#: БЛИЖНИЙ ПОЯС, где тело читает линии дороги (`Parietal.read`): вперёд, высот глаза, — ближняя точка водителя (Land & Horwood
#:   1995: ближняя дорога держит положение); его середина — та даль, на которой центровка просит курс (`Wheel._senses`)
NEAR_BAND = (2.0, 5.0)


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

    #: сетка слоя: (вперёд от, до, шаг), (вбок до, шаг) — высот глаза; линиям — ближний пояс с запасом, стоящему — даль пары
    LINES = ((0.0, 6.0, 0.1), (3.5, 0.1))
    STANDS = ((0.0, 40.0, 0.25), (8.0, 0.25))

    def __init__(self):
        self.lines = _Layer(*Parietal.LINES)
        self.stands = _Layer(*Parietal.STANDS)
        self.seen = _Layer(*Parietal.STANDS)                      # сколько клеток сетчатки смотрело сюда за взгляд
        self.front = 0.0                                          # где перёд тела, высот глаза вперёд от глаза: ближе — само тело
        self._rec = None                                          # запись линий ближней земли — на форму взгляда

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

    def read(self, bend: float = 0.0) -> tuple:
        """Чувства тела из пространства → (линии слева, линии справа — энергия вдоль хода в ближнем поясе, 2…5 высот глаза вперёд
        и 0.2…3 вбок, с весом близости в квадрате, 1/высота²; свободная дальность до стоящего в полосе, высот глаза — `inf`
        чисто, `nan` пара ещё не видела; тяга левой и правой руки — углом обхода, рад: стоящее справа в полосе тянет левую руку,
        стоящее слева — правую, `atan2(1 − |y|, x)`: на сколько повернуть курс, чтобы ось тела прошла его на полуширине полосы;
        поток левого и правого бока — сильнейший угловой поток стоящего вне полосы на единицу хода, `|y|/(x² + y²)`, 1/высота:
        так течёт по сетчатке стоящее сбоку у идущего тела, Srinivasan 1991; близость того, что видит пара, — средняя обратная
        дальность пространства, взвешенная тем, сколько сетчатки туда смотрело (`seen`), 1/высота: ход на неё — поток сцены, каким
        его видит сетчатка, — `nan`, пока пара не видела ничего). Полоса — ±1 высота глаза вбок от дуги намерения `bend`
        (1/высота глаза, копия намерения рук): `y − bend·x²/2`. Стоит там, где это видели не реже половины взглядов и хотя бы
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

    def live(self, sight, held, body, took, step_s: float, lane: float, head, law, own, moment: float, bend: float) -> dict:
        """ШАГ ПРОСТРАНСТВА: тело сделало свой шаг (путь ⊕ поворот каналов `took`) — пространство едет его ходом; что держит поле
        этим взглядом (`held` — дальность по лучу на клетках взгляда, разносов, `InnerEye.R`) и что мелкие клетки мига видят на
        ближней земле — в него; наружу — чувства тела (линии, свободная дальность, тяги рук, бока, поток сцены). Взгляды клетки
        стекают по времени (`carry`): у линий — за МИГ (`moment`, 0.2 с), у стоящего — за время, за которое тело своим прожитым
        ходом `own` (м/с) дошло бы до него. `lane` — высота глаза, разносов; `head` — (шея, наклон, кивок), рад; `law` — закон
        источника (перёд тела `nose`, м); `bend` — дуга намерения рук, 1/м."""
        eye_h = float(lane) * float(body.baseline)                  # высота глаза, м
        # перёд тела — геометрия тела из закона источника (как высота глаза); не объявлен — тела впереди глаза нет
        front = float(law["nose"]) / eye_h if "nose" in law else 0.0
        self.carry(float(body.moved) / eye_h, float(took[0]), step_s, moment, float(own) / eye_h if own else None, front)
        seen = Parietal.stands_of(held, sight.gaze, sight.sigma, lane, *head)
        if seen is not None:
            self.see_stands(*seen)
        lines = self.lines_of(sight.fine, lane, *head)
        if lines is not None:
            self.lines.see(lines[0], lines[1], lines[2], total=True)
        # полоса тела гнётся по дуге, которой руки намерены идти (копия намерения рук, 1/м → 1/высота глаза)
        line_l, line_r, free, pull_l, pull_r, flank_l, flank_r, near = self.read(float(bend) * eye_h)
        out = {"lines": (line_l, line_r), "free": free * eye_h if free == free else float("nan"),   # высот глаза → м
               "pull": (pull_l, pull_r), "flanks": (flank_l / eye_h, flank_r / eye_h)}           # 1/высота глаза → 1/м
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
