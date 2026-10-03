"""СВОЙ КОНУС — пространство тела, которое живёт само (Игорь 10-03: «светвой конус… чтобы не пересчитывался, а жил отдельно,
даже с закрытыми глазами»; «стоячее поле… больше, чем видишь сейчас»; «линия, которая исходит мысленно из тела… тело делает всё,
чтобы соответствовать ей»; «выявить конструкцию… не через алгоритмы, а через физику и биологию»).

Что тело знает о пространстве вокруг себя, лежит в его собственной одометрии (`Body.now`: ход — отолиты и поток, поворот —
каналы) — стоящее и края на земле. Тело идёт — и всё это само оказывается там, где должно, с открытыми глазами и с закрытыми
(пространственное обновление: Duhamel, Colby & Goldberg 1992; препятствие держится, пока своё движение его везёт — McVea & Pearson
2006). Глаз ДОПИСЫВАЕТ: что видит стоящим — встаёт свежим, прежнее снимает свидетель, увидевший на его месте землю, а невиданное
ТАЕТ ВРЕМЕНЕМ законом картины, на которую не смотрят (`vision.HOLD_MOMENTS`: вполовину за ~14 с — дальше её надо проверить
взглядом), как стекает удержание у мысли; края — последнего взгляда.

СВОЙ КУРС — СОСТОЯНИЕ, А НЕ ВЫБОР (динамика курса: Schöner, Dose & Engels 1995; Bicho, Mallet & Schöner 1998; Fajen & Warren
2003): направление, куда тело идёт, живёт само и на каждом тонком такте оседает к тому, что предлагает его пространство, за миг
поля (`Runtime.MOMENT_S`). ОТКРЫТОЕ ТЯНЕТ (дорога тянет сама — за краем путь открыт вполовину), СТОЯЩЕЕ НА МОЕЙ ДОРОГЕ
ОТТАЛКИВАЕТ в меру того, насколько закрыт бассейн курса. РЕШЕНИЕ — ДОРОЖКА В ПОЛЕ (Игорь 10-03: «если принял решение… то не
пересчитываешь его»): дуга моего курса закрыта на моей дороге — поле предлагает сторону, решение ложится в пространство тела вместе
с тем, что закрыло путь, и держит сторону, пока закрывшее не останется позади; курс идёт ближайшим открытым за его краем. Ни
аргмакса, ни ветки «заблокировано — объезд».
"""
from __future__ import annotations

import numpy as np

from core.suppression_posterior import HALF_SATURATED


def path_of(stand, edges, course, relax, hor, half, track) -> dict:
    """ОДНО ПОЛЕ НАД НАПРАВЛЕНИЯМИ — путь из того, что тело знает о своём пространстве, в системе ХОДА (вперёд · вбок, высот
    глаза): `stand` — стоящее (k × 3: вперёд · вбок · насколько оно ещё там, 0…1; и позади тела), `edges` — края на земле (m × 2),
    `course` — свой курс прошлого такта от хода, рад (его повернул мой поворот), `relax` — какую долю пути к предложенному курс
    проходит за этот такт, `hor` — докуда глаз видит землю, `half` — полуширина тела, высот глаза (`vision.body_half`),
    `track` — принятое решение: (сторона −1 · +1, край того, что закрыло путь, с этой стороны — направление от хода, рад) или
    None — решения нет.

    ПУТЬ К НАПРАВЛЕНИЮ — СВОЯ ДУГА ТЕЛА: к θ на горизонте, κ = 2 sin θ / горизонт, не круче предела руля — у тела все пути почти
    прямы (вбок сразу оно не может), вдали это луч. Даль — четвертями октавы от ближней точки: за стоящим на своей дуге (в полосе
    своей полуширины) путь открыт в той мере, в какой оно там уже может не стоять (1 − насколько ещё там); за каждым краем на земле,
    который тело пересечёт, — наполовину. НОГАМ — только то, обо что тело ударится: открыто по дуге своего курса (в мере горизонта: стоящее, от которого курс
    уже ушёл, ног не держит — Bicho, Mallet & Schöner 1998); «прочь» — нигде нет места своему развороту (свободного пути не больше радиуса полного руля); ПОЗАДИ — то же позади тела.
    → {open · away · behind · ask · way · ways · shut · side · held · course}."""
    from process.vision import FULL_LOCK, NEAR_POINT, PATH_DIRS
    hor = float(hor)
    out = {"open": 1.0, "away": 0.0, "behind": 0.0, "ask": None, "way": None, "ways": [], "shut": float("nan"),
           "side": float(course), "held": 1.0, "course": float(course)}
    kap = np.clip(2.0 * np.sin(PATH_DIRS) / hor, -FULL_LOCK, FULL_LOCK)
    nb = max(1, int(np.ceil(4.0 * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    lo = NEAR_POINT * 2.0 ** (0.25 * np.arange(nb))
    seg = np.clip(np.minimum(lo * 2.0 ** 0.25, hor) - lo, 0.0, None)

    def on_arc(f, sd) -> np.ndarray:
        """(точки × направления) — лежит ли точка (вперёд `f` · вбок `sd`, высот глаза) в полосе тела на дуге направления."""
        return (np.abs(sd[:, None] - 0.5 * kap[None, :] * f[:, None] ** 2) < half) & (f[:, None] > 0.0)

    def kept(f, sd, d, w, close) -> np.ndarray:
        """(направления × ближняя ⊕ доли дали) — какая доля пути остаётся открытой: в каждой доле дали, где на дуге лежит точка,
        путь дальше теряет `close` её веры `w` (самой верной точки той доли: одна вещь — одно закрытие; ближе ближней точки — с
        самого тела)."""
        m = np.zeros((PATH_DIRS.size, nb + 1))
        if len(f):
            b = np.where(d < NEAR_POINT, 0, 1 + np.floor(4.0 * np.log2(np.maximum(d, NEAR_POINT) / NEAR_POINT))).astype(int)
            pi, di = np.nonzero(on_arc(f, sd) & (b[:, None] <= nb))
            np.maximum.at(m, (di, b[pi]), w[pi])
        return np.cumprod(1.0 - close * m, axis=1)

    def free_of(f, sd, w) -> np.ndarray:
        """Сколько пути к каждому направлению свободно от стоящего, высот глаза (не дальше горизонта)."""
        k = kept(f, sd, np.hypot(f, sd), w, 1.0)
        return NEAR_POINT * k[:, 0] + (k[:, 1:] * seg[None, :]).sum(axis=1)
    sf, ss, sw = stand[:, 0], stand[:, 1], stand[:, 2]
    ks = kept(sf, ss, np.hypot(sf, ss), sw, 1.0)
    er = edges[:, 0]                                              # даль края вдоль хода — длина дуги до него
    near = er >= NEAR_POINT
    ke = kept(edges[near, 0], edges[near, 1], er[near], np.ones(int(near.sum())), 1.0 - HALF_SATURATED)
    opened = (NEAR_POINT * ks[:, 0] + (ks[:, 1:] * ke[:, 1:] * seg[None, :]).sum(axis=1)) / hor
    free = NEAR_POINT * ks[:, 0] + (ks[:, 1:] * seg[None, :]).sum(axis=1)
    bump = free / hor
    # НА МОЕЙ ДОРОГЕ — стоящее, до которого дуга не пересекла края: что стоит за краем дороги (дома за бордюром), не на моём пути,
    #   пока тело держится дороги (край — граница сред); оно закрывает путь ногам, но курс от него не отталкивается и решения не
    #   рождает (числа 10-03: дома снаружи изгиба рождали «объезд», и курс замирал в мире, пока дорога поворачивала)
    before = np.c_[np.ones(PATH_DIRS.size), ke[:, :-1]] >= 1.0                 # доля дали, где край ещё не пересечён
    kr = np.cumprod(np.where(before, ks / np.maximum(np.c_[np.ones(PATH_DIRS.size), ks[:, :-1]], 1e-12), 1.0), axis=1)
    road_bump = (NEAR_POINT * kr[:, 0] + (kr[:, 1:] * seg[None, :]).sum(axis=1)) / hor

    def aim(w) -> float:
        """Популяционный вектор — направление, рад от оси хода."""
        return float((w * PATH_DIRS).sum() / w.sum()) if w.sum() > 0.0 else 0.0
    wide = np.arctan(half / NEAR_POINT)                           # полуширина тела у ближней точки, рад
    # СВОЙ КУРС: открытое тянет, стоящее отталкивает. Свободный курс оседает к популяции открытого сверх обычного (дорога тянет
    #   сама: за краем путь открыт вполовину; «прямо» несёт покой рук, а не путь — с базой «прямо» и здесь изгибы кольца брались хуже,
    #   +0.34|+0.45 против +0.47|+0.77, мерено 10-03 на дампе кольца). Закрытость — по всему бассейну курса (полуширина тела у
    #   ближней точки), не по одной линии: у отталкивания есть угловая ширина (Bicho, Mallet & Schöner 1998), иначе курс дребезжит у
    #   края вещи (Koren & Borenstein 1991). Закрытый курс сходит к открытому вокруг себя — это СТОРОНА, которую предлагает поле;
    #   РЕШЕНИЕ — ДОРОЖКА В ПОЛЕ (Игорь 10-03): принятое, оно не пересчитывается — курс идёт открытым внутри своей дорожки, другой
    #   стороны поле ему больше не предлагает (числа 10-03: без дорожки курс у фургона перескочил слева направо за 5 высот глаза)
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    c = float(course)
    near_c = np.exp(-0.5 * ((PATH_DIRS - c) / wide) ** 2)
    shut = 1.0 - float((road_bump * near_c).sum() / near_c.sum())

    def toward(w, rest) -> float:
        return aim(w) if float(w.sum()) > 1e-12 else rest
    # СТОРОНА, которую предлагает поле закрытому курсу: открытое (путь свободен больше чем наполовину) по ту сторону от моего курса,
    #   куда наклонено открытое — симметрия у вещи на оси ломается знаком наклона самого поля (вилка: Bicho, Mallet & Schöner 1998),
    #   а не серединой бассейна: у фургона на оси середина — сам фургон (числа 10-03: решение «прямо» простояло 26 с)
    lit = over * (road_bump > HALF_SATURATED)
    lean = toward(lit, c) - c
    out["side"] = toward(lit * (np.sign(PATH_DIRS - c) == np.sign(lean)), c) if lean != 0.0 else c
    if track is None:
        offer = (1.0 - shut) * toward(over, c) + shut * toward(over * near_c, c)
    else:
        # решение держит СТОРОНУ: поле по-прежнему читает, куда идти, но лишь по ту сторону от края закрывшего, которую выбрало
        side, edge = track
        past = ((PATH_DIRS - float(edge)) * float(side) > 0.0) * np.exp(-0.5 * ((PATH_DIRS - float(edge)) / wide) ** 2)
        offer = toward(over * past, float(edge))                 # ближайшее открытое сразу за краем закрывшего, своей стороной
    out["held"] = float(np.interp(float(course), PATH_DIRS, road_bump))   # насколько дуга моего курса свободна на моей дороге
    c = c + float(relax) * (offer - c)
    out["course"], out["shut"] = c, shut
    out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, 2.0 * np.sin(c) / hor))
    out["way"] = c
    # ПРОЧИЕ ПРОСВЕТЫ — взгляду: открытое сверх обычного по обе стороны вне своего бассейна, в доле всего открытого
    tot = float(over.sum())
    for side in (PATH_DIRS < c, PATH_DIRS > c):
        w = over * (1.0 - near_c) * side
        if tot > 0.0 and float(w.sum()) > 0.0:
            out["ways"].append((aim(w), HALF_SATURATED * float(w.sum()) / tot))
    out["open"] = float(np.interp(c, PATH_DIRS, bump))           # ноги — по дуге, которую держит свой курс
    out["away"] = 1.0 - min(1.0, float(free.max()) * FULL_LOCK)
    out["behind"] = 1.0 - min(1.0, float(free_of(-sf, -ss, sw).max()) * FULL_LOCK)   # то же по стоящему позади тела
    return out


class Cone:
    """Пространство тела в его одометрии: стоящее (X · Y · ниже глаза · когда видели), края последнего взгляда (X · Y), свой
    курс (направление в одометрии) и часы тела прошлого такта."""

    def __init__(self, rt):
        self.rt = rt
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2))
        self._course = None              # (свой курс в одометрии, рад; часы тела того такта, с)
        self._track = None               # принятое решение: (курс своей дорожки в одометрии, рад; что закрыло путь — X · Y)

    def _pose(self, pending=(0.0, 0.0)) -> "tuple | None":
        """Где тело и куда идёт (система ХОДА: голова смотрит назад — ход назад) → (x, y, курс хода) или None — тела нет.
        `pending` — шаг мира, взятый, но ещё не проведённый (поворот, время): взгляд этого шага видит мир уже после него."""
        vs = self.rt._video_stream
        if vs is None or vs.body is None:
            return None
        x, y, h = vs.body.now(*pending)
        return x, y, h + (np.pi if self.rt.vision._back else 0.0)

    @staticmethod
    def _to_travel(X, Y, pose) -> tuple:
        x, y, h = pose
        dx, dy = np.asarray(X, dtype=float) - x, np.asarray(Y, dtype=float) - y
        return dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)

    @staticmethod
    def _to_world(f, s, pose) -> tuple:
        x, y, h = pose
        f, s = np.asarray(f, dtype=float), np.asarray(s, dtype=float)
        return x + f * np.cos(h) - s * np.sin(h), y + f * np.sin(h) + s * np.cos(h)

    def carried(self, pending=(0.0, 0.0)) -> np.ndarray:
        """Стоящее, которое тело знает, в системе хода: (вперёд · вбок · ниже глаза · когда видели)."""
        pose = self._pose(pending)
        if pose is None or not len(self.stand):
            return np.zeros((0, 4))
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], pose)
        return np.stack([f, s, self.stand[:, 2], self.stand[:, 3]], axis=1)

    def keep(self, stand, edges, pending=(0.0, 0.0)) -> None:
        """Взгляд дописал: стоящее (система хода: вперёд · вбок · ниже глаза · когда) и края этого взгляда (вперёд · вбок). Что
        ближе ближней точки, взгляд проверить не может (капот и то, что у самого тела): оно держится свежим, пока тело его не
        минует — у бампера фургон не тает (live19: давило в него 50 с, «открыто 1.0»)."""
        pose = self._pose(pending)
        if pose is None:
            return
        from process.vision import NEAR_POINT
        stand = stand.copy()
        stand[np.hypot(stand[:, 0], stand[:, 1]) < NEAR_POINT, 3] = float(self.rt.vision.when)
        X, Y = self._to_world(stand[:, 0], stand[:, 1], pose)
        self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1) if len(stand) else np.zeros((0, 4))
        Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], pose)
        self.edges = np.stack([Xe, Ye], axis=1) if len(edges) else np.zeros((0, 2))

    def follow(self, moves) -> None:
        """Узнанное место поправило позу тела (`Body.take_fix`) — то, что тело знает о своём пространстве, переносится той же
        поправкой жёстко: стоящее у тела остаётся у тела (live27 E1: поправки двигали позу на 15–25 высот глаза туда и обратно,
        и фургон в конусе «переезжал», а закрывшее путь оказывалось то впереди, то позади)."""
        for (x0, y0, h0), (x1, y1, h1) in moves:
            dh = h1 - h0
            c, s = np.cos(dh), np.sin(dh)

            def move(P):
                if not len(P):
                    return P
                dx, dy = P[:, 0] - x0, P[:, 1] - y0
                out = P.copy()
                out[:, 0], out[:, 1] = x1 + c * dx - s * dy, y1 + s * dx + c * dy
                return out
            self.stand, self.edges = move(self.stand), move(self.edges)
            if self._course is not None:
                self._course = (self._course[0] + dh, self._course[1])
            if self._track is not None:
                self._track = (self._track[0], move(self._track[1]))

    def turned(self) -> None:
        """Голова обернулась: свой курс — заново, туда, куда тело теперь идёт; решение оставлено вместе с прежним ходом."""
        self._course = self._track = None

    def tick(self, hor, pending=(0.0, 0.0)) -> "dict | None":
        """Путь этого такта (`path_of`) из того, что тело знает, — с открытыми глазами и с закрытыми; `pending` — шаг мира,
        взятый, но ещё не проведённый (на взгляде). Свой курс оседает по ЧАСАМ ТЕЛА за миг поля: сколько бы раз его ни читали,
        за секунду он проходит путь секунды."""
        from core.belief_core import FATIGUE_KEEP
        pose = self._pose(pending)
        if pose is None or not hor:
            return None
        rt = self.rt
        t = float(rt._video_stream.body.t_sum)
        cs = self.carried(pending)
        there = FATIGUE_KEEP ** (np.clip(float(rt.vision.when) - cs[:, 3], 0.0, None) / float(rt.MOMENT_S))
        f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], pose)
        course, relax = 0.0, 1.0
        if self._course is not None:
            course = float(np.remainder(self._course[0] - pose[2] + np.pi, 2.0 * np.pi) - np.pi)
            relax = min(1.0, max(0.0, t - self._course[1]) / float(rt.MOMENT_S))
        from process.vision import NEAR_POINT, body_half
        half = body_half(rt._video_stream._depth_law)
        wide = np.arctan(half / NEAR_POINT)
        track = None
        if self._track is not None:
            # ПРИЕЗД: то, что закрыло путь, осталось позади глаза дальше ближней точки — решение исполнено, курс снова читает поле
            cf, cs_ = self._to_travel(self._track[1][:, 0], self._track[1][:, 1], pose)
            ahead = cf > -NEAR_POINT
            if not ahead.any():
                self._track = None
            else:
                side = self._track[0]
                d = np.hypot(cf[ahead], cs_[ahead])
                b = np.arctan2(cs_[ahead], cf[ahead]) + side * np.arctan(half / np.maximum(d, half))   # край ⊕ полуширина тела
                track = (side, float(b.min() if side < 0 else b.max()))
        out = path_of(np.c_[cs[:, :2], there], np.stack([f, s], axis=1), course, relax, hor, half, track)
        if self._track is None and out["held"] < HALF_SATURATED and out["side"] != course:
            # РЕШЕНИЕ: дуга моего курса на моей дороге закрыта ближе половины видимого пути тем, во что тело верит, — поле
            #   предложило сторону, и она ложится в пространство тела вместе с тем, что закрыло путь (его ближняя глубина)
            b = np.arctan2(cs[:, 1], cs[:, 0])
            d = np.hypot(cs[:, 0], cs[:, 1])
            reach = out["held"] * hor
            cause = (cs[:, 0] > 0.0) & (np.abs(b - course) < 2.0 * wide) & (there > HALF_SATURATED) & (d < reach + 2.0 * NEAR_POINT)
            if cause.any():
                self._track = (float(np.sign(out["side"] - course)), self.stand[cause, :2].copy())
        self._course = (out["course"] + pose[2], t)
        return out
