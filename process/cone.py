"""СВОЙ КОНУС — пространство тела, которое живёт само (Игорь 10-03: «светвой конус… чтобы не пересчитывался, а жил отдельно,
даже с закрытыми глазами»; «стоячее поле… больше, чем видишь сейчас»; «линия, которая исходит мысленно из тела… тело делает всё,
чтобы соответствовать ей»; «выявить конструкцию… не через алгоритмы, а через физику и биологию»).

Что тело знает о пространстве вокруг себя, лежит в его собственной одометрии (`Body.now`: ход — отолиты и поток, поворот —
каналы) — стоящее и края на земле. Тело идёт — и всё это само оказывается там, где должно, с открытыми глазами и с закрытыми
(пространственное обновление: Duhamel, Colby & Goldberg 1992; препятствие держится, пока своё движение его везёт — McVea & Pearson
2006). Глаз ДОПИСЫВАЕТ: что видит стоящим — встаёт свежим, прежнее снимает свидетель, увидевший на его месте землю, а невиданное
ТАЕТ ВРЕМЕНЕМ законом картины, на которую не смотрят (`vision.HOLD_MOMENTS`: вполовину за ~14 с — дальше её надо проверить
взглядом), как стекает удержание у мысли; края — последнего взгляда.

СВОЙ КУРС — КРИВИЗНА СВОЕЙ ДУГИ И ФИКСАЦИЯ ТЕЛА (Игорь 10-03: «всё, что строим, — следствие строения»; «делай по кривизнам»):
пути — сами степени свободы тела, дуги от прямой до полного руля; курс держит свой бассейн тем же законом, что взгляд (тектум — одна
карта глазу и телу: держимое, накопление сверх держимого, перевод в популяционный вектор), и принятое решение держится само, пока
его бассейн открыт («если принял решение — это дорожка в поле — не пересчитываешь»). Ни аргмакса, ни правил решения.
"""
from __future__ import annotations

import numpy as np

from core.suppression_posterior import HALF_SATURATED


#: СВОИ ДУГИ ТЕЛА — степени свободы, которыми тело идёт: кривизна от −полного руля до +полного руля, 1/высота глаза, шагом,
#:   при котором соседние дуги расходятся на горизонте в ~30 высот глаза не больше чем на полуширину тела (`FULL_LOCK` · 0.0025)
from process.vision import FULL_LOCK as _FL  # noqa: E402
ARCS = np.linspace(-_FL, _FL, 2 * int(round(_FL / 0.0025)) + 1)


def path_of(stand, edges, course, build, relax, hor, half) -> dict:
    """ОДНО ПОЛЕ НАД СВОИМИ ДУГАМИ — путь из того, что тело знает о своём пространстве, в системе ХОДА (вперёд · вбок, высот
    глаза): `stand` — стоящее (k × 3: вперёд · вбок · насколько оно ещё там, 0…1; и позади тела), `edges` — края на земле (m × 2),
    `course` — свой курс прошлого такта: КРИВИЗНА своей дуги, 1/высота глаза, `build` — накопленное побуждение по дугам, `relax`
    — доля мига поля в этом такте, `hor` — докуда глаз видит землю, `half` — полуширина тела, высот глаза (`vision.body_half`).

    ПУТИ — САМИ ДУГИ ТЕЛА (Игорь 10-03: «делай по кривизнам»): всё, что тело может проехать, от прямой до полного руля, — окружность
    своей кривизны, длиной не дальше горизонта и полуоборота (дальше дуга возвращается на себя). Стоящее закрывает дугу, если лежит
    в полосе своей полуширины на ней; даль — длиной дуги, четвертями октавы от ближней точки: за стоящим путь открыт в той мере, в
    какой оно там уже может не стоять, за каждым краем на земле — наполовину. Вблизи объезд — просто крутая дуга, которая открыта
    (числа 10-03: дуги к точке горизонта, κ ≤ 2/горизонт, вблизи фургона все почти прямы — принятый обход закрывался углом того,
    что обходит). НОГАМ — только то, обо что тело ударится: открыто по своей дуге (в мере горизонта); «прочь» — нигде нет места
    своему развороту (свободного пути не больше радиуса полного руля); ПОЗАДИ — то же позади тела.
    → {open · away · behind · ask · way · ways · shut · course · build}."""
    from adapters.eye import EYE_REST_DEG
    from process.vision import FULL_LOCK, NEAR_POINT
    hor = float(hor)
    out = {"open": 1.0, "away": 0.0, "behind": 0.0, "ask": None, "way": None, "ways": [], "shut": float("nan"),
           "course": float(course), "build": build}
    nb = max(1, int(np.ceil(4.0 * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    lo = NEAR_POINT * 2.0 ** (0.25 * np.arange(nb))
    radius = 1.0 / np.where(np.abs(ARCS) > 1e-9, ARCS, 1e-9)
    reach = np.minimum(hor, np.pi * np.abs(radius))                    # своя дуга — не дальше горизонта и полуоборота
    seg = np.clip(np.minimum(lo[None, :] * 2.0 ** 0.25, reach[:, None]) - lo[None, :], 0.0, None)   # дуги × доли дали

    def on_arc(f, sd) -> tuple:
        """(точки × дуги) — лежит ли точка (вперёд `f` · вбок `sd`, высот глаза) в полосе тела на своей дуге, и длина дуги до неё."""
        F, S, R = f[:, None], sd[:, None], radius[None, :]
        flat = np.abs(ARCS)[None, :] < 1e-9
        ang = np.arctan2(F, np.sign(R) * (R - S))
        L = np.where(flat, F, np.abs(R) * ang)
        band = np.where(flat, np.abs(S) < half, np.abs(np.hypot(F, S - R) - np.abs(R)) < half)
        return band & (L > 0.0) & (L <= reach[None, :]), L

    def kept(f, sd, w, close) -> np.ndarray:
        """(дуги × ближняя ⊕ доли дали) — какая доля пути остаётся открытой: в каждой доле дали, где на дуге лежит точка, путь
        дальше теряет `close` её веры `w` (самой верной точки той доли: одна вещь — одно закрытие)."""
        m = np.zeros((ARCS.size, nb + 1))
        if len(f):
            hit, L = on_arc(f, sd)
            b = np.where(L < NEAR_POINT, 0, 1 + np.floor(4.0 * np.log2(np.maximum(L, NEAR_POINT) / NEAR_POINT))).astype(int)
            pi, ai = np.nonzero(hit & (b <= nb))
            np.maximum.at(m, (ai, b[pi, ai]), w[pi])
        return np.cumprod(1.0 - close * m, axis=1)

    def free_of(k) -> np.ndarray:
        """Сколько своей дуги свободно, высот глаза."""
        return np.minimum(NEAR_POINT, reach) * k[:, 0] + (k[:, 1:] * seg).sum(axis=1)
    sf, ss, sw = stand[:, 0], stand[:, 1], stand[:, 2]
    ks = kept(sf, ss, sw, 1.0)
    er = edges[:, 0]
    near = er >= NEAR_POINT
    ke = kept(edges[near, 0], edges[near, 1], np.ones(int(near.sum())), 1.0 - HALF_SATURATED)
    opened = (np.minimum(NEAR_POINT, reach) * ks[:, 0] + (ks[:, 1:] * ke[:, 1:] * seg).sum(axis=1)) / hor
    free = free_of(ks)
    bump = free / hor

    def aim(w) -> float:
        """Популяционный вектор — кривизна, 1/высота глаза."""
        return float((w * ARCS).sum() / w.sum()) if w.sum() > 0.0 else 0.0

    def toward(k) -> float:
        """Куда смотрит своя дуга кривизны `k` — направление её точки там, куда ложится взгляд в покое, рад от оси хода."""
        if abs(k) < 1e-9:
            return 0.0
        L = min(1.0 / np.tan(np.radians(EYE_REST_DEG)), 0.5 * np.pi / abs(k))
        return float(np.arctan2((1.0 - np.cos(L * k)) / k, np.sin(L * k) / k))
    # СВОЙ КУРС — ФИКСАЦИЯ ТЕЛА тем же законом, что у взгляда (`saccade.gaze_process`; тектум — одна карта глазу и телу): курс
    #   держит свой бассейн (дуги, расходящиеся со своей на горизонте не больше полуширины тела у ближней точки) и скользит за
    #   открытым сверх обычного — пока бассейн свободен от стоящего, за всем полем (дорога тянет), закрытый — внутри себя; вне
    #   бассейна копится, насколько поле открыто сверх того, что держит курс; накопленное сверх обычного побуждения поля переводит курс
    #   в свой популяционный вектор — это и есть решение: принятое, оно держится, пока его бассейн открыт (Игорь 10-03: «если принял
    #   решение — это дорожка в поле — не пересчитываешь»). «Прямо» несёт покой рук, а не путь
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    c = float(course)
    wide = 2.0 * np.sin(np.arctan(half / NEAR_POINT)) / hor
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    hold = float((over * near_c).sum() / near_c.sum())
    excess = np.clip(over - hold, 0.0, None) * (1.0 - near_c)
    build = build + float(relax) * (excess - build)
    fire = np.clip(build - float(over.mean()), 0.0, None)
    shut = 1.0 - float((bump * near_c).sum() / near_c.sum())
    track = over * near_c ** shut
    if float(fire.sum()) > 0.0:
        c, build = aim(fire), np.zeros_like(build)
    elif float(track.sum()) > 1e-12:
        c = c + float(relax) * (aim(track) - c)
    out["course"], out["build"], out["shut"] = c, build, shut
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, c))
    out["way"] = toward(c)
    # ПРОЧИЕ ПРОСВЕТЫ — взгляду: открытое сверх обычного по обе стороны вне своего бассейна, в доле всего открытого
    tot = float(over.sum())
    for side in (ARCS < c, ARCS > c):
        w = over * (1.0 - near_c) * side
        if tot > 0.0 and float(w.sum()) > 0.0:
            out["ways"].append((toward(aim(w)), HALF_SATURATED * float(w.sum()) / tot))
    out["open"] = float(np.interp(c, ARCS, bump))                # ноги — по дуге, которую держит свой курс
    out["away"] = 1.0 - min(1.0, float(free.max()) * FULL_LOCK)
    out["behind"] = 1.0 - min(1.0, float(free_of(kept(-sf, -ss, sw, 1.0)).max()) * FULL_LOCK)   # то же позади тела
    return out


class Cone:
    """Пространство тела в его одометрии: стоящее (X · Y · ниже глаза · когда видели), края последнего взгляда (X · Y), свой
    курс (направление в одометрии) и часы тела прошлого такта."""

    def __init__(self, rt):
        self.rt = rt
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2))
        self._course = None              # (кривизна своей дуги, 1/высота глаза; накопленное по дугам; часы тела)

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

    def turned(self) -> None:
        """Голова обернулась: свой курс — заново, туда, куда тело теперь идёт."""
        self._course = None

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
        from process.vision import body_half
        course, relax, build = 0.0, 1.0, np.zeros(ARCS.size)
        if self._course is not None:
            course, build, t0 = self._course                     # кривизна своей дуги — телу своя, её не везут
            relax = min(1.0, max(0.0, t - t0) / float(rt.MOMENT_S))
        out = path_of(np.c_[cs[:, :2], there], np.stack([f, s], axis=1), course, build, relax, hor,
                      body_half(rt._video_stream._depth_law))
        self._course = (out["course"], out["build"], t)
        return out
