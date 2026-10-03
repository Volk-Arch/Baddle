"""СВОЙ КОНУС — пространство тела, которое живёт само (Игорь 10-03: «светвой конус… чтобы не пересчитывался, а жил отдельно,
даже с закрытыми глазами»; «стоячее поле… больше, чем видишь сейчас»; «линия, которая исходит мысленно из тела… тело делает всё,
чтобы соответствовать ей»).

Что тело знает о пространстве вокруг себя, лежит в его собственной одометрии (`Body.x · y · heading`: ход — отолиты и поток,
поворот — каналы) — стоящее, края на земле и дальняя точка своей линии. Тело идёт — и всё это само оказывается там, где должно,
с открытыми глазами и с закрытыми (пространственное обновление: Duhamel, Colby & Goldberg 1992; препятствие держится, пока своё
движение его везёт — McVea & Pearson 2006). Глаз ДОПИСЫВАЕТ: что видит стоящим — встаёт свежим, прежнее снимает лишь свидетель,
увидевший на его месте землю; края — последнего взгляда. На каждом тонком такте конус ЧИТАЕТ ПУТЬ (`path_of`): открытость по своим
дугам тела, просвет, своя мировая линия, спрос рукам, открытое ногам, «прочь», «позади» — и звенья читают его, а не миг взгляда.
"""
from __future__ import annotations

import numpy as np

from core.suppression_posterior import HALF_SATURATED


def path_of(stand, edges, held, turn, hor, norm, tired, flows) -> dict:
    """ОДНО ПОЛЕ НАД НАПРАВЛЕНИЯМИ — путь из того, что тело знает о своём пространстве, в системе ХОДА (вперёд · вбок, высот
    глаза): `stand` — стоящее (k × 2, и позади тела тоже), `edges` — края на земле (m × 2), `held` — карта направлений прошлого
    такта (её поворачивает мой поворот `turn`, рад), `hor` — докуда глаз видит землю, `norm` — прожитая настойчивость поля,
    `tired` — усталость ожидания, `flows` — тело идёт.

    ПУТЬ К НАПРАВЛЕНИЮ — СВОЯ ДУГА ТЕЛА: к θ на горизонте, κ = 2 sin θ / горизонт, не круче предела руля — у тела все пути почти
    прямы (вбок сразу оно не может), вдали это луч. Стоящее закрывает направления, на чьей дуге тело его заденет (в полосе своей
    полуширины); путь открыт целиком до первого края на земле, который тело на дуге пересечёт, а каждый следующий открывает
    дальнейшее наполовину (пересечения — четвертями октавы дали от ближней точки). Просветы — холмы открытого сверх обычного,
    ЛАТЕРАЛЬНОЕ ТОРМОЖЕНИЕ между ними с опорой прошлой карты (Trappenberg et al. 2001); куда открыто — популяционный вектор холма
    (Lee, Rohrer & Sparks 1988) базой «прямо». СВОЯ МИРОВАЯ ЛИНИЯ: дальняя точка — на ДОРОГЕ (одни края, без стоящего) там, куда
    ложится взгляд в покое, читается каждый такт из того, что конус помнит о краях (постоянство — у памяти краёв, не у точки:
    точка, державшаяся сама за лаг тела, отставала в изгибах — ring gain −0.04 / +0.04 против +0.73 / +0.71); две волны —
    продолжение (руки к дальней точке) и цель (пока на пути к ней стоит вещь — обход к просвету). НОГАМ — только то, обо что тело ударится: открыто туда, куда оно пойдёт, «прочь» — закрыты все направления;
    ПОЗАДИ — то же по стоящему позади тела. → {open · away · behind · ask · way · ways · insist · held · far}."""
    from adapters.eye import EYE_REST_DEG
    from process.vision import BODY_HALF, FULL_LOCK, NEAR_POINT, PATH_DIRS
    out = {"open": 1.0, "away": 0.0, "behind": 0.0, "ask": None, "way": None, "ways": [], "insist": float("nan"), "held": held,
           "far": None}
    hor = float(hor)
    kap = np.clip(2.0 * np.sin(PATH_DIRS) / hor, -FULL_LOCK, FULL_LOCK)

    def on_arc(f, sd) -> np.ndarray:
        """(точки × направления) — лежит ли точка (вперёд `f` · вбок `sd`, высот глаза) в полосе тела на дуге направления."""
        return (np.abs(sd[:, None] - 0.5 * kap[None, :] * f[:, None] ** 2) < BODY_HALF) & (f[:, None] > 0.0)

    def stop_of(f, sd) -> np.ndarray:
        """Докуда путь к каждому направлению свободен от стоящего, высот глаза (не дальше горизонта)."""
        d = np.hypot(f, sd)
        return np.where(on_arc(f, sd), np.minimum(d, hor)[:, None], hor).min(axis=0, initial=hor)
    sf, ss = stand[:, 0], stand[:, 1]
    stop = stop_of(sf, ss)
    nb = max(1, int(np.ceil(4.0 * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    crossed = np.zeros((PATH_DIRS.size, nb), dtype=bool)
    er = edges[:, 0]                                              # даль края вдоль хода — длина дуги до него
    near = er >= NEAR_POINT
    if near.any():
        bins = np.floor(4.0 * np.log2(er[near] / NEAR_POINT)).astype(int)
        hit = on_arc(edges[near, 0], edges[near, 1]) & (bins[:, None] < nb)
        pi, di = np.nonzero(hit)
        crossed[di, bins[pi]] = True
    lo = NEAR_POINT * 2.0 ** (0.25 * np.arange(nb))
    halves = HALF_SATURATED ** np.cumsum(crossed, axis=1)
    seg = np.clip(np.minimum(lo * 2.0 ** 0.25, stop[:, None]) - lo, 0.0, None)
    opened = (np.minimum(stop, NEAR_POINT) + (halves * seg).sum(axis=1)) / hor
    bump = stop / hor
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    tot, whole = float(over.sum()), float(opened.sum())
    out["insist"] = tot / whole if whole > 0.0 else 0.0
    prev = (np.interp(PATH_DIRS + float(turn), PATH_DIRS, held, left=0.0, right=0.0)
            if held is not None else np.zeros_like(opened))
    on = over > 0.0
    hill = np.where(on, np.cumsum(on & ~np.r_[False, on[:-1]]), 0)
    nh = int(hill.max())
    raw = np.bincount(hill, weights=over, minlength=nh + 1)
    support = raw + np.bincount(hill, weights=prev, minlength=nh + 1)
    support[0] = 0.0
    best = int(np.argmax(support))
    chosen = over * (hill == best) if tot > 0.0 else over
    out["held"] = chosen

    def aim(w) -> float:
        """Популяционный вектор — направление, рад от оси хода."""
        return float((w * PATH_DIRS).sum() / w.sum()) if w.sum() > 0.0 else 0.0
    base = np.exp(-0.5 * (PATH_DIRS / np.arctan(BODY_HALF / NEAR_POINT)) ** 2)
    th = aim(chosen * base) if float((chosen * base).sum()) > 1e-12 else aim(chosen)
    own = float(np.interp(0.0, PATH_DIRS, opened))
    # своя мировая линия: дальняя точка на дороге, где ложится взгляд в покое
    road = (NEAR_POINT + (halves * np.clip(np.minimum(lo * 2.0 ** 0.25, hor) - lo, 0.0, None)[None, :]).sum(axis=1)) / hor
    ro = np.clip(road - float(road.mean()), 0.0, None) * base
    th_road = aim(ro) if float(ro.sum()) > 1e-12 else 0.0
    reach_far = 1.0 / np.tan(np.radians(EYE_REST_DEG))
    far = np.array([reach_far * np.cos(th_road), reach_far * np.sin(th_road)])
    out["far"] = far
    k_far = 2.0 * float(far[1]) / max(float(far @ far), 1e-9)
    blocked = bool(((np.abs(ss - 0.5 * k_far * sf ** 2) < BODY_HALF) & (sf > 0.0) & (sf < float(far[0]))).any())
    if norm:
        scale = min(1.0, out["insist"] / float(norm) + (1.0 - own) * float(tired))
        if blocked:
            out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, 2.0 * np.sin(th) / hor)) * scale
            out["way"] = th * scale
        else:
            out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, k_far))
            out["way"] = float(np.arctan2(far[1], far[0]))
        out["ways"] = [(aim(over * (hill == h)), min(1.0, float(raw[h] / raw[best])) * HALF_SATURATED)
                       for h in range(1, nh + 1) if h != best and raw[h] > 0.0]
    out["open"] = float(np.interp(0.0 if flows or out["way"] is None else out["way"], PATH_DIRS, bump))
    out["away"] = 1.0 - float(bump.max())
    out["behind"] = 1.0 - float(stop_of(-sf, -ss).max()) / hor          # то же по стоящему позади тела
    return out


class Cone:
    """Пространство тела в его одометрии: стоящее (X · Y · ниже глаза · когда видели), края последнего взгляда (X · Y), карта
    направлений прошлого такта (и курс того такта)."""

    def __init__(self, rt):
        self.rt = rt
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2))
        self._held = None                # (карта направлений, курс хода того такта)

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
        """Взгляд дописал: стоящее (система хода: вперёд · вбок · ниже глаза · когда) и края этого взгляда (вперёд · вбок)."""
        pose = self._pose(pending)
        if pose is None:
            return
        X, Y = self._to_world(stand[:, 0], stand[:, 1], pose)
        self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1) if len(stand) else np.zeros((0, 4))
        Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], pose)
        self.edges = np.stack([Xe, Ye], axis=1) if len(edges) else np.zeros((0, 2))

    def turned(self) -> None:
        """Голова обернулась: карта направлений — заново, туда, куда тело теперь идёт."""
        self._held = None

    def tick(self, hor, norm, tired, flows, pending=(0.0, 0.0), keeps: bool = True) -> "dict | None":
        """Путь этого такта (`path_of`) из того, что тело знает, — с открытыми глазами и с закрытыми; `pending` — шаг мира,
        взятый, но ещё не проведённый (на взгляде); `keeps` — выбор этого чтения становится памятью карты: так у взгляда, а
        тонкий такт между взглядами читает путь, не перевыбирая (иначе опора выбранного холма копилась бы с каждым тактом)."""
        pose = self._pose(pending)
        if pose is None or not hor:
            return None
        cs = self.carried(pending)
        f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], pose)
        held, turn = (None, 0.0) if self._held is None else (self._held[0], float(np.remainder(pose[2] - self._held[1] + np.pi,
                                                                                                    2.0 * np.pi) - np.pi))
        out = path_of(cs[:, :2], np.stack([f, s], axis=1), held, turn, hor, norm, tired, flows)
        if keeps:
            self._held = (out["held"], pose[2])
        return out
