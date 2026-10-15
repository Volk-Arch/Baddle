"""СВОЙ КОНУС — пространство тела в одометрии (`Body.odometry`: один интеграл на тонком такте; миг глаза — на времени своего
кадра, `Body.pose_at`; ход — отолиты, поворот — каналы): стоящее и края везёт свой ход, с глазами и без (пространственное
обновление своим движением — Klier & Angelaki 2008; интеграция пути — Mittelstaedt & Mittelstaedt 1980; препятствие
держится, пока ход его везёт — McVea & Pearson 2006); глаз дописывает, невиданное тает законом картины, на которую не
смотрят (`FATIGUE_KEEP`), края — последнего взгляда. ЧТО СТОИТ НЕСЁТ ОДИН НОСИТЕЛЬ — точки тела: каждый кадр они ложатся на
сетчатку этого взгляда (предсказывающее переназначение — Duhamel, Colby & Goldberg 1992), и по ним клетка судит, стояло ли.
Путь — ВОСПРИЯТИЕ, не решение: открытость направления — ОЖИДАЕМАЯ ДАЛЬ ДО ПЕРВОЙ ВСТРЕЧИ (`reach`): доля горизонта, которую
луч проходит, ничего не встретив, — точки одного присутствия существуют вместе (бегущий максимум веры), присутствия
независимы (произведение пропусканий; Beer–Lambert); нога читает направление, куда тело идёт, до встречи со стоящим (о линию
не тормозят); куда идти, решает фиксация взгляда, тело поворачивается за головой (цепь звеньев — `body.acts`); ни веера дуг,
ни аргмакса, ни минимума, ни защёлки курса.
ИСХОД СВОЕГО АКТА учит смысл края обоими знаками, без учителя (Gandhi, Pinto & Gupta 2017; Kahn и др. 2018, 2021): края на
дуге, по которой тело идёт, ложатся в СЛЕД ПРИГОДНОСТИ (`Eligible`), боль снизу — третий фактор; показ не учит — учитель
прячет боль своего акта. Путь — показание `reading`: его читают звенья и взгляд. Тело живёт мир лишь с отолитами (`lives`):
без них нет ни седока, ни пути. Входы — позой и часами тела, законом источника (кузов, оптика), головой (`face`), дугой, по
которой тело идёт (`Acts.arc`); рядом ничьих органов путь не трогает.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from body.self_motion import hands, lives
from body.witnesses import cells_t, dist_cells, lived
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, Meaning


#: ТЕЛО — ±½ высоты глаза вбок, пока источник не объявил кузова; ростом — до глаза
BODY_HALF = 0.5


def body_half(law) -> float:
    """Полуширина тела, высот глаза — закон источника (`half`, м, на `eye_h`); иначе `BODY_HALF`."""
    return float(law["half"]) / float(law["eye_h"]) if "half" in law else BODY_HALF


def body_length(law) -> float:
    """Тело за глазами, высот глаза (глаза обернувшейся головы — у зада кузова) — закон источника (`rear`, м); иначе 0."""
    return float(law["rear"]) / float(law["eye_h"]) if "rear" in law else 0.0


def body_front(law) -> float:
    """Тело впереди глаз, высот глаза — закон источника (`front`, м); иначе 0."""
    return float(law["front"]) / float(law["eye_h"]) if "front" in law else 0.0


#: ЧТЕНИЯ КРАЯ: светлота · линейность · вдоль потока · ближе земли по паре · по ходу · граница сред · линия; смысл находит
#:   исход (`Meaning`: врождённо край закрывает путь наполовину); стоящее не учится — бьёт по физике
READINGS = ("light", "energy", "align", "pair", "motion", "asym", "bar")

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995); ближе — капот
NEAR_POINT = 2.0


def rays() -> np.ndarray:
    """НАПРАВЛЕНИЯ ХОДА — от четверти оборота влево до четверти вправо шагом фовеи: глаз различает направление цели не тоньше
    своей фовеи. → (лучи,) рад, система хода."""
    from vision.eye import default_eye
    n = int(np.ceil(0.5 * np.pi / float(default_eye().thf)))
    return np.linspace(-0.5 * np.pi, 0.5 * np.pi, 2 * n + 1)


def reach(d, p, of, hor: float) -> np.ndarray:
    """ОЖИДАЕМАЯ ДАЛЬ ДО ПЕРВОЙ ВСТРЕЧИ по путям — доля горизонта `hor`: E = ∫₀^hor S(x)dx, S(x) — вероятность ничего не
    встретить до x. Точки одного присутствия (`of` — номер присутствия точки) существуют вместе: S = 1 − бегущий максимум их
    веры `p` (точно при угасании картины одним множителем на взгляд); присутствия независимы — их пропускания множатся
    (Beer–Lambert). `d` (точки × пути) — даль точки вдоль пути (вне пути — горизонт), `p` — вера 0…1."""
    d = np.clip(np.asarray(d, dtype=float), 0.0, float(hor))
    if not d.size:
        return np.ones(d.shape[1] if d.ndim == 2 else 1)
    o = np.argsort(d, axis=0, kind="stable")
    ds = np.take_along_axis(d, o, axis=0)
    ps = np.take_along_axis(np.clip(np.asarray(p, dtype=float), 0.0, 1.0), o, axis=0)
    hs = np.asarray(of)[o]
    S = np.ones_like(ps)
    for h in np.unique(of):
        S = S * (1.0 - np.maximum.accumulate(np.where(hs == h, ps, 0.0), axis=0))
    seg = np.diff(np.concatenate([ds, np.full((1, ds.shape[1]), float(hor))]), axis=0)
    return (ds[0] + (S * seg).sum(axis=0)) / float(hor)


def on_arc(f, s, k, half) -> tuple:
    """ЗАКОН ДУГИ, пройденной телом: точки (вперёд · вбок) × кривизны `k` → (длина дуги до точки, в полосе ли `half` впереди)."""
    F, S = np.asarray(f, dtype=float)[:, None], np.asarray(s, dtype=float)[:, None]
    K = np.atleast_1d(np.asarray(k, dtype=float))[None, :]
    flat = np.abs(K) < 1e-9
    R = 1.0 / np.where(flat, 1e-9, K)
    L = np.where(flat, F, np.abs(R) * np.arctan2(F, np.sign(R) * (R - S)))
    band = np.where(flat, np.abs(S) < half, np.abs(np.hypot(F, S - R) - np.abs(R)) < half)
    return L, band & (L > 0.0)


def toward(k: float, hor: float) -> float:
    """Направление дуги кривизны `k` на горизонте (не дальше четверти оборота), рад."""
    if abs(k) < 1e-9:
        return 0.0
    L = min(float(hor), 0.5 * np.pi / abs(k))
    return float(np.arctan2((1.0 - np.cos(L * k)) / k, np.sin(L * k) / k))


def path_of(stand, edges, now, hor, half, close, view) -> dict:
    """ПУТЬ — ОЖИДАЕМАЯ ДАЛЬ ДО ПЕРВОЙ ВСТРЕЧИ ПО НАПРАВЛЕНИЯМ ХОДА (`reach`, `rays`), система хода, высот глаза: стоящее (вера
    0…1) в полосе тела — одно присутствие, края в меру прожитой боли (`close`) — другое; край ближе ближней точки глаз не
    видит. `now` — дуга, по которой тело идёт; `view` — направления, которые глаза видят (lo, hi рад).
    → {open (доля горизонта до встречи со стоящим по дуге, по которой тело идёт: о линию не тормозят) · way (фокус расширения:
    куда тело идёт, на горизонте) · rays (видимые лучи хода, рад, система хода; None — глаза ни одного не видят) · opened
    (открытость каждого: стоящее ⊕ края; один профиль — взгляду, `colliculus.path_rest`; None — лучей нет)}."""
    hor, k = float(hor), float(now)
    L, band = on_arc(stand[:, 0], stand[:, 1], k, half)
    out = {"open": float(reach(np.where(band, L, hor), np.where(band, stand[:, 2:3], 0.0), np.zeros(len(stand)), hor)[0]),
           "way": toward(k, hor), "rays": None, "opened": None}
    dirs = rays()
    dirs = dirs[(dirs >= float(view[0])) & (dirs <= float(view[1]))]
    if not dirs.size:
        return out
    near = edges[:, 0] >= NEAR_POINT
    f, s = np.r_[stand[:, 0], edges[near, 0]], np.r_[stand[:, 1], edges[near, 1]]
    p = np.r_[stand[:, 2], close(edges[near, 2:]) if near.any() else np.zeros(0)]
    c, sn = np.cos(dirs)[None, :], np.sin(dirs)[None, :]
    along = f[:, None] * c + s[:, None] * sn
    on = (along > 0.0) & (np.abs(s[:, None] * c - f[:, None] * sn) < half)
    out["rays"] = dirs
    out["opened"] = reach(np.where(on, along, hor), np.where(on, p[:, None], 0.0),
                          np.r_[np.zeros(len(stand)), np.ones(int(near.sum()))], hor)
    return out


class Eligible:
    """СЛЕД ПРИГОДНОСТИ того, что прочитано, пока шёл мой акт: копится чтениями (вес — мигов в меру темпа акта), тает законом
    картины (`FATIGUE_KEEP` за миг); каждая его доля кончается раз — болью (третий фактор: Izhikevich 2007; Frey & Morris
    1997) или истаяв на своём ходу без боли («прошёл»; истаявшее стоя забыто, не прожито); смысл (`Meaning`) учится средним
    чтением следа, полный след (`1 / (1 − FATIGUE_KEEP)` мигов) — одно событие."""

    __slots__ = ("x", "m")

    def __init__(self, n: int):
        self.x = np.zeros(int(n))
        self.m = 0.0

    def lay(self, X, w: float) -> None:
        """Чтения `X` (строки) — в след весом `w`."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.size and w > 0.0:
            self.x += float(w) * X.mean(axis=0)
            self.m += float(w)

    def fade(self, meaning, at: float, moments: float, going: float, share: float = 1.0) -> None:
        """Тает за `moments` мигов к часу тела `at`: истаявшее в меру своего хода `going` (0…1) — «прошёл», в доле исхода
        `share`."""
        out = 1.0 - FATIGUE_KEEP ** float(moments)
        lesson = out * self.m * (1.0 - FATIGUE_KEEP) * float(going) * float(share)
        if lesson > 0.0:
            meaning.learn([self.x / self.m], False, at, lesson)
        self.x *= 1.0 - out
        self.m *= 1.0 - out

    def pain(self, meaning, at: float, share: float) -> None:
        """Боль в час тела `at` — всё, что в следе, учит «больно» в доле, которой не объяснило другое (`share`)."""
        if self.m > 0.0:
            meaning.learn([self.x / self.m], True, at, self.m * (1.0 - FATIGUE_KEEP) * float(share))
        self.clear()

    def clear(self) -> None:
        self.x[:] = 0.0
        self.m = 0.0


class Cone:
    """Пространство тела в одометрии и всё, что о нём прожито: `stand` — (X · Y · ниже глаза · когда видели), `edges` — края
    последнего взгляда (X · Y · чтения); `reading` — путь, как его читают звенья и взгляд: {loom, flow, open, way, rays,
    opened} (None — глаз ещё не читал)."""

    def __init__(self):
        import threading
        self._lock = threading.RLock()  # тонкий такт и взгляд — два потока
        self.stand = np.zeros((0, 4))
        self._cand = np.zeros((0, 3))    # стоящее прошлого взгляда, ещё не подтверждённое (X · Y · ниже глаза)
        self.edges = np.zeros((0, 2 + len(READINGS)))
        self._far = np.zeros(dist_cells().size)   # карта дали линий (`horizon`)
        self._witness = None             # точность хода и глаз ⊕ узор пары
        self._meaning = Meaning(READINGS)  # чем край грозит — прожито исходом акта
        self._trace = Eligible(len(READINGS))      # края на моей дуге — ждут исхода
        self._back = False               # голова назад (`face`): глаза у зада кузова
        self._ahead = 0.0                # куда идёт тело в системе головы, рад (`Head.feel`)
        self._seen = None                # что прочёл последний взгляд: {loom, flow}; None — не читал
        self._look_s = 0.0               # шаг последнего взгляда, с
        self.reading = None              # показание пути; None — глаз ещё не читал

    def face(self, own) -> None:
        """Голова встала, как прочувствовала (`Head.feel`): назад ли и куда идёт тело в голове — разом под замком (тонкий такт
        читает голову пути)."""
        with self._lock:
            self._back, self._ahead = bool(own["back"]), float(own["ahead"])

    def _eyes(self, odo, law) -> tuple:
        """Поза глаз в системе хода по позе тела `odo` (тонкий такт — `Body.odometry`, миг глаза — `Body.pose_at` на времени
        кадра; голова назад — глаза у зада кузова) → (x, y, курс)."""
        x, y, h = odo[0], odo[1], odo[2]
        if not self._back:
            return x, y, h
        r = body_length(law)
        h = h + np.pi
        return x + r * np.cos(h), y + r * np.sin(h), h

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

    def carried(self, eyes) -> np.ndarray:
        """Стоящее в системе хода от глаз `eyes` (x, y, курс): (вперёд · вбок · ниже глаза · когда)."""
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], eyes)
        return np.stack([f, s, self.stand[:, 2], self.stand[:, 3]], axis=1)

    def _retina(self, pts, eyes, foe) -> tuple:
        """Точки тела (X · Y · ниже глаза …) на сетчатке взгляда: клетка, чьё поле вмещает луч точки (`cell_of`; ход течёт от
        фокуса расширения `foe`, система взгляда) → (кольцо, спица, легло ли — и луч встречает землю, ниже глаза)."""
        from vision.eye import cell_of, default_eye
        f, s = self._to_travel(pts[:, 0], pts[:, 1], eyes)
        cx = np.arctan2(s, f)
        cg = np.arctan2(pts[:, 2], np.hypot(f, s))
        r, k, inside = cell_of(default_eye(), cx + float(foe[0]), float(foe[1]) - cg)
        return r, k, inside & (pts[:, 2] > 0.0)

    def _there(self, t: float) -> np.ndarray:
        """Вера стоящего — тает законом картины, на которую не смотрят."""
        return FATIGUE_KEEP ** (np.clip(t - self.stand[:, 3], 0.0, None) / float(MOMENT_S))

    def keep(self, stand, edges, cand, eyes, t: float) -> None:
        """Взгляд дописал стоящее, края и неподтверждённое (система хода от глаз `eyes`, часы тела `t`); ближе ближней точки —
        свежо, пока тело не минует (взгляд не проверит)."""
        with self._lock:
            stand = stand.copy()
            stand[np.hypot(stand[:, 0], stand[:, 1]) < NEAR_POINT, 3] = t
            X, Y = self._to_world(stand[:, 0], stand[:, 1], eyes)
            self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1)
            Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], eyes)
            self.edges = np.c_[Xe, Ye, edges[:, 2:]]
            Xc, Yc = self._to_world(cand[:, 0], cand[:, 1], eyes)
            self._cand = np.c_[Xc, Yc, cand[:, 2]]

    def outcome(self, hurt: bool, below: bool, going: float, dt: float, odo, law) -> None:
        """ИСХОД АКТА тонкого такта (`house/moment.lived_moment`) по одометрии тела `odo` и закону источника: смысл края учится
        следом пригодности лишь исходом своего акта (`hands`; учитель прячет боль своего акта — уроки одного знака уходят в
        свободный член): боль снизу — всё, что в следе, «больно» за вычетом объяснённого стоящим под телом (Rescorla & Wagner
        1972); удар о тело краю не урок, след отпускается; иначе след тает в меру своего хода (`going`, 0…1) — «прошёл».
        Удар о тело (не снизу) — ещё и КАСАНИЕ (`_touch`): свидетель стоящего у всякого тела."""
        with self._lock:
            eyes, t = self._eyes(odo, law), float(odo[3]) + float(dt)       # исход — на конце такта
            if not hands(law) or (hurt and not below):
                self._trace.clear()                         # в чужих руках исход не мой; удар о тело краю не урок
            elif hurt:
                self._trace.pain(self._meaning, t, 1.0 - self._under(eyes, float(odo[3]), law))
            else:
                self._trace.fade(self._meaning, t, float(dt) / float(MOMENT_S), going)
            if hurt and not below:
                self._touch(eyes, float(odo[3]), law)       # упёрлось — там стоит

    def _under(self, eyes, t: float, law) -> float:
        """Вера стоящего под телом (от зада до переда, в полосе тела) — объясняет боль снизу."""
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], eyes)
        front, body = body_front(law), body_length(law)
        ahead, behind = (0.0, body + front) if self._back else (front, body)   # глядя назад, глаза у зада
        on = (f >= -behind) & (f <= ahead) & (np.abs(s) < body_half(law))
        return float(self._there(t)[on].max()) if on.any() else 0.0

    def _touch(self, eyes, t: float, law) -> None:
        """КАСАНИЕ — третий свидетель стоящего (после глаз и хода): тело упёрлось — у его переда в полосе хода стоит (обернувшись
        — у зада, глаза там же), вера полная; держится, пока тело его не минует, и тает законом картины, на которую не
        смотрят (McVea & Pearson 2006: препятствие помнит тело, не глаз)."""
        f = (0.0 if self._back else body_front(law)) + body_half(law)
        X, Y = self._to_world(np.array([f]), np.array([0.0]), eyes)
        self.stand = np.r_[self.stand, [[float(X[0]), float(Y[0]), 0.0, t]]]

    def meaning_to_dict(self) -> dict:
        """Смысл края; переживает сон."""
        return self._meaning.to_dict()

    def meaning_from_dict(self, d: dict) -> None:
        self._meaning.restore(d)

    def horizon(self) -> float:
        """ГОРИЗОНТ — докуда глаз видит землю, высот глаза: центр масс популяционной карты лог-дали линий (дальние голосуют
        громче — дальняя у точки схода открывает всё), тающей законом картины; врождённое — часть карты с рождения: один
        взгляд на даль покоя взгляда (`EYE_REST_DEG`), он не тает."""
        from vision.eye import EYE_REST_DEG
        rest = np.log2(1.0 / np.tan(np.radians(EYE_REST_DEG)))
        with self._lock:
            w = self._far
            return float(2.0 ** ((rest + float(w @ np.log2(dist_cells()))) / (1.0 + float(w.sum()))))

    def _tick(self, hor: float, arc: float, eyes, t: float, law) -> dict:
        """Путь такта (`path_of`) — по дуге, по которой тело идёт (`arc`), на горизонте `hor`."""
        cs = self.carried(eyes)
        f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], eyes)
        edges = np.c_[f, s, self.edges[:, 2:]]
        stand = np.c_[cs[:, :2], self._there(t)]
        # видят глаза — поле пары вокруг головы (поле/2 ⊕ разворот наружу, не шире полуполя тела; система хода:
        #   обернувшись, глаза смотрят назад кузова)
        from vision.eye import FIELD_HALF_DEG
        from vision.optics import optics_of
        o = optics_of(law)
        fov = np.radians(min(0.5 * o["fov_deg"] + o["toe_deg"], FIELD_HALF_DEG))
        return path_of(stand, edges, arc, hor, body_half(law), self._meaning.of, (-self._ahead - fov, -self._ahead + fov))

    def witness_to_dict(self) -> "dict | None":
        """Свидетели с ключом источника (`Sight.source`); переживают сон."""
        w = self._witness
        if w is None:
            return None
        return {"source": list(w["source"]), "flow": w["flow"].to_list(), "eyes": w["eyes"].to_list(), "D": w["D"].to_list()}

    def wake(self, witness: "dict | None", meaning: dict) -> None:
        """Прожитое пути из связки: свидетели (на своей камере; None — не прожиты) и смысл края."""
        if witness is not None:
            self.witness_from_dict(witness)
        self.meaning_from_dict(meaning)

    def witness_from_dict(self, d: dict) -> None:
        w = lived(tuple(d["source"]), len(d["flow"][0]))
        w["flow"].restore(d["flow"])
        w["eyes"].restore(d["eyes"])
        w["D"].restore(d["D"])
        self._witness = w

    def rider(self, pace: float, arc: float, law, odo, gaze, own):
        """Путь — седок записи шага поля: читает клетки тем же повтором на устройстве (`InnerEye.step`). `pace` — ход тела, 1/с;
        `arc` — дуга, по которой оно идёт; `law` — закон источника; `odo` — поза тела на времени кадра, `gaze` — взгляд, `own`
        — голова (`Head.feel`): точки тела ложатся на сетчатку этого кадра; без отолитов тела нет — седок не садится. →
        plug(источник `source_of`, есть ли пара, шаг с) → (читатель клеток, входы `cells_t`) — до взгляда: всё это знает
        источник."""
        if not lives(law):
            return lambda source, paired, step_s: (None, None)

        def plug(source, paired, step_s):
            from vision.eye import default_eye
            eye = default_eye()
            foe = (float(own["ahead"]) - float(gaze[0]), -float(gaze[1]))
            return self.reader(), self.cells_args(source, paired, step_s, pace, arc, law, self._stood(odo, law, foe, eye))
        return plug

    def _stood(self, odo, law, foe, eye) -> np.ndarray:
        """СТОЯВШЕЕ — точки тела на сетчатке кадра: вера стоящего ⊕ неподтверждённое прошлого взгляда (вера полная, один
        взгляд); в клетке — самая верная. → (кольца × спицы)."""
        with self._lock:
            eyes = self._eyes(odo, law)
            out = np.zeros((eye.rings, eye.spokes))
            for pts, p in ((self.stand, self._there(float(odo[3]))), (self._cand, np.ones(len(self._cand)))):
                r, k, seen = self._retina(pts, eyes, foe)
                np.maximum.at(out, (r[seen], k[seen]), p[seen])
            return out

    def cells_args(self, source, paired: bool, step_s: float, pace: float, arc: float, law, stood) -> np.ndarray:
        """Входы `cells_t` (порядок — там); свидетели другой камеры (`source`, `vision.eye.source_of`) этому взгляду не
        свидетели — читаются непрожитые; рождает их миг пути (`read`)."""
        from vision.eye import default_eye
        wit = self._witness
        if not self._same_camera(source):
            wit = lived(source, default_eye().rings)
        gear = -1.0 if self._back else 1.0                                   # глядя назад, пятясь — вперёд
        D = wit["D"].center()
        return np.r_[gear * float(pace) * float(step_s), max(float(step_s), 1e-9), 0.0 if D is None or not D > 0.0 else D,
                     body_half(law), 1.0 if paired else 0.0, arc, wit["flow"].of(), wit["eyes"].of(), stood.ravel()]

    @staticmethod
    def reader() -> SimpleNamespace:
        """Читатель клеток записи шага (`cells_t`): своих буферов на устройстве нет — что стояло, приносят точки тела во входах.
        → (fn,)."""
        import torch as _torch

        def fn(grid, step, q, mu):
            out = cells_t(grid, grid.fine, q, mu, step.seen, step.disp, step.fuse, step.fz, step.flum, step.fseen, step.foe,
                          step.magno, step.args, int(q.shape[0]))
            row = _torch.cat([_torch.as_tensor(t).reshape(-1).double() for t in
                              (out["fresh"], out["saw_ground"], out["stand"], out["points"], out["loom"], out["anyq"],
                               out["scene"], out["flow_ss"], out["flow_n"], out["eyes_ss"], out["eyes_n"], out["D"],
                               out["D_ok"], out["fovea"], out["votes"])])
            return row, out["lines"].float()
        return SimpleNamespace(fn=fn)

    def _same_camera(self, source) -> bool:
        """Свидетели прожиты на камере источника `source` (`vision.eye.source_of`)."""
        from vision.eye import default_eye
        wit = self._witness
        return wit is not None and wit["source"] == source and len(wit["flow"]) == default_eye().rings

    def read(self, m, own, odo, law) -> "tuple | None":
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ: записанное шагом (`cells_t`, клетки стоячего поля снимка `m`) → свидетели, горизонт и память тела
        (`keep`) по позе тела `odo` на времени кадра; путь ложится следом (`lie`). Сменилась камера взгляда — свидетели заново
        (записи нет — нечему свидетельствовать). → свидетель своего хода (`_pace`) или None."""
        sight = m["sight"]
        with self._lock:
            if m["cells"] is not None and not self._same_camera(sight.source):
                self._witness = lived(sight.source, int(np.asarray(sight.ecc).size))
            self._seen, pace = self._read(m, own, self._eyes(odo, law), float(odo[3]))
            return pace

    def _read(self, m, own, eyes, t: float) -> tuple:
        """→ ({loom, flow} этого взгляда; None — записи нет, свидетель своего хода | None)."""
        cells, field, step_s = m["cells"], m["field"], float(own["step_s"])
        if cells is None or not step_s > 0.0:
            return None, None
        self._look_s = step_s
        row, lines = cells
        r, sp = field.ecc.size, field.alpha.size
        n = r * sp
        at = 0

        def take(k):
            nonlocal at
            a = row[at:at + k]
            at += k
            return a
        fresh, saw, stand = (take(n).reshape(r, sp) > 0.5 for _ in range(3))
        points = take(3 * n).reshape(r, sp, 3)
        loom, anyq, scene = take(3)
        flow_ss, flow_n, eyes_ss, eyes_n = take(r), take(r), take(r), take(r)
        d_seen, d_ok, fovea = take(3)
        votes = take(dist_cells().size)
        wit = self._witness
        wit["flow"].live(flow_ss, flow_n, t)
        wit["eyes"].live(eyes_ss, eyes_n, t)
        if d_ok > 0.5:
            wit["D"].add(float(d_seen), t)
        out = {"loom": None if not anyq > 0.5 else (max(0.0, float(loom)) / step_s if np.isfinite(loom) else 0.0),
               "flow": float(scene) if np.isfinite(scene) else None}
        # карта дали линий: голоса взгляда — одна единица на взгляд, прежнее тает законом картины
        self._far = self._far * FATIGUE_KEEP ** (step_s / float(MOMENT_S)) + (votes / votes.sum() if votes.sum() > 0.0 else 0.0)
        carried, cel = self._carry(field.foe, saw, eyes, t)
        # свежее стоящее — заново, прежнее — где свежего нет
        kept = carried[~(cel[2] & fresh[cel[0], cel[1]])]
        pts = points[fresh]
        e = lines[lines[..., 0] > HALF_SATURATED]
        er = 1.0 / np.tan(np.clip(e[:, 2], 1e-6, None))
        self.keep(np.r_[np.c_[pts, np.full(len(pts), t)], kept], np.c_[er, er * np.tan(e[:, 1]), e[:, 3:10]],
                  points[stand & ~fresh], eyes, t)
        return out, self._pace(m, own, float(fovea), wit, step_s)

    def _pace(self, m, own, fovea: float, wit, step_s: float) -> "tuple | None":
        """СВИДЕТЕЛЬ СВОЕГО ХОДА — трансляционный VOR (Paige & Tomko 1991; Laurens & Angelaki 2011): держимое фовеей сбоку от
        фокуса расширения уходит от него своим параллаксом `v·n·sin β`; близость `n` — диспаритет фовеи в мере узора пары;
        сдвиг под фовеей читан в доле магно (`InnerEye.magno`: свой скачок гасит чтение хода), точность — в той же доле. →
        (ход вдоль своего хода, высот глаза/с; его дисперсия) или None — магно молчало, не видит парой, узор не прожит."""
        D, mg = wit["D"].center(), float(m["field"].magno)
        if not mg > 0.0 or D is None or not D > 0.0 or not np.isfinite(fovea) or not fovea > 0.0:
            return None
        g = m["sight"].gaze
        u = np.array([float(g[0]) - float(own["ahead"]), float(g[1])])        # от фокуса расширения к держимому, рад
        beta = float(np.hypot(*u))
        near = fovea / D                                                     # 1/высота глаза
        lever = near * np.sin(beta)
        if not lever > 0.0:
            return None
        par = (np.asarray(m["field"].held_shift(), dtype=float) + np.asarray(own["turn"], dtype=float)) @ (u / beta)
        v = float(par) / step_s / lever / mg
        sd = float(wit["eyes"].of()[0])
        var = (float(m["field"].sigma[0]) / step_s / lever / mg) ** 2 + (v * sd / fovea) ** 2
        return (-v if self._back else v), var

    def lie(self, arc: float, going, odo, law) -> None:
        """Путь ложится по дуге, по которой тело идёт (`arc`), от того, что прочёл взгляд (`read`); края на этой дуге ложатся в
        след пригодности в меру темпа своего акта (`going`, `Acts.going`: стоя акта нет — и пригодности) — ждут исхода;
        показание (`reading`) — одним присвоением: тонкий такт не видит его половиной."""
        with self._lock:
            out = {"loom": None, "open": None, "flow": None, "way": None, "rays": None, "opened": None}
            if self._seen is not None:
                out.update(self._seen)
                eyes, hor = self._eyes(odo, law), self.horizon()
                out.update(self._tick(hor, arc, eyes, float(odo[3]), law))
                f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], eyes)
                L, band = on_arc(f, s, arc, body_half(law))
                on = band[:, 0] & (L[:, 0] < hor)
                self._trace.lay(self.edges[on, 2:], float(going) * self._look_s / float(MOMENT_S))
            self.reading = out

    def _carry(self, foe, saw, eyes, t: float) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (околотелесное пространство — Graziano & Gross 1994…98: держится и у бока, где глаз нет) и
        стоит, пока свидетель не увидит там землю (`saw`) — земля свидетель лишь того, чей луч её встречает (ниже глаза):
        точку касания тело кладёт на высоте глаза, её взгляд не стирает и свежим не подменяет — держится, пока тело её не
        минует, и тает законом картины (`_there`). → (вперёд · вбок · ниже глаза · когда; (кольцо, спица, легло ли))."""
        self.stand = self.stand[self._there(t) > 1.0 - FATIGUE_KEEP]   # вера тоньше таяния за миг — истаяла
        c = self.carried(eyes)                                  # увёз мой ход
        r, k, seen = self._retina(self.stand, eyes, foe)
        keep = ~(seen & saw[r, k])
        return c[keep], (r[keep], k[keep], seen[keep])           # вне взгляда — памятью хода

    def thin(self, arc: float, odo, law) -> "dict | None":
        """Путь на каждом тонком такте по дуге, по которой тело идёт сейчас (`arc`): звенья читают пространство сейчас, не миг
        взгляда (и с закрытыми глазами). → показание пути; None — глаз ещё не читал."""
        with self._lock:
            if self.reading is None or self._seen is None:
                return self.reading
            path = self._tick(self.horizon(), arc, self._eyes(odo, law), float(odo[3]), law)
            self.reading = {**self.reading, **path}            # одним присвоением: миг глаза держит прежнее целым
            return self.reading
