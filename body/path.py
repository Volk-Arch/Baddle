"""СВОЙ КОНУС — пространство тела в одометрии (`Body.odometry`: один интеграл на тонком такте; миг глаза — на времени своего
кадра, `Body.pose_at`; ход — отолиты, поворот — каналы): стоящее и края везёт свой ход, с глазами и без (пространственное
обновление своим движением — Klier & Angelaki 2008; интеграция пути — Mittelstaedt & Mittelstaedt 1980; препятствие
держится, пока ход его везёт — McVea & Pearson 2006); глаз дописывает, невиданное тает законом картины, на которую не
смотрят (`FATIGUE_KEEP`), края — последнего взгляда. Путь — ВОСПРИЯТИЕ, не решение: свободная даль по направлениям хода —
стоящее и края в меру прожитой боли закрывают луч; открытость видимых лучей зовёт взгляд одним профилем, нога читает
направление, куда тело идёт, до встречи со стоящим (о линию не тормозят); куда идти, решает фиксация взгляда, тело
поворачивается за головой (цепь звеньев — `body.acts`); ни веера дуг, ни аргмакса, ни защёлки курса.
ИСХОД СВОЕГО АКТА учит смысл края обоими знаками, без учителя (Gandhi, Pinto & Gupta 2017; Kahn и др. 2018, 2021); показ не
учит — учитель прячет боль своего акта (Рескорла–Вагнер обоими знаками, а уроки показа — одного); ближнее учит дальнее
(Dahlkamp и др. 2006). Путь — показание `reading`: его читают звенья и взгляд. Тело живёт мир лишь с отолитами (`lives`):
без них нет ни седока, ни пути. Входы — позой и часами тела, законом источника (кузов, оптика), головой (`face`), дугой, по
которой тело идёт (`Acts.arc`); рядом ничьих органов путь не трогает.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from body.self_motion import hands, lives
from body.witnesses import cells_t, lived
from house.laws import EVENT_WINDOW_S, FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, Meaning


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


#: ЧТЕНИЯ КРАЯ: светлота · энергия · вдоль потока · ближе земли по паре · по ходу · граница сред · линия; смысл находит исход
#:   (`Meaning`: врождённо край закрывает путь наполовину); стоящее не учится — бьёт по физике
READINGS = ("light", "energy", "align", "pair", "motion", "asym", "bar")

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995); ближе — капот
NEAR_POINT = 2.0


def rays() -> np.ndarray:
    """НАПРАВЛЕНИЯ ХОДА — от четверти оборота влево до четверти вправо шагом фовеи: глаз различает направление цели не тоньше
    своей фовеи. → (лучи,) рад, система хода."""
    from vision.eye import default_eye
    n = int(np.ceil(0.5 * np.pi / float(default_eye().thf)))
    return np.linspace(-0.5 * np.pi, 0.5 * np.pi, 2 * n + 1)


def free_along(f, s, p, dirs, half, hor) -> np.ndarray:
    """СВОБОДНАЯ ДАЛЬ ЛУЧЕЙ `dirs` (рад, система хода), высот глаза, не дальше горизонта `hor`: точка (вперёд `f` · вбок `s`) в
    полосе тела на луче закрывает его в своей мере `p` (вера стоящего, ожидание боли края) — даль d + (горизонт − d)·(1 − p);
    луч закрывает та, что закрывает сильнее (одна вещь — одно присутствие: её точки не множатся)."""
    f, s, p = (np.asarray(v, dtype=float) for v in (f, s, p))
    if not f.size:
        return np.full(len(dirs), float(hor))
    c, sn = np.cos(dirs)[None, :], np.sin(dirs)[None, :]
    along = f[:, None] * c + s[:, None] * sn
    on = (along > 0.0) & (along < hor) & (np.abs(s[:, None] * c - f[:, None] * sn) < half)
    return np.where(on, along + (hor - along) * (1.0 - np.clip(p, 0.0, 1.0)[:, None]), float(hor)).min(axis=0)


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
    """ПУТЬ — СВОБОДНАЯ ДАЛЬ ПО НАПРАВЛЕНИЯМ ХОДА (`rays`), система хода, высот глаза: стоящее (вера 0…1) в полосе тела закрывает
    луч, край — в меру прожитой боли (`close`), край ближе ближней точки глаз не видит. `now` — дуга, по которой тело идёт;
    `view` — направления, которые глаза видят (lo, hi рад): где глаз не видел, там не открыто, а неизвестно (⊗ «свободно =
    не видно»).
    → {open (доля горизонта до встречи со стоящим по дуге, по которой тело идёт: о линию не тормозят; куда тело идёт, а
    глаза не видят, — «не знаю», закрыто наполовину от ближней точки) · way (фокус расширения: куда тело идёт, на горизонте) ·
    rays (видимые лучи хода, рад, система хода; None — глаза ни одного не видят) · opened (открытость каждого — доля
    горизонта: стоящее ⊕ края в меру прожитой боли; один профиль — взгляду, `colliculus.path_rest`; None — лучей нет)}."""
    hor, k = float(hor), float(now)
    way = toward(k, hor)
    free = hor
    if len(stand):
        L, band = on_arc(stand[:, 0], stand[:, 1], k, half)
        L = L[:, 0]
        on = band[:, 0] & (L < (hor if abs(k) < 1e-9 else min(hor, np.pi / abs(k))))   # не дальше горизонта и полуоборота
        free = float(np.where(on, L + (hor - L) * (1.0 - np.clip(stand[:, 2], 0.0, 1.0)), hor).min())
    if not float(view[0]) <= way <= float(view[1]):
        free = min(free, NEAR_POINT + (1.0 - HALF_SATURATED) * (hor - NEAR_POINT))
    out = {"open": free / hor, "way": way, "rays": None, "opened": None}
    dirs = rays()
    dirs = dirs[(dirs >= float(view[0])) & (dirs <= float(view[1]))]
    if not dirs.size:
        return out
    near = edges[:, 0] >= NEAR_POINT
    hurts = close(edges[near, 2:]) if near.any() else np.zeros(0)                    # ожидание боли у края
    out["rays"] = dirs
    out["opened"] = np.minimum(free_along(stand[:, 0], stand[:, 1], stand[:, 2], dirs, half, hor),
                               free_along(edges[near, 0], edges[near, 1], hurts, dirs, half, hor)) / hor
    return out


class Cone:
    """Пространство тела в одометрии и всё, что о нём прожито: `stand` — (X · Y · ниже глаза · когда видели), `edges` — края
    последнего взгляда (X · Y · чтения); `reading` — путь, как его читают звенья и взгляд: {loom, flow, open, way, rays,
    opened} (None — глаз ещё не читал)."""

    def __init__(self):
        import threading
        self._lock = threading.RLock()  # тонкий такт и взгляд — два потока
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2 + len(READINGS)))
        self._stood = None               # стоявшее прошлым шагом, на устройстве
        self._reach = None               # горизонт (`Lived`, окно глаза)
        self._witness = None             # точность хода и глаз ⊕ узор пары
        self._meaning = Meaning(READINGS)  # чем край грозит — прожито исходом акта
        self._lies = None                # взгляд пути: (поза, часы, стоящее (вперёд · вбок · вера), края)
        self._pending = []               # ждут исхода
        self._back = False               # голова назад (`face`): глаза у зада кузова
        self._ahead = 0.0                # куда идёт тело в системе головы, рад (`Head.feel`)
        self._seen = None                # что прочёл последний взгляд: {loom, flow}; None — не читал
        self.reading = None              # показание пути; None — глаз ещё не читал

    def face(self, own) -> None:
        """Голова встала, как прочувствовала (`Head.feel`): обернулась или вернулась — стоявшее и ждущие заново (пространство
        тела разворачивается кругом); разом под замком — тонкий такт читает голову пути."""
        with self._lock:
            if own["flip"]:
                if self._stood is not None:
                    self._stood.zero_()                          # буфер записи шага — гасится на месте
                self._pending = []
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
        if not len(self.stand):
            return np.zeros((0, 4))
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], eyes)
        return np.stack([f, s, self.stand[:, 2], self.stand[:, 3]], axis=1)

    def keep(self, stand, edges, eyes, t: float) -> None:
        """Взгляд дописал стоящее и края (система хода от глаз `eyes`, часы тела `t`); ближе ближней точки — свежо, пока тело
        не минует (взгляд не проверит)."""
        with self._lock:
            stand = stand.copy()
            stand[np.hypot(stand[:, 0], stand[:, 1]) < NEAR_POINT, 3] = t
            X, Y = self._to_world(stand[:, 0], stand[:, 1], eyes)
            self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1) if len(stand) else np.zeros((0, 4))
            Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], eyes)
            self.edges = np.c_[Xe, Ye, edges[:, 2:]] if len(edges) else np.zeros((0, 2 + len(READINGS)))

    def outcome(self, hurt: bool, below: bool, still: bool, odo, law) -> None:
        """ИСХОД АКТА тонкого такта (`house/moment.lived_moment`) по одометрии тела `odo` и закону источника: смысл края учится
        на пройденной дуге (`_learn`) лишь исходом своего акта (`hands`): учитель прячет боль своего акта — уроки одного знака
        уходят в свободный член (показ автопилота 10-14: 0.5 → 0.166); удар о тело (не снизу) — ещё и КАСАНИЕ (`_touch`):
        свидетель стоящего у всякого тела."""
        with self._lock:
            eyes = self._eyes(odo, law)
            if hands(law):
                self._learn(hurt, hurt and below, still, eyes, float(odo[3]), law)
            else:
                self._pending = []                          # в чужих руках исход не мой — ждущие отпускаются
            if hurt and not below:
                self._touch(eyes, float(odo[3]), law)       # упёрлось — там стоит

    def _touch(self, eyes, t: float, law) -> None:
        """КАСАНИЕ — третий свидетель стоящего (после глаз и хода): тело упёрлось — у его переда в полосе хода стоит (обернувшись
        — у зада, глаза там же), вера полная; держится, пока тело его не минует, и тает законом картины, на которую не
        смотрят (McVea & Pearson 2006: препятствие помнит тело, не глаз)."""
        f = (0.0 if self._back else body_front(law)) + body_half(law)
        X, Y = self._to_world(np.array([f]), np.array([0.0]), eyes)
        self.stand = np.r_[self.stand, [[float(X[0]), float(Y[0]), 0.0, t]]]

    def _learn(self, hurt: bool, below: bool, still: bool, eyes, t: float, law) -> None:
        """Исход на дуге, пройденной от позы взгляда: тело прошло всем собой дальше ближней точки без боли — что лежало на
        пройденном, «прошёл»; боль снизу (`below`) — что лежало под телом, от зада до переда; удар о тело краю не урок; боль
        стоявшего тела (`still`) — не его акт, ждущие отпускаются. Края делят событие поровну, боль — за вычетом объяснённой
        стоящим (Rescorla & Wagner 1972), весом |исход − ожидание| (Pearce & Hall 1980)."""
        if not self._pending:
            return
        if hurt and still:
            self._pending = []
            return
        front, body = body_front(law), body_length(law)
        ahead, behind = (0.0, body + front) if self._back else (front, body)   # глядя назад, глаза у зада
        keep = []
        half = body_half(law)
        w = self._meaning.weights()                         # удивление — против ожидания до исхода
        for p0, t0, sp, pts in self._pending:
            f, s = self._to_travel(eyes[0], eyes[1], p0)
            d = float(np.hypot(f, s))
            if not hurt and d - behind < NEAR_POINT:
                if t - t0 < float(EVENT_WINDOW_S):
                    keep.append((p0, t0, sp, pts))
                continue
            if not f > 0.0 or (hurt and not below):
                continue                                       # ушло не туда, куда смотрел взгляд; удар о тело
            k = float(2.0 * s / (f * f + s * s))              # кривизна пройденного
            lo, hi = (d - behind, d + ahead) if hurt else (0.0, d - behind)   # под телом · пройдено всем телом

            def lay(x):
                L, band = on_arc(x[:, 0], x[:, 1], k, half)
                return band[:, 0] & (L[:, 0] >= lo) & (L[:, 0] < hi)
            hit = lay(sp)
            ps = float(sp[hit, 2].max()) if hit.any() else 0.0   # стоящее объясняет боль
            on = lay(pts)
            if on.any():
                self._meaning.learn(pts[on, 2:], hurt, t, (1.0 - ps) if hurt else 1.0, w)
        self._pending = keep

    def meaning_to_dict(self) -> dict:
        """Смысл края; переживает сон."""
        return self._meaning.to_dict()

    def meaning_from_dict(self, d: dict) -> None:
        self._meaning.restore(d)

    def horizon(self) -> "float | None":
        """Горизонт — докуда глаз видит землю (верхний дециль дали линий, прожитый за окно глаза), высот глаза; None — не
        прожит."""
        with self._lock:
            return None if self._reach is None else self._reach.center()

    def _tick(self, hor, arc: float, eyes, t: float, law) -> "dict | None":
        """Путь такта (`path_of`) — по дуге, по которой тело идёт (`arc`), не дальше горизонта `hor`."""
        if not hor:
            return None
        cs = self.carried(eyes)
        there = FATIGUE_KEEP ** (np.clip(t - cs[:, 3], 0.0, None) / float(MOMENT_S))
        f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], eyes)
        edges = np.c_[f, s, self.edges[:, 2:]]
        stand = np.c_[cs[:, :2], there]
        self._lies = (eyes, t, stand, edges)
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
        w = lived(tuple(d["source"]), len(d["flow"]))
        w["flow"].restore(d["flow"])
        w["eyes"].restore(d["eyes"])
        w["D"].restore(d["D"])
        self._witness = w

    def rider(self, pace: float, arc: float, law):
        """Путь — седок записи шага поля: читает клетки тем же повтором на устройстве (`InnerEye.step`). `pace` — ход тела, 1/с;
        `arc` — дуга, по которой оно идёт; `law` — закон источника; без отолитов тела нет — седок не садится. → plug(источник
        `source_of`, есть ли пара, шаг с) → (читатель клеток, входы `cells_t`) — до взгляда: всё это знает источник."""
        if not lives(law):
            return lambda source, paired, step_s: (None, None)

        def plug(source, paired, step_s):
            from vision.eye import default_eye
            eye = default_eye()
            return self.reader((eye.rings, eye.spokes)), self.cells_args(source, paired, step_s, pace, arc, law)
        return plug

    def cells_args(self, source, paired: bool, step_s: float, pace: float, arc: float, law) -> np.ndarray:
        """Входы `cells_t` (порядок — там); свидетели другой камеры (`source`, `vision.eye.source_of`) этому взгляду не
        свидетели — читаются непрожитые; рождает их миг пути (`read`)."""
        from vision.eye import default_eye
        wit = self._witness
        if not self._same_camera(source):
            wit = lived(source, default_eye().rings)
        gear = -1.0 if self._back else 1.0                                   # глядя назад, пятясь — вперёд
        D = wit["D"].center()
        return np.r_[gear * float(pace) * float(step_s), max(float(step_s), 1e-9), 0.0 if D is None or not D > 0.0 else D,
                     body_half(law), 1.0 if paired else 0.0, arc, wit["flow"].of(), wit["eyes"].of()]

    def reader(self, shape) -> SimpleNamespace:
        """Читатель клеток записи шага (`cells_t`); стоявшее — буфер на устройстве (`held`), его везёт поле своей картой шага
        (на саккаде — переназначение) и отдаёт читателю с данными шага. → (fn, held)."""
        import torch as _torch
        from house.device import torch_device
        _t, dev = torch_device()
        if self._stood is None or tuple(self._stood.shape) != tuple(shape):
            self._stood = _torch.zeros(tuple(shape), dtype=_torch.bool, device=dev)
        stood = self._stood

        def fn(grid, step, q, mu, carried):
            out = cells_t(grid, grid.fine, q, mu, step.seen, step.disp, step.fuse, carried[0] >= HALF_SATURATED, step.fz,
                          step.flum, step.fseen, step.foe, step.args, int(q.shape[0]))
            stood.copy_(out["stand"])
            row = _torch.cat([_torch.as_tensor(t).reshape(-1).double() for t in
                              (out["fresh"], out["saw_ground"], out["points"], out["loom"],
                               out["anyq"], out["scene"], out["flow_spread"], out["eyes_spread"], out["D"], out["D_ok"],
                               out["reach"])])
            return row, out["lines"].float()
        return SimpleNamespace(fn=fn, held=(stood,))

    def _same_camera(self, source) -> bool:
        """Свидетели прожиты на камере источника `source` (`vision.eye.source_of`)."""
        from vision.eye import default_eye
        wit = self._witness
        return wit is not None and wit["source"] == source and len(wit["flow"]) == default_eye().rings

    def read(self, cells, step_s: float, field, odo, law, sight) -> None:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ: записанное шагом (`cells_t`, клетки стоячего поля `field`) → свидетели, горизонт и память тела
        (`keep`) по позе тела `odo` на времени кадра; путь ложится следом (`lie`). Сменилась камера взгляда `sight` —
        свидетели заново (записи нет — нечему свидетельствовать)."""
        with self._lock:
            if cells is not None and not self._same_camera(sight.source):
                self._witness = lived(sight.source, int(np.asarray(sight.ecc).size))
            self._seen = self._read(cells, step_s, field, self._eyes(odo, law), float(odo[3]))

    def _read(self, cells, step_s: float, field, eyes, t: float) -> "dict | None":
        """→ {loom, flow} этого взгляда; None — записи нет."""
        from house.laws import Lived
        if cells is None or not step_s > 0.0:
            return None
        row, lines = cells
        r, sp = field.ecc.size, field.alpha.size
        n = r * sp
        at = 0

        def take(k):
            nonlocal at
            a = row[at:at + k]
            at += k
            return a
        fresh, saw = (take(n).reshape(r, sp) > 0.5 for _ in range(2))
        points = take(3 * n).reshape(r, sp, 3)
        loom, anyq, scene = take(3)
        flow_spread, eyes_spread = take(r), take(r)
        d_seen, d_ok, reach = take(3)
        wit = self._witness
        wit["flow"].live(flow_spread, t)
        wit["eyes"].live(eyes_spread, t)
        if d_ok > 0.5:
            wit["D"].add(float(d_seen), t)
        out = {"loom": None if not anyq > 0.5 else (max(0.0, float(loom)) / step_s if np.isfinite(loom) else 0.0),
               "flow": float(scene) if np.isfinite(scene) else None}
        # ГОРИЗОНТ — верхний дециль дали линий (дальняя у точки схода открывает всё), прожитый за окно глаза
        if self._reach is None:
            self._reach = Lived(EVENT_WINDOW_S, 1)                  # с первого взгляда
        e = lines[lines[..., 0] > 0.5]
        if e.size and np.isfinite(reach):
            self._reach.add(float(reach), t)
        carried, cel = self._carry(field.foe, saw, eyes, t)
        # свежее стоящее — заново, прежнее — где свежего нет
        kept = np.zeros((0, 4)) if carried is None else carried[~(cel[2] & fresh[cel[0], cel[1]])]
        pts = points[fresh]
        fresh_pts = np.c_[pts, np.full(len(pts), t)] if len(pts) else np.zeros((0, 4))
        er = 1.0 / np.tan(np.clip(e[:, 2], 1e-6, None))
        self.keep(np.r_[fresh_pts, kept], np.c_[er, er * np.tan(e[:, 1]), e[:, 3:10]], eyes, t)
        return out

    def lie(self, arc: float, odo, law) -> None:
        """Путь ложится по дуге, по которой тело идёт (`arc`), от того, что прочёл взгляд (`read`), и ждёт исхода окно глаза;
        показание (`reading`) — одним присвоением: тонкий такт не видит его половиной."""
        with self._lock:
            out = {"loom": None, "open": None, "flow": None, "way": None, "rays": None, "opened": None}
            if self._seen is not None:
                out.update(self._seen)
                path = self._tick(self._reach.center(), arc, self._eyes(odo, law), float(odo[3]), law)
                if path is not None:
                    out.update(path)
                    tt = self._lies[1]
                    self._pending = [p for p in self._pending if tt - p[1] < float(EVENT_WINDOW_S)] + [self._lies]
            self.reading = out

    def _carry(self, foe, saw, eyes, t: float) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (околотелесное пространство — Graziano & Gross 1994…98: держится и у бока, где глаз нет) и
        стоит, пока свидетель не увидит там землю (`saw`) — земля свидетель лишь того, чей луч её встречает (ниже глаза):
        точку касания тело кладёт на высоте глаза, её взгляд не стирает и свежим не подменяет — держится, пока тело её не
        минует, и тает законом картины. Клетка точки — та, чьё поле вмещает её луч (`cell_of`; ход течёт от фокуса
        расширения шага `foe`, система взгляда). → (вперёд · вбок · ниже глаза; (кольцо, спица, легло ли)) или (None,
        None)."""
        c = self.carried(eyes)                                  # увёз мой ход
        if not len(c):
            return None, None
        # держится, пока не истаяло законом картины, на которую не смотрят (вера ниже сотой — учёт, не физика)
        c = c[FATIGUE_KEEP ** (np.clip(t - c[:, 3], 0.0, None) / float(MOMENT_S)) > 1e-2]
        if not len(c):
            return None, None
        from vision.eye import cell_of, default_eye
        cx = np.arctan2(c[:, 1], c[:, 0])
        cg = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1]))              # 4-й столбец — когда
        r, k, inside = cell_of(default_eye(), cx + float(foe[0]), float(foe[1]) - cg)
        # легло в клетку взгляда — и его луч встречает землю (ниже глаза)
        seen = inside & (c[:, 2] > 0.0)
        keep = ~(seen & saw[r, k])
        c, r, k, seen = c[keep], r[keep], k[keep], seen[keep]
        if not len(c):
            return None, None
        return c, (r, k, seen)                                       # вне взгляда — памятью хода

    def thin(self, arc: float, odo, law) -> "dict | None":
        """Путь на каждом тонком такте по дуге, по которой тело идёт сейчас (`arc`): звенья читают пространство сейчас, не миг
        взгляда (и с закрытыми глазами). → показание пути; None — глаз ещё не читал."""
        with self._lock:
            if self.reading is None or self._reach is None:
                return self.reading
            path = self._tick(self._reach.center(), arc, self._eyes(odo, law), float(odo[3]), law)
            if path is not None:
                self.reading = {**self.reading, **path}            # одним присвоением: миг глаза держит прежнее целым
            return self.reading
