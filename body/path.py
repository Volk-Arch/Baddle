"""СВОЙ КОНУС — пространство тела в одометрии (`Body.now`: ход — отолиты и поток, поворот — каналы): стоящее и края везёт свой
ход, с глазами и без (пространственное обновление — Duhamel, Colby & Goldberg 1992; препятствие держится, пока ход его везёт —
McVea & Pearson 2006); глаз дописывает, невиданное тает законом картины, на которую не смотрят (`FATIGUE_KEEP`), края —
последнего взгляда. Путь — ВОСПРИЯТИЕ, не решение: свободная даль по направлениям хода — стоящее и края в меру прожитой
боли закрывают луч; каждый просвет зовёт взгляд, нога читает направление, куда тело идёт, до встречи со стоящим (о линию не
тормозят); куда идти, решает фиксация взгляда, тело поворачивается за головой (цепь звеньев — `body.acts`); ни веера дуг, ни
аргмакса, ни защёлки курса.
ИСХОД АКТА учит смысл края обоими знаками, без учителя; показ учит тем же законом, что своя езда (Gandhi, Pinto & Gupta 2017;
Kahn и др. 2018, 2021); ближнее учит дальнее (Dahlkamp и др. 2006). Путь — показание `reading`: его читают звенья и взгляд.
Входы — позой и часами тела (`Body.odometry`), законом источника (кузов, оптика), головой (`face`), дугой, по которой тело
идёт (`Acts.arc`); рядом ничьих органов путь не трогает.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from body.witnesses import cells_t, lived
from house.laws import EVENT_WINDOW_S, FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, Meaning


#: ТЕЛО — ±½ высоты глаза вбок, пока источник не объявил кузова; ростом — до глаза
BODY_HALF = 0.5


def body_half(law) -> float:
    """Полуширина тела, высот глаза — закон источника (`half`, м, на `eye_h`); иначе `BODY_HALF`."""
    return float(law["half"]) / float(law["eye_h"]) if law is not None and "half" in law else BODY_HALF


def body_length(law) -> float:
    """Тело за глазами, высот глаза (глаза обернувшейся головы — у зада кузова) — закон источника (`rear`, м); иначе 0."""
    return float(law["rear"]) / float(law["eye_h"]) if law is not None and "rear" in law else 0.0


def body_front(law) -> float:
    """Тело впереди глаз, высот глаза — закон источника (`front`, м); иначе 0."""
    return float(law["front"]) / float(law["eye_h"]) if law is not None and "front" in law else 0.0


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
    ways (просветы — связные полосы направлений, открытых сверх обычного — среднего, как обычное
    побуждение у взгляда; каждый — пятном взгляду, долей открытого; отдельные не усредняются)}."""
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
    out = {"open": free / hor, "way": way, "ways": []}
    dirs = rays()
    dirs = dirs[(dirs >= float(view[0])) & (dirs <= float(view[1]))]
    if not dirs.size:
        return out
    near = edges[:, 0] >= NEAR_POINT
    hurts = close(edges[near, 2:]) if near.any() else np.zeros(0)                    # ожидание боли у края
    opened = np.minimum(free_along(stand[:, 0], stand[:, 1], stand[:, 2], dirs, half, hor),
                        free_along(edges[near, 0], edges[near, 1], hurts, dirs, half, hor)) / hor
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    tot = float(over.sum())
    if tot > 0.0:
        bounds = np.flatnonzero(np.diff(np.r_[0, (over > 0.0).astype(int), 0]))
        for a0, a1 in zip(bounds[::2], bounds[1::2]):
            w = over[a0:a1]
            out["ways"].append((float((w * dirs[a0:a1]).sum() / w.sum()), float(w.sum()) / tot))
    return out


class Cone:
    """Пространство тела в одометрии и всё, что о нём прожито: `stand` — (X · Y · ниже глаза · когда видели), `edges` — края
    последнего взгляда (X · Y · чтения); `reading` — путь, как его читают звенья и взгляд: {loom, flow, open, way, ways}
    (None — глаз ещё не читал)."""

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
        self._neck = 0.0                 # голова на теле, рад
        self._travel = 0.0               # куда идёт тело в его системе, рад (назад — полоборота)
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
            self._back, self._neck, self._travel = bool(own["back"]), own["head"], own["travel"]

    def _eyes(self, odo, law) -> tuple:
        """Поза глаз в системе хода по одометрии тела `odo` (`Body.odometry`; голова назад — глаза у зада кузова) → (x, y,
        курс)."""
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
        на пройденной дуге (`_learn`); удар о тело (не снизу) — ещё и КАСАНИЕ (`_touch`)."""
        with self._lock:
            eyes = self._eyes(odo, law)
            self._learn(hurt, hurt and below, still, eyes, float(odo[3]), law)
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
                self._meaning.learn(pts[on, 2:], hurt, (1.0 - ps) if hurt else 1.0, w)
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
        o = optics_of(law if law is not None else {})
        fov = np.radians(min(0.5 * o["fov_deg"] + o["toe_deg"], FIELD_HALF_DEG))
        head = float(np.remainder(self._neck - self._travel + np.pi, 2.0 * np.pi) - np.pi)
        return path_of(stand, edges, arc, hor, body_half(law), self._meaning.of, (head - fov, head + fov))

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
        `arc` — дуга, по которой оно идёт; `law` — закон источника. → plug(взгляд, шаг с) → (читатель клеток, входы `cells_t`)."""
        def plug(sight, step_s):
            return self.reader(np.shape(sight.seen)), self.cells_args(sight, step_s, pace, arc, law)
        return plug

    def cells_args(self, sight, step_s: float, pace: float, arc: float, law) -> np.ndarray:
        """Входы `cells_t` (порядок — там); свидетели другой камеры (`Sight.source`) этому взгляду не свидетели — читаются
        непрожитые; рождает их миг пути (`read`)."""
        wit = self._witness
        if not self._same_camera(sight):
            wit = lived(sight.source, int(np.asarray(sight.ecc).size))
        gear = -1.0 if self._back else 1.0                                   # глядя назад, пятясь — вперёд
        D = wit["D"].center()
        return np.r_[gear * float(pace) * float(step_s), max(float(step_s), 1e-9), 0.0 if D is None or not D > 0.0 else D,
                     body_half(law), 1.0 if sight.paired else 0.0, arc, wit["flow"].of(), wit["eyes"].of()]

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
                              (out["stand"], out["fresh"], out["saw_ground"], out["points"], out["loom"],
                               out["anyq"], out["scene"], out["flow_spread"], out["eyes_spread"], out["D"], out["D_ok"],
                               out["reach"])])
            return row, out["lines"].float()
        return SimpleNamespace(fn=fn, held=(stood,))

    def _same_camera(self, sight) -> bool:
        """Свидетели прожиты на камере этого взгляда."""
        wit = self._witness
        return wit is not None and wit["source"] == sight.source and len(wit["flow"]) == int(np.asarray(sight.ecc).size)

    def read(self, cells, step_s: float, field, odo, law, sight) -> None:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ: записанное шагом (`cells_t`, клетки стоячего поля `field`) → свидетели, горизонт и память тела
        (`keep`) по одометрии тела `odo`; путь ложится следом (`lie`). Сменилась камера взгляда `sight` — свидетели заново."""
        with self._lock:
            if not self._same_camera(sight):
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
        stand, fresh, saw = (take(n).reshape(r, sp) > 0.5 for _ in range(3))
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
        from vision.eye import cell_dirs
        px, py = cell_dirs(field.ecc, field.alpha)
        x, gam = px - field.foe[0], field.foe[1] - py
        carried, cel = self._carry(x, gam, field.width, saw, eyes, t)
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
            out = {"loom": None, "open": None, "flow": None, "way": None, "ways": []}
            if self._seen is not None:
                out.update(self._seen)
                path = self._tick(self._reach.center(), arc, self._eyes(odo, law), float(odo[3]), law)
                if path is not None:
                    out.update(path)
                    tt = self._lies[1]
                    self._pending = [p for p in self._pending if tt - p[1] < float(EVENT_WINDOW_S)] + [self._lies]
            self.reading = out

    def _carry(self, x, gam, width, saw, eyes, t: float) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (околотелесное пространство — Graziano & Gross 1994…98: держится и у бока, где глаз нет) и
        стоит, пока свидетель не увидит там землю (`saw`). → (вперёд · вбок · ниже глаза; (кольцо, спица, легло ли)) или
        (None, None)."""
        c = self.carried(eyes)                                  # увёз мой ход
        if not len(c):
            return None, None
        # держится, пока не истаяло законом картины, на которую не смотрят (вера ниже сотой — учёт, не физика)
        c = c[FATIGUE_KEEP ** (np.clip(t - c[:, 3], 0.0, None) / float(MOMENT_S)) > 1e-2]
        if not len(c):
            return None, None
        cx = np.arctan2(c[:, 1], c[:, 0])
        cg = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1]))              # 4-й столбец — когда
        d = np.hypot(x[None] - cx[:, None, None], gam[None] - cg[:, None, None]).reshape(len(c), -1)
        flat = d.argmin(axis=1)
        r, k = np.unravel_index(flat, x.shape)
        seen = d[np.arange(len(c)), flat] <= width[r]               # легло в клетку взгляда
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
